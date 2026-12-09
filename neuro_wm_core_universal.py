#!/usr/bin/env python3
"""Pure-Phase Continuous 64-Slot FIFO River ciPLV & Sign-Matrix WM Core (100% GPU/Triton/CUDAGraph-Safe)."""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_geometry import (
    BINS_PER_GROUP,
    FREEEEG16_COORDS_X,
    FREEEEG16_COORDS_Y,
    G_DELTA_SLOTS,
    GND_16_X,
    GND_16_Y,
    GND_RING_IDX,
    HETERARCHY_LEVEL,
    L_THETA_SLOTS,
    NUM_BANDS,
    NUM_CHANNELS,
    NUM_CONTENT_FREQS,
    NUM_PAIRS,
    NUM_PAIRS_136,
    NUM_SLOTS,
    REF_16_X,
    REF_16_Y,
    REF_RING_IDX,
    REGION_CLASS_NAMES,
    build_fan2024_toroidal_rdm_bank,
    build_notch_biquad_coeffs,
    build_resonator_coeffs,
    quantize_q15,
)


class CanonicalJEPAWMCore(nn.Module):
    """Single continuous 64-slot pure-phase FIFO Working Memory stream (float32 or 1-bit Sign-Matrix ciPLV)."""

    def __init__(
        self,
        eeg_fs: float = 250.0,
        gain_pga: float = 32.0,
        region: str = "FCz",
        fpga_sim_q15: bool = False,
        sign_matrix_ciplv: bool = False,
        mains_hz: float = 50.0,
        device: str | torch.device | None = None,
    ):
        super().__init__()
        self.device = torch.device(device) if device is not None else torch.device("cuda:0")
        self.eeg_fs = float(eeg_fs)
        self.mains_hz = float(mains_hz)
        self.region = str(region).upper()
        self.level = HETERARCHY_LEVEL.get(self.region, 2)
        self.fpga_sim_q15 = bool(fpga_sim_q15)
        self.gain_pga = float(gain_pga)
        self.uv_scale = float((1.2 / float(gain_pga) / 8388607.0) * 1e6)

        f_delta = torch.linspace(1.1, 3.4, BINS_PER_GROUP)
        f_theta = torch.linspace(3.8, 8.4, BINS_PER_GROUP)
        f_ab = torch.tensor([9.2, 10.6, 12.2, 14.5, 17.5, 21.0, 24.8, 28.8])
        f_slowg = torch.tensor([31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 53.0, 55.0])
        f_fastg = torch.linspace(58.0, 94.0, BINS_PER_GROUP)
        f_rip = torch.tensor([80.0, 83.0, 86.0, 88.5, 90.5, 93.0, 96.0, 99.0])
        f_highg = torch.linspace(108.0, 180.0, BINS_PER_GROUP)
        freqs_56 = torch.cat([f_delta, f_theta, f_ab, f_slowg, f_fastg, f_rip, f_highg], dim=0)
        bws_56 = torch.cat([
            torch.full((BINS_PER_GROUP,), 0.8),
            torch.full((BINS_PER_GROUP,), 1.4),
            torch.tensor([2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0]),
            torch.full((BINS_PER_GROUP,), 4.5),
            torch.full((BINS_PER_GROUP,), 6.0),
            torch.full((BINS_PER_GROUP,), 4.5),
            torch.full((BINS_PER_GROUP,), 12.0),
        ], dim=0)
        self.register_buffer("freqs_56", freqs_56)
        self.register_buffer("bws_56", bws_56)

        self.register_buffer("eeg_fs_gpu", torch.tensor(self.eeg_fs, dtype=torch.float32))
        self.register_buffer("high_gamma_active_gpu", torch.tensor(1.0 if self.eeg_fs >= 450.0 else 0.0))
        self.register_buffer("sign_matrix_gpu", torch.tensor(1.0 if sign_matrix_ciplv else 0.0))
        self.register_buffer("rail_uv_gpu", torch.tensor(0.98 * (1.2 / float(gain_pga)) * 1e6))
        self.register_buffer("n50_coeffs_5", torch.zeros(5))
        self.register_buffer("n100_coeffs_5", torch.zeros(5))
        self.register_buffer("alpha_dc_gpu", torch.tensor(0.012))
        self.register_buffer("alpha_lp25_gpu", torch.tensor(0.06))
        self.register_buffer("dl_csg_3", torch.zeros(3))
        self.register_buffer("th_csg_3", torch.zeros(3))
        self.register_buffer("c_rot", torch.zeros(NUM_CONTENT_FREQS, 1))
        self.register_buffer("s_rot", torch.zeros(NUM_CONTENT_FREQS, 1))
        self.register_buffer("g_in", torch.zeros(NUM_CONTENT_FREQS, 1))
        self.register_buffer("enbw_gain_56", torch.ones(NUM_CONTENT_FREQS))
        self.register_buffer("alpha_psi_56", torch.full((NUM_CONTENT_FREQS, 1), 0.1))

        mean_f6 = torch.tensor([
            f_delta.mean().item(), f_theta.mean().item(), f_ab[:3].mean().item(),
            f_ab[3:].mean().item(), f_slowg.mean().item(), f_fastg.mean().item(),
        ])
        x_f6 = torch.log(mean_f6) - torch.log(mean_f6).mean()
        self.register_buffer("slope_w6", -x_f6 / (x_f6 * x_f6).sum())

        i_idx, j_idx = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1)
        self.register_buffer("pair_i_120", i_idx.to(torch.long))
        self.register_buffer("pair_j_120", j_idx.to(torch.long))
        self.register_buffer("flat_triu_120", (i_idx * NUM_CHANNELS + j_idx).to(torch.long))
        self.register_buffer("ref_ring_idx", torch.tensor(REF_RING_IDX, dtype=torch.long))

        rdm_m, rdm_lga, rdm_lgs, _, _, rdm_c, rdm_o = build_fan2024_toroidal_rdm_bank(i_idx, j_idx)
        self.register_buffer("rdm_models_171x120", rdm_m)
        self.register_buffer("rdm_lga_table_171", rdm_lga)
        self.register_buffer("rdm_lgs_table_171", rdm_lgs)
        self.register_buffer("rdm_chain_120", rdm_c)
        self.register_buffer("rdm_orth_120", rdm_o)

        cx, cy = torch.tensor(FREEEEG16_COORDS_X), torch.tensor(FREEEEG16_COORDS_Y)
        dx_120, dy_120 = cx[j_idx] - cx[i_idx], cy[j_idx] - cy[i_idx]
        dist_120 = torch.sqrt(dx_120 * dx_120 + dy_120 * dy_120 + 1e-6)
        dx_ref, dy_ref = REF_16_X - cx, REF_16_Y - cy
        dist_ref = torch.sqrt(dx_ref * dx_ref + dy_ref * dy_ref + 1e-6)
        dx_136, dy_136 = torch.cat([dx_120, dx_ref]), torch.cat([dy_120, dy_ref])
        dist_136 = torch.cat([dist_120, dist_ref])
        curl_136 = torch.cat([(cx[i_idx] * dy_120 - cy[i_idx] * dx_120) / 100.0, (cx * dy_ref - cy * dx_ref) / 100.0])
        self.register_buffer("ux_136", (dx_136 / dist_136) / float(NUM_PAIRS_136))
        self.register_buffer("uy_136", (dy_136 / dist_136) / float(NUM_PAIRS_136))
        self.register_buffer("curl_w_136", curl_136 / float(NUM_PAIRS_136))

        init_s = torch.ones(NUM_PAIRS) / math.sqrt(float(NUM_PAIRS))
        self.register_buffer("dc_state", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n50_z1", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n50_z2", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n100_z1", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n100_z2", torch.zeros(NUM_CHANNELS))
        self.register_buffer("lp25_state_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("ch_rms_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("last_raw_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("eeg_ring_256x16", torch.zeros(256, NUM_CHANNELS))
        self.register_buffer("band_ring_256x6", torch.zeros(256, 6))
        self.register_buffer("psd_56_ema", torch.full((NUM_CONTENT_FREQS,), 1e-4))
        self.register_buffer("band_logp_ema", torch.zeros(6))
        self.register_buffer("aperiodic_slope", torch.tensor(1.2))
        self.register_buffer("rms_raw_uv", torch.tensor(0.0))
        self.register_buffer("rms_uv", torch.tensor(0.0))
        self.register_buffer("hum50_ratio", torch.tensor(0.0))
        self.register_buffer("sat_mask_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("sat_count", torch.tensor(0.0))

        for name in ("z_dl_re", "z_dl_im", "z_th_re", "z_th_im"):
            self.register_buffer(name, torch.zeros(NUM_CHANNELS))
        self.register_buffer("prev_p_dl_re", torch.tensor(1.0))
        self.register_buffer("prev_p_dl_im", torch.tensor(0.0))
        self.register_buffer("prev_p_th_re", torch.tensor(1.0))
        self.register_buffer("prev_p_th_im", torch.tensor(0.0))
        self.register_buffer("R_delta", torch.tensor(0.0))
        self.register_buffer("R_theta", torch.tensor(0.0))
        self.register_buffer("coherence_gate", torch.tensor(0.0))
        self.register_buffer("dl_freq_hz", torch.tensor(2.25))
        self.register_buffer("th_freq_hz", torch.tensor(5.80))
        self.register_buffer("th_dl_ratio", torch.tensor(2.5))
        self.register_buffer("dl_phase_01", torch.tensor(0.0))
        self.register_buffer("th_phase_01", torch.tensor(0.0))

        self.register_buffer("z_re", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("z_im", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("psi_re", torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS))
        self.register_buffer("psi_im", torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS))
        self.register_buffer("psi_ref_re", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("psi_ref_im", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))

        # ONE CONTINUOUS 64-SLOT FIFO STREAM (32 slots/sec = 2.0s unbroken WM river!)
        self.register_buffer("C_bands_7x120", torch.zeros(NUM_BANDS, NUM_PAIRS))
        self.register_buffer("C_ref_7x16", torch.zeros(NUM_BANDS, NUM_CHANNELS))
        self.register_buffer("M_word_64x120", torch.zeros(NUM_SLOTS, NUM_PAIRS))
        self.register_buffer("fifo_acc", torch.tensor(0.0))
        self.register_buffer("u_mean_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("prev_u_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("vel_ema_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("vel_pow_120", torch.full((NUM_PAIRS,), 1e-4))
        self.register_buffer("fast_burst_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("hg_theta_re_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("hg_theta_im_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("hg_theta_coh", torch.tensor(0.0))

        self.register_buffer("phase_consistency", torch.tensor(0.5))
        self.register_buffer("r_wm_brain", torch.tensor(2.0))
        self.register_buffer("s_state_120", init_s.clone())
        self.register_buffer("wave_vec_7x2", torch.zeros(NUM_BANDS, 2))
        self.register_buffer("wave_curl_7", torch.zeros(NUM_BANDS))
        self.register_buffer("wave_rel_cos_bg", torch.tensor(0.0))
        self.register_buffer("neural_rdm_16x16", torch.zeros(16, 16))
        self.register_buffer("wm_lga_deg", torch.tensor(90.0))
        self.register_buffer("wm_lgs", torch.tensor(0.8))
        self.register_buffer("rdm_fit_r", torch.tensor(0.0))
        self.register_buffer("wm_hrs", torch.tensor(0.0))
        self.register_buffer("region_probs_6", torch.full((6,), 1.0 / 6.0))

        self.register_buffer("_sim_step", torch.zeros(1))
        self.register_buffer("_sim_idx_8", torch.arange(8, dtype=torch.float32))
        self.register_buffer("_sim_x", cx * 0.08)
        self.register_buffer("_sim_y", cy * 0.08)

        self.to(self.device)
        self.set_eeg_fs(self.eeg_fs)

    @torch.no_grad()
    def set_gain_pga(self, gain_pga: float):
        g = max(1.0, float(gain_pga))
        self.gain_pga = g
        self.uv_scale = float((1.2 / g / 8388607.0) * 1e6)
        self.rail_uv_gpu.fill_(0.98 * (1.2 / g) * 1e6)

    @torch.no_grad()
    def set_sign_matrix_mode(self, enabled: bool):
        self.sign_matrix_gpu.fill_(1.0 if enabled else 0.0)

    @torch.no_grad()
    def set_eeg_fs(self, fs: float):
        fs = max(100.0, float(fs))
        self.eeg_fs = fs
        self.eeg_fs_gpu.fill_(fs)
        self.high_gamma_active_gpu.fill_(1.0 if fs >= 450.0 else 0.0)

        self.n50_coeffs_5.copy_(torch.tensor(build_notch_biquad_coeffs(self.mains_hz, fs, q=6.0), device=self.device))
        self.n100_coeffs_5.copy_(torch.tensor(build_notch_biquad_coeffs(self.mains_hz * 2.0, fs, q=12.0), device=self.device))
        self.alpha_dc_gpu.fill_(1.0 - math.exp(-2.0 * math.pi * 0.5 / fs))
        self.alpha_lp25_gpu.fill_(min(0.40, 1.0 - math.exp(-2.0 * math.pi * 2.8 / fs)))

        dc, ds, dg, _ = build_resonator_coeffs(torch.tensor([2.1]), torch.tensor([1.4]), fs, self.fpga_sim_q15)
        tc, ts, tg, _ = build_resonator_coeffs(torch.tensor([5.8]), torch.tensor([2.4]), fs, self.fpga_sim_q15)
        self.dl_csg_3.copy_(torch.tensor([dc.item(), ds.item(), dg.item()], device=self.device))
        self.th_csg_3.copy_(torch.tensor([tc.item(), ts.item(), tg.item()], device=self.device))

        c_rot, s_rot, g_in, enbw = build_resonator_coeffs(self.freqs_56.cpu(), self.bws_56.cpu(), fs, self.fpga_sim_q15)
        self.c_rot.copy_(c_rot.to(self.device))
        self.s_rot.copy_(s_rot.to(self.device))
        self.g_in.copy_(g_in.to(self.device))
        self.enbw_gain_56.copy_(enbw.to(self.device))

        tau_56 = torch.tensor([0.090, 0.045, 0.032, 0.022, 0.018, 0.016, 0.022]).repeat_interleave(BINS_PER_GROUP)
        alpha_56 = (1.0 - torch.exp(-1.0 / (fs * tau_56).clamp(min=1.0))).clamp(0.015, 0.75).view(NUM_CONTENT_FREQS, 1)
        self.alpha_psi_56.copy_(alpha_56.to(self.device))

    @torch.no_grad()
    def unpack_freeeeg16_payload_gpu(self, payload_Mx48_uint8: torch.Tensor) -> torch.Tensor:
        b = payload_Mx48_uint8.to(device=self.device, dtype=torch.int32).view(-1, NUM_CHANNELS, 3)
        val = (b[:, :, 0] << 16) | (b[:, :, 1] << 8) | b[:, :, 2]
        return torch.where(val >= 0x800000, val - 0x1000000, val).to(torch.float32) * self.uv_scale

    @torch.no_grad()
    def synthesize_eeg_sample_gpu(self, n_samples: int = 1) -> torch.Tensor:
        t = (self._sim_step + self._sim_idx_8[:n_samples]) / self.eeg_fs_gpu
        self._sim_step.add_(float(n_samples))
        tc, sx, sy = t.unsqueeze(1), self._sim_x.unsqueeze(0), self._sim_y.unsqueeze(0)
        phi_dl = 2.0 * math.pi * (2.25 * tc + 0.08 * torch.sin(2.0 * math.pi * 0.04 * tc))
        phi_th = 2.6 * phi_dl
        th_g = 0.5 + 0.5 * torch.cos(phi_th)
        wf = sx * torch.cos(0.35 * tc) + sy * torch.sin(0.35 * tc)
        wf2 = sx * torch.sin(0.22 * tc) - sy * torch.cos(0.22 * tc)
        return (
            22.0 * torch.sin(phi_dl + 0.40 * wf)
            + 18.0 * torch.sin(phi_th + 0.50 * wf2)
            + 14.0 * torch.cos(2.0 * math.pi * 20.0 * tc - 0.65 * wf)
            + 13.0 * th_g * torch.sin(2.0 * math.pi * 72.0 * tc + 0.70 * wf2)
            + self.high_gamma_active_gpu * 9.0 * th_g * torch.sin(2.0 * math.pi * 142.0 * tc + 0.5 * sx - 0.3 * sy)
        )

    @staticmethod
    def _ciplv_real(psi_re: torch.Tensor, psi_im: torch.Tensor, eps_reg: float = 0.16) -> torch.Tensor:
        re_c = psi_re.clamp(-0.995, 0.995)
        return (psi_im * torch.rsqrt(1.0 - re_c * re_c + eps_reg)).clamp(-1.0, 1.0)

    @torch.no_grad()
    def step_single_gpu(self, x_t: torch.Tensor, **kwargs) -> torch.Tensor:
        self.last_raw_16.copy_(x_t)
        self.eeg_ring_256x16.copy_(torch.roll(self.eeg_ring_256x16, shifts=-1, dims=0))
        self.eeg_ring_256x16[-1].copy_(x_t)

        sat_now = (x_t.abs() >= self.rail_uv_gpu).to(torch.float32)
        self.sat_mask_16.copy_(sat_now)
        self.sat_count.copy_(sat_now.sum())

        self.dc_state.add_((x_t - self.dc_state) * self.alpha_dc_gpu)
        x_ac_raw = x_t - self.dc_state

        c50, c100 = self.n50_coeffs_5, self.n100_coeffs_5
        y50 = c50[0] * x_ac_raw + self.n50_z1
        z1_50 = c50[1] * x_ac_raw - c50[3] * y50 + self.n50_z2
        self.n50_z2.copy_(c50[2] * x_ac_raw - c50[4] * y50); self.n50_z1.copy_(z1_50)

        x_ac = c100[0] * y50 + self.n100_z1
        z1_100 = c100[1] * y50 - c100[3] * x_ac + self.n100_z2
        self.n100_z2.copy_(c100[2] * y50 - c100[4] * x_ac); self.n100_z1.copy_(z1_100)

        self.ch_rms_16.lerp_(x_ac_raw.abs(), 0.04)
        rms_raw_now = torch.sqrt((x_ac_raw * x_ac_raw).mean() + 1e-6)
        rms_clean_now = torch.sqrt((x_ac * x_ac).mean() + 1e-6)
        self.rms_raw_uv.lerp_(rms_raw_now, 0.02)
        self.rms_uv.lerp_(rms_clean_now, 0.02)
        self.hum50_ratio.lerp_((torch.sqrt(((x_ac_raw - x_ac) ** 2).mean() + 1e-6) / (rms_raw_now + 1e-3)).clamp(0.0, 1.0), 0.02)
        self.lp25_state_16.lerp_(x_ac, self.alpha_lp25_gpu)

        auto_inv = 1.0 / (self.rms_uv.clamp(min=8.0) * 1.5)
        xg = torch.tanh(x_ac * auto_inv)
        xth = torch.tanh((x_ac - self.lp25_state_16) * auto_inv * 1.4)
        x_in = torch.tanh((x_ac - x_ac.mean()) * auto_inv * 1.2).unsqueeze(0)

        ndl_r = self.dl_csg_3[0] * self.z_dl_re - self.dl_csg_3[1] * self.z_dl_im + self.dl_csg_3[2] * xg
        ndl_i = self.dl_csg_3[1] * self.z_dl_re + self.dl_csg_3[0] * self.z_dl_im
        nth_r = self.th_csg_3[0] * self.z_th_re - self.th_csg_3[1] * self.z_th_im + self.th_csg_3[2] * xth
        nth_i = self.th_csg_3[1] * self.z_th_re + self.th_csg_3[0] * self.z_th_im
        self.z_dl_re.copy_(ndl_r); self.z_dl_im.copy_(ndl_i)
        self.z_th_re.copy_(nth_r); self.z_th_im.copy_(nth_i)

        u_dl = torch.rsqrt(ndl_r * ndl_r + ndl_i * ndl_i + 1e-12)
        dl_kr, dl_ki = (ndl_r * u_dl).mean(), (ndl_i * u_dl).mean()
        r_dl_now = torch.sqrt(dl_kr * dl_kr + dl_ki * dl_ki + 1e-12).clamp(0.0, 1.0)
        p_dl_r, p_dl_i = dl_kr / (r_dl_now + 1e-6), dl_ki / (r_dl_now + 1e-6)

        u_th = torch.rsqrt(nth_r * nth_r + nth_i * nth_i + 1e-12)
        th_kr, th_ki = (nth_r * u_th).mean(), (nth_i * u_th).mean()
        r_th_now = torch.sqrt(th_kr * th_kr + th_ki * th_ki + 1e-12).clamp(0.0, 1.0)
        p_th_r, p_th_i = th_kr / (r_th_now + 1e-6), th_ki / (r_th_now + 1e-6)

        dphi_dl = torch.atan2(p_dl_i * self.prev_p_dl_re - p_dl_r * self.prev_p_dl_im, p_dl_r * self.prev_p_dl_re + p_dl_i * self.prev_p_dl_im)
        dphi_th = torch.atan2(p_th_i * self.prev_p_th_re - p_th_r * self.prev_p_th_im, p_th_r * self.prev_p_th_re + p_th_i * self.prev_p_th_im)
        self.prev_p_dl_re.copy_(p_dl_r); self.prev_p_dl_im.copy_(p_dl_i)
        self.prev_p_th_re.copy_(p_th_r); self.prev_p_th_im.copy_(p_th_i)

        inst_dl_hz = (dphi_dl.abs() * (self.eeg_fs_gpu / (2.0 * math.pi))).clamp(0.8, 3.5)
        inst_th_hz = (dphi_th.abs() * (self.eeg_fs_gpu / (2.0 * math.pi))).clamp(3.5, 9.5)
        self.R_delta.lerp_(r_dl_now, 0.05); self.R_theta.lerp_(r_th_now, 0.05)
        self.coherence_gate.lerp_((torch.sqrt(self.R_delta * self.R_theta + 1e-6) * 1.55 - 0.08).clamp(0.0, 1.0), 0.08)

        n_re = self.c_rot * self.z_re - self.s_rot * self.z_im + self.g_in * x_in
        n_im = self.s_rot * self.z_re + self.c_rot * self.z_im
        if self.fpga_sim_q15:
            n_re, n_im = quantize_q15(n_re), quantize_q15(n_im)
        self.z_re.copy_(n_re); self.z_im.copy_(n_im)

        mag2 = n_re * n_re + n_im * n_im
        inv_m = torch.rsqrt(mag2 + 1e-12)
        p_re_f32, p_im_f32 = n_re * inv_m, n_im * inv_m
        INV_SQRT2 = 0.70710678
        p_re = torch.where(self.sign_matrix_gpu > 0.5, torch.where(n_re >= 0.0, INV_SQRT2, -INV_SQRT2), p_re_f32)
        p_im = torch.where(self.sign_matrix_gpu > 0.5, torch.where(n_im >= 0.0, INV_SQRT2, -INV_SQRT2), p_im_f32)

        w6 = torch.stack([p_re[0:8].mean(), p_re[8:16].mean(), p_re[16:19].mean(), p_re[19:24].mean(), p_re[24:32].mean(), p_re[32:40].mean()])
        self.band_ring_256x6.copy_(torch.roll(self.band_ring_256x6, shifts=-1, dims=0))
        self.band_ring_256x6[-1].copy_(w6)

        psd_56 = (mag2 / self.enbw_gain_56.unsqueeze(1)).mean(dim=1)
        self.psd_56_ema.lerp_(psd_56, 0.08)
        bp6 = torch.stack([psd_56[0:8].mean(), psd_56[8:16].mean(), psd_56[16:19].mean(), psd_56[19:24].mean(), psd_56[24:32].mean(), psd_56[32:40].mean()])
        self.band_logp_ema.lerp_(torch.log(bp6 + 1e-7), 0.05)
        self.aperiodic_slope.lerp_((self.band_logp_ema * self.slope_w6).sum().clamp(-1.0, 4.5), 0.05)

        plv_56 = torch.sqrt(p_re.mean(dim=1) ** 2 + p_im.mean(dim=1) ** 2 + 1e-12)
        plv_7x8 = plv_56.view(NUM_BANDS, BINS_PER_GROUP)
        sub_w = (plv_7x8 + 1e-5) / (plv_7x8.sum(dim=1, keepdim=True) + 8e-5)

        plv_dl_hz = (torch.softmax(plv_56[0:8] * 5.0, dim=0) * self.freqs_56[0:8]).sum()
        plv_th_hz = (torch.softmax(plv_56[8:16] * 5.0, dim=0) * self.freqs_56[8:16]).sum()
        self.dl_freq_hz.lerp_((0.65 * plv_dl_hz + 0.35 * inst_dl_hz).clamp(0.9, 3.4), 0.035)
        self.th_freq_hz.lerp_((0.65 * plv_th_hz + 0.35 * inst_th_hz).clamp(3.8, 8.6), 0.040)
        self.th_dl_ratio.lerp_((self.th_freq_hz / self.dl_freq_hz.clamp(min=0.8)).clamp(1.5, 8.0), 0.05)

        dl_a = self.dl_phase_01 * (2.0 * math.pi)
        self.dl_phase_01.add_((self.dl_freq_hz / self.eeg_fs_gpu) + (0.055 * self.R_delta) * (p_dl_i * torch.cos(dl_a) - p_dl_r * torch.sin(dl_a))).remainder_(1.0)
        th_a = self.th_phase_01 * (2.0 * math.pi)
        self.th_phase_01.add_((self.th_freq_hz / self.eeg_fs_gpu) + (0.075 * self.R_theta) * (p_th_i * torch.cos(th_a) - p_th_r * torch.sin(th_a))).remainder_(1.0)

        c_re = torch.bmm(p_re.unsqueeze(2), p_re.unsqueeze(1)) + torch.bmm(p_im.unsqueeze(2), p_im.unsqueeze(1))
        c_im = torch.bmm(p_im.unsqueeze(2), p_re.unsqueeze(1)) - torch.bmm(p_re.unsqueeze(2), p_im.unsqueeze(1))
        self.psi_re.add_((c_re.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120) - self.psi_re) * self.alpha_psi_56)
        self.psi_im.add_((c_im.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120) - self.psi_im) * self.alpha_psi_56)

        pr_r = p_re.index_select(1, self.ref_ring_idx).mean(dim=1, keepdim=True)
        pi_r = p_im.index_select(1, self.ref_ring_idx).mean(dim=1, keepdim=True)
        p_inv = torch.rsqrt(pr_r * pr_r + pi_r * pi_r + 1e-8)
        self.psi_ref_re.add_(((p_re * (pr_r * p_inv) + p_im * (pi_r * p_inv)) - self.psi_ref_re) * self.alpha_psi_56)
        self.psi_ref_im.add_(((p_im * (pr_r * p_inv) - p_re * (pi_r * p_inv)) - self.psi_ref_im) * self.alpha_psi_56)

        psi_re_7 = (self.psi_re.view(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w.unsqueeze(-1)).sum(dim=1)
        psi_im_7 = (self.psi_im.view(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w.unsqueeze(-1)).sum(dim=1)
        C_7x120 = self._ciplv_real(psi_re_7, psi_im_7)
        C_ref_7 = self._ciplv_real(
            (self.psi_ref_re.view(NUM_BANDS, BINS_PER_GROUP, NUM_CHANNELS) * sub_w.unsqueeze(-1)).sum(dim=1),
            (self.psi_ref_im.view(NUM_BANDS, BINS_PER_GROUP, NUM_CHANNELS) * sub_w.unsqueeze(-1)).sum(dim=1),
        )

        c_hg_raw = C_7x120[6] * self.high_gamma_active_gpu
        self.hg_theta_re_120.lerp_(c_hg_raw * p_th_r, 0.04)
        self.hg_theta_im_120.lerp_(c_hg_raw * p_th_i, 0.04)
        hg_lock = (torch.sqrt(self.hg_theta_re_120 ** 2 + self.hg_theta_im_120 ** 2 + 1e-10) * 3.5).clamp(0.0, 1.0)
        self.hg_theta_coh.copy_(hg_lock.mean() * self.high_gamma_active_gpu)
        c_hg = c_hg_raw * hg_lock

        self.C_bands_7x120[:6].copy_(C_7x120[:6])
        self.C_bands_7x120[6].copy_(c_hg)
        self.C_ref_7x16.copy_(C_ref_7)

        C_7x136 = torch.cat([self.C_bands_7x120, C_ref_7], dim=1)
        wx_7, wy_7, wc_7 = torch.mv(C_7x136, self.ux_136), torch.mv(C_7x136, self.uy_136), torch.mv(C_7x136, self.curl_w_136)
        self.wave_vec_7x2.copy_(torch.stack([wx_7, wy_7], dim=1))
        self.wave_curl_7.copy_(wc_7)

        # ONE UNIFIED PURE-PHASE EMBEDDING VECTOR u_now_120 -> CONTINUOUS 64-SLOT FIFO STREAM!
        u_raw = (
            0.20 * C_7x120[0] + 0.22 * C_7x120[1] + 0.18 * C_7x120[2]
            + 0.16 * C_7x120[3] + 0.14 * C_7x120[4] + 0.10 * torch.where(self.high_gamma_active_gpu > 0.5, c_hg, C_7x120[5])
        )
        self.u_mean_120.lerp_(u_raw, 0.004)
        u_dyn = u_raw - 0.80 * self.u_mean_120
        u_now = u_dyn * torch.rsqrt((u_dyn * u_dyn).sum() + 1e-6)
        self.fast_burst_120.copy_(0.45 * C_7x120[4] + 0.25 * C_7x120[5] + 0.45 * c_hg)

        # Crisp, diffusion-free 32-slots/sec FIFO river across all 64 slots (0..63, zero 4-block walls!)
        self.fifo_acc.add_(32.0 / self.eeg_fs_gpu)
        do_shift = (self.fifo_acc >= 1.0).to(torch.float32)
        self.fifo_acc.sub_(do_shift)
        rolled = torch.roll(self.M_word_64x120, shifts=-1, dims=0)
        self.M_word_64x120[:-1].copy_(torch.where(do_shift > 0.5, rolled[:-1], self.M_word_64x120[:-1]))
        self.M_word_64x120[-1].lerp_(u_now, 0.35 + 0.65 * do_shift)

        # Pure-phase temporal velocity consistency & R_WM
        dv = u_now - self.prev_u_120
        self.prev_u_120.copy_(u_now)
        self.vel_ema_120.lerp_(dv, 0.25)
        self.vel_pow_120.lerp_(dv * dv, 0.08)
        pc_now = (((self.vel_ema_120 ** 2).sum() / (self.vel_pow_120.sum() + 1e-6)) * 2.4).clamp(0.0, 1.0)
        self.phase_consistency.lerp_(pc_now, 0.06)

        M_8 = self.M_word_64x120[0::8]
        G8 = torch.mm(M_8, M_8.T)
        tr8 = torch.diagonal(G8).sum().clamp(min=1e-6)
        raw_rank = ((tr8 * tr8) / ((G8 * G8).sum() + 1e-8)).clamp(1.0, 12.0)
        snr_phi = (self.phase_consistency ** 2) / (1.0 - self.phase_consistency * 0.95).clamp(min=0.04)
        clean_gate = (1.0 - self.sat_count * 0.25).clamp(0.1, 1.0)
        self.r_wm_brain.lerp_((clean_gate * raw_rank * 0.5 * torch.log2(1.0 + snr_phi * 4.5) * (1.0 + 0.25 * self.hg_theta_coh)).clamp(min=0.0), 0.08)

        sn = self.s_state_120 + 0.25 * (self.M_word_64x120[-1] - self.M_word_64x120[0]) + 0.08 * (u_now - self.s_state_120)
        self.s_state_120.copy_(sn * torch.rsqrt((sn * sn).sum() + 1e-6))

        M16 = self.M_word_64x120.view(16, 4, NUM_PAIRS).mean(dim=1)
        sq16 = (M16 * M16).sum(dim=1, keepdim=True)
        rdm16 = torch.sqrt((sq16 + sq16.T - 2.0 * torch.mm(M16, M16.T)).clamp(min=1e-6))
        self.neural_rdm_16x16.copy_(rdm16)
        rc = rdm16.reshape(256).index_select(0, self.flat_triu_120)
        rc = rc - rc.mean()
        ru = rc * torch.rsqrt((rc * rc).sum() + 1e-6)
        corr171 = torch.mv(self.rdm_models_171x120, ru)
        wm = torch.softmax(corr171 * 12.0, dim=0)
        self.rdm_fit_r.lerp_(corr171.amax().clamp(0.0, 1.0), 0.08)
        self.wm_lga_deg.lerp_((wm * self.rdm_lga_table_171).sum(), 0.08)
        self.wm_lgs.lerp_((wm * self.rdm_lgs_table_171).sum(), 0.08)
        self.wm_hrs.lerp_((ru * self.rdm_orth_120).sum() - (ru * self.rdm_chain_120).sum(), 0.08)
        return self.s_state_120

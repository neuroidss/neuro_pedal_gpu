#!/usr/bin/env python3
"""23,040-D Full-Rank Biological JEPA & Activity-Silent Working Memory Core (100% GPU, Zero Signal Alteration)."""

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
    """Full-rank 23,040-D Activity-Silent WM Core (strictly preserves unaltered raw ADC signal)."""

    def __init__(
        self,
        eeg_fs: float = 250.0,
        gain_pga: float = 32.0,
        region: str = "FCz",
        fpga_sim_q15: bool = False,
        alpha_vel: float = 0.22,
        alpha_pred: float = 0.08,
        mains_hz: float = 50.0,
        device: str | torch.device | None = None,
    ):
        super().__init__()
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.eeg_fs = float(eeg_fs)
        self.region = str(region).upper()
        self.level = HETERARCHY_LEVEL.get(self.region, 2)
        self.fpga_sim_q15 = bool(fpga_sim_q15)
        self.gain_pga = float(gain_pga)
        self.uv_scale = float((1.2 / float(gain_pga) / 8388607.0) * 1e6)
        self.alpha_vel = float(alpha_vel)
        self.alpha_pred = float(alpha_pred)

        # Analysis-only 50 Hz (Q=6) & 100 Hz (Q=12) IIR Notch (raw ADC ring is NEVER modified!)
        self.n50_b0, self.n50_b1, self.n50_b2, self.n50_a1, self.n50_a2 = build_notch_biquad_coeffs(mains_hz, self.eeg_fs, q=6.0)
        self.n100_b0, self.n100_b1, self.n100_b2, self.n100_a1, self.n100_a2 = build_notch_biquad_coeffs(mains_hz * 2.0, self.eeg_fs, q=12.0)

        for pfx, f0, bw in (("ph", 0.85, 0.55), ("dl", 2.1, 1.4), ("th", 5.8, 2.4)):
            c, s, g, _ = build_resonator_coeffs(torch.tensor([f0]), torch.tensor([bw]), self.eeg_fs, self.fpga_sim_q15)
            self.register_buffer(f"{pfx}_c", c.view(1, 1))
            self.register_buffer(f"{pfx}_s", s.view(1, 1))
            self.register_buffer(f"{pfx}_g", g.view(1, 1))

        mu_g = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / G_DELTA_SLOTS), G_DELTA_SLOTS)
        nu_l = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / L_THETA_SLOTS), L_THETA_SLOTS)
        self.register_buffer("cos_mu_G", torch.cos(mu_g))
        self.register_buffer("sin_mu_G", torch.sin(mu_g))
        self.register_buffer("cos_nu_L", torch.cos(nu_l))
        self.register_buffer("sin_nu_L", torch.sin(nu_l))

        f_delta = torch.linspace(1.1, 3.4, BINS_PER_GROUP)
        f_theta = torch.linspace(3.8, 8.4, BINS_PER_GROUP)
        f_ab = torch.tensor([9.2, 10.6, 12.2, 14.5, 17.5, 21.0, 24.8, 28.8])
        f_slowg = torch.tensor([31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 53.0, 55.0])
        f_fastg = torch.linspace(58.0, 94.0, BINS_PER_GROUP)
        f_rip = torch.tensor([80.0, 83.0, 86.0, 88.5, 90.5, 93.0, 96.0, 99.0])
        freqs_48 = torch.cat([f_delta, f_theta, f_ab, f_slowg, f_fastg, f_rip], dim=0)
        bws_48 = torch.cat([
            torch.full((BINS_PER_GROUP,), 0.8),
            torch.full((BINS_PER_GROUP,), 1.4),
            torch.tensor([2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0]),
            torch.full((BINS_PER_GROUP,), 4.5),
            torch.full((BINS_PER_GROUP,), 6.0),
            torch.full((BINS_PER_GROUP,), 4.5),
        ], dim=0)
        c_rot, s_rot, g_in, enbw_48 = build_resonator_coeffs(freqs_48, bws_48, self.eeg_fs, self.fpga_sim_q15)
        self.register_buffer("c_rot", c_rot)
        self.register_buffer("s_rot", s_rot)
        self.register_buffer("g_in", g_in)
        self.register_buffer("enbw_gain_48", enbw_48)
        self.register_buffer("freqs_48", freqs_48.clone())

        mean_f6 = torch.tensor([
            f_delta.mean().item(), f_theta.mean().item(), f_ab[:3].mean().item(),
            f_ab[3:].mean().item(), f_slowg.mean().item(), f_fastg.mean().item(),
        ])
        log_f6 = torch.log(mean_f6)
        mean_log_f6 = log_f6.mean()
        x_f6 = log_f6 - mean_log_f6
        self.register_buffer("x_f6", x_f6)
        self.register_buffer("slope_w6", -x_f6 / (x_f6 * x_f6).sum())
        self.register_buffer("freqs_24", freqs_48[:24].clone())
        self.register_buffer("x_f24", torch.log(freqs_48[:24]) - mean_log_f6)

        tau_48 = torch.tensor([0.110, 0.060, 0.040, 0.025, 0.020, 0.018]).repeat_interleave(BINS_PER_GROUP)
        alpha_48 = (1.0 - torch.exp(-1.0 / (self.eeg_fs * tau_48).clamp(min=1.0))).clamp(0.015, 0.65).view(NUM_CONTENT_FREQS, 1)
        self.register_buffer("alpha_psi_48", alpha_48)

        mk_a = lambda sec, cap: float(min(cap, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * sec))))
        self.alpha_dc = float(1.0 - math.exp(-2.0 * math.pi * 0.5 / self.eeg_fs))
        self.alpha_lp25 = float(min(0.40, 1.0 - math.exp(-2.0 * math.pi * 2.8 / self.eeg_fs)))
        self.alpha_lp30 = float(min(0.65, 1.0 - math.exp(-2.0 * math.pi * 28.0 / self.eeg_fs)))
        self.eta_write = mk_a(0.025, 0.45)
        self.eta_clear = mk_a(0.180, 0.12)
        self.alpha_vel_base = mk_a(2.0, 0.03)
        self.alpha_burst = mk_a(0.80, 0.06)
        self.alpha_band_env = mk_a(0.030, 0.20)
        self.alpha_band_base = mk_a(2.0, 0.02)
        self.alpha_slope = mk_a(0.25, 0.10)
        self.alpha_prosp = mk_a(0.12, 0.12)
        self.alpha_sens_slow = mk_a(0.35, 0.08)
        self.alpha_corip = mk_a(0.025, 0.35)
        self.alpha_ph_fast = mk_a(0.08, 0.15)
        self.alpha_ph_slow = mk_a(0.60, 0.04)
        self.alpha_dip_var = mk_a(4.0, 0.02)
        self.alpha_acf = mk_a(1.5, 0.04)
        self.alpha_trf = mk_a(3.0, 0.025)
        self.alpha_eog_base = mk_a(3.0, 0.02)
        self.alpha_eog_idx = mk_a(4.0, 0.02)
        self.alpha_region = mk_a(1.5, 0.03)

        i_idx, j_idx = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1)
        self.register_buffer("pair_i_120", i_idx.to(torch.long))
        self.register_buffer("pair_j_120", j_idx.to(torch.long))
        self.register_buffer("flat_triu_120", (i_idx * NUM_CHANNELS + j_idx).to(torch.long))
        self.register_buffer("ref_ring_idx", torch.tensor(REF_RING_IDX, dtype=torch.long))
        self.register_buffer("gnd_ring_idx", torch.tensor(GND_RING_IDX, dtype=torch.long))

        rdm_m, rdm_lga, rdm_lgs, rdm_g, rdm_l, rdm_c, rdm_o = build_fan2024_toroidal_rdm_bank(i_idx, j_idx)
        self.register_buffer("rdm_models_171x120", rdm_m)
        self.register_buffer("rdm_lga_table_171", rdm_lga)
        self.register_buffer("rdm_lgs_table_171", rdm_lgs)
        self.register_buffer("rdm_global_120", rdm_g)
        self.register_buffer("rdm_local_120", rdm_l)
        self.register_buffer("rdm_chain_120", rdm_c)
        self.register_buffer("rdm_orth_120", rdm_o)

        acf_ms = torch.tensor([4.0, 8.0, 16.0, 32.0, 56.0, 96.0])
        self.register_buffer("acf_lags_6", torch.clamp(torch.round(acf_ms * (self.eeg_fs / 1000.0)).to(torch.long), 1, 63))
        self.register_buffer("acf_dt_weights_6", torch.tensor([4.0, 6.0, 12.0, 20.0, 32.0, 44.0]))

        track_ms = torch.linspace(48.0, 224.0, 12)
        track_k = torch.clamp(torch.round(track_ms * (self.eeg_fs / 1000.0)).to(torch.long), 1, 120)
        self.register_buffer("track_lags_ms_12", track_ms)
        self.register_buffer("track_pos_idx_12", (128 + track_k).to(torch.long))
        self.register_buffer("track_neg_idx_12", (128 - track_k).to(torch.long))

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
        self.register_buffer("_zero_scalar", torch.tensor(0.0))
        self.register_buffer("rail_uv_gpu", torch.tensor(0.98 * (1.2 / float(gain_pga)) * 1e6, dtype=torch.float32))
        self.register_buffer("dc_state", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n50_z1", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n50_z2", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n100_z1", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n100_z2", torch.zeros(NUM_CHANNELS))
        self.register_buffer("lp25_state_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("lp30_state_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("ch_trf_var_16", torch.full((NUM_CHANNELS,), 100.0))
        self.register_buffer("ch_rms_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("last_raw_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("eeg_ring_256x16", torch.zeros(256, NUM_CHANNELS))
        self.register_buffer("band_ring_256x6", torch.zeros(256, 6))
        self.register_buffer("psd_48_ema", torch.full((NUM_CONTENT_FREQS,), 1e-4))
        self.register_buffer("rms_raw_uv", torch.tensor(0.0))
        self.register_buffer("rms_uv", torch.tensor(0.0))
        self.register_buffer("hum50_ratio", torch.tensor(0.0))
        self.register_buffer("sat_mask_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("sat_count", torch.tensor(0.0))
        self.register_buffer("ref_gnd_asym", torch.tensor(0.0))

        for name in ("z_ph_re", "z_ph_im", "z_dl_re", "z_dl_im", "z_th_re", "z_th_im"):
            self.register_buffer(name, torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("prev_p_dl_re", torch.tensor(1.0))
        self.register_buffer("prev_p_dl_im", torch.tensor(0.0))
        self.register_buffer("prev_p_th_re", torch.tensor(1.0))
        self.register_buffer("prev_p_th_im", torch.tensor(0.0))

        self.register_buffer("R_phrase", torch.tensor(0.0))
        self.register_buffer("R_delta", torch.tensor(0.0))
        self.register_buffer("R_theta", torch.tensor(0.0))
        self.register_buffer("coherence_gate", torch.tensor(0.0))
        self.register_buffer("dl_freq_hz", torch.tensor(2.2))
        self.register_buffer("th_freq_hz", torch.tensor(5.8))
        self.register_buffer("dl_phase_01", torch.tensor(0.0))
        self.register_buffer("th_phase_01", torch.tensor(0.0))

        self.register_buffer("z_re", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("z_im", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("psi_re", torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS))
        self.register_buffer("psi_im", torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS))
        self.register_buffer("psi_ref_re", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("psi_ref_im", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))

        self.register_buffer("dip_logp_4x120", torch.zeros(4, NUM_PAIRS))
        self.register_buffer("dip_osc_mean_4x120", torch.zeros(4, NUM_PAIRS))
        self.register_buffer("dip_osc_var_4x120", torch.full((4, NUM_PAIRS), 0.25))
        self.register_buffer("gate_in_120", torch.full((NUM_PAIRS,), 0.5))
        self.register_buffer("clear_out_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("prosp_120", torch.zeros(NUM_PAIRS))

        self.register_buffer("band_logp_ema", torch.zeros(6))
        self.register_buffer("band_bumps_6", torch.zeros(6))
        self.register_buffer("aperiodic_slope", torch.tensor(1.2))
        self.register_buffer("wm_gate_in", torch.tensor(0.5))
        self.register_buffer("wm_clear_out", torch.tensor(0.0))
        self.register_buffer("prosp_mode", torch.tensor(0.0))

        self.register_buffer("dip_var_120", torch.full((NUM_PAIRS,), 0.05))
        self.register_buffer("neural_rdm_16x16", torch.zeros(16, 16))
        self.register_buffer("M_content_GxLx120", torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS))
        self.register_buffer("wm_lga_deg", torch.tensor(90.0))
        self.register_buffer("wm_lgs", torch.tensor(0.8))
        self.register_buffer("rdm_fit_r", torch.tensor(0.0))
        self.register_buffer("wm_hrs", torch.tensor(0.0))

        self.register_buffer("fastg_slow_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("sens_novelty_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("wm_gate_transfer", torch.tensor(0.0))
        self.register_buffer("slot_route_4", torch.full((G_DELTA_SLOTS,), 0.25))

        self.register_buffer("rip_log_mean_16", torch.full((NUM_CHANNELS,), -6.0))
        self.register_buffer("rip_log_var_16", torch.full((NUM_CHANNELS,), 0.5))
        self.register_buffer("flank_log_mean_16", torch.full((NUM_CHANNELS,), -6.0))
        self.register_buffer("flank_log_var_16", torch.full((NUM_CHANNELS,), 0.5))
        self.register_buffer("corip_ch_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("corip_frac", torch.tensor(0.0))

        self.register_buffer("C_ref_6x16", torch.zeros(NUM_BANDS, NUM_CHANNELS))
        self.register_buffer("wave_vec_6x2", torch.zeros(NUM_BANDS, 2))
        self.register_buffer("wave_curl_6", torch.zeros(NUM_BANDS))
        self.register_buffer("wave_rel_cos_bg", torch.tensor(0.0))

        self.register_buffer("phrase_env_fast", torch.tensor(0.05))
        self.register_buffer("phrase_env_slow", torch.tensor(0.05))
        self.register_buffer("prev_ping_trig", torch.tensor(0.0))
        self.register_buffer("ping_age_sec", torch.tensor(1.0))
        self.register_buffer("ping_pre_120", init_s.clone())
        self.register_buffer("ping_uG_120", init_s.clone())
        self.register_buffer("ping_reactivation", torch.tensor(0.0))

        self.register_buffer("ac_hist_64x16", torch.zeros(64, NUM_CHANNELS))
        self.register_buffer("acf_var0", torch.tensor(1.0))
        self.register_buffer("acf_cov_6", torch.zeros(6))
        self.register_buffer("int_tau_ms", torch.tensor(45.0))
        self.register_buffer("nat_freq_hz", torch.tensor(10.0))
        self.register_buffer("eog_base", torch.tensor(0.08))
        self.register_buffer("eog_index", torch.tensor(0.0))

        self.register_buffer("eeg_trf_hist_256x16", torch.zeros(256, NUM_CHANNELS))
        for pfx, lag_init in (("aud", 130.0), ("vis", 120.0)):
            self.register_buffer(f"{pfx}_tag_hist_256", torch.zeros(256))
            self.register_buffer(f"{pfx}_tag_var", torch.tensor(1e-6))
            self.register_buffer(f"{pfx}_trf_pos_12x16", torch.zeros(12, NUM_CHANNELS))
            self.register_buffer(f"{pfx}_trf_neg_12x16", torch.zeros(12, NUM_CHANNELS))
            self.register_buffer(f"{pfx}_track_z", torch.tensor(0.0))
            self.register_buffer(f"{pfx}_lag_ms", torch.tensor(lag_init))
        self.register_buffer("prob_listening", torch.tensor(0.0))
        self.register_buffer("prob_watching", torch.tensor(0.0))
        self.register_buffer("region_probs_6", torch.full((6,), 1.0 / 6.0))
        self.register_buffer("region_pred_idx", torch.tensor(3.0))
        self.register_buffer("region_conf", torch.tensor(0.17))

        self.register_buffer("C_bands_6x120", torch.zeros(NUM_BANDS, NUM_PAIRS))
        self.register_buffer("M_bar_6xGxLx120", torch.zeros(NUM_BANDS, G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS))
        self.register_buffer("M_word_GxLx120", torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS))
        self.register_buffer("w_delta_G", torch.full((G_DELTA_SLOTS,), 1.0 / G_DELTA_SLOTS))
        self.register_buffer("w_theta_L", torch.full((L_THETA_SLOTS,), 1.0 / L_THETA_SLOTS))

        self.register_buffer("s_state_120", init_s.clone())
        self.register_buffer("v_chord_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("v_chord_base", torch.zeros(NUM_PAIRS))
        self.register_buffer("v_sagitta_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("v_temp_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("p_beta_120", init_s.clone())
        self.register_buffer("e_gamma_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("c_rip_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("S_cur_Lx120", torch.zeros(L_THETA_SLOTS, NUM_PAIRS))
        self.register_buffer("burst_z_120", torch.zeros(NUM_PAIRS))

        self.register_buffer("_sim_step", torch.zeros(1))
        self.register_buffer("_sim_ch", torch.arange(NUM_CHANNELS, dtype=torch.float32))
        self.register_buffer("_sim_idx_8", torch.arange(8, dtype=torch.float32))
        self.register_buffer("_sim_x", cx * 0.08)
        self.register_buffer("_sim_y", cy * 0.08)

        self.to(self.device)

    @torch.no_grad()
    def set_gain_pga(self, gain_pga: float):
        g = max(1.0, float(gain_pga))
        self.gain_pga = g
        self.uv_scale = float((1.2 / g / 8388607.0) * 1e6)
        self.rail_uv_gpu.fill_(0.98 * (1.2 / g) * 1e6)

    @torch.no_grad()
    def unpack_freeeeg16_payload_gpu(self, payload_Mx48_uint8: torch.Tensor) -> torch.Tensor:
        b = payload_Mx48_uint8.to(device=self.device, dtype=torch.int32).view(-1, NUM_CHANNELS, 3)
        val = (b[:, :, 0] << 16) | (b[:, :, 1] << 8) | b[:, :, 2]
        return torch.where(val >= 0x800000, val - 0x1000000, val).to(torch.float32) * self.uv_scale

    @torch.no_grad()
    def synthesize_eeg_sample_gpu(self, n_samples: int = 1) -> torch.Tensor:
        t = (self._sim_step + self._sim_idx_8[:n_samples]) / self.eeg_fs
        self._sim_step.add_(float(n_samples))
        tc, ch, sx, sy = t.unsqueeze(1), self._sim_ch.unsqueeze(0), self._sim_x.unsqueeze(0), self._sim_y.unsqueeze(0)
        phi_dl = 2.0 * math.pi * (2.28 * tc + 0.08 * torch.sin(2.0 * math.pi * 0.05 * tc))
        phi_th = 2.0 * phi_dl
        beta_r = 0.45 + 0.55 * torch.relu(-torch.cos(0.5 * phi_dl))
        gam_g = 1.0 - 0.50 * beta_r
        pat_rot = torch.sin(2.0 * math.pi * 0.11 * tc)
        rip = torch.pow(torch.relu(torch.sin(2.0 * math.pi * 1.15 * tc)), 14.0) * torch.exp(-0.5 * ((ch - (7.5 + 5.5 * pat_rot)) / 2.6) ** 2)
        wf = sx * torch.cos(0.4 * tc) + sy * torch.sin(0.4 * tc)
        return (
            26.0 * torch.sin(phi_dl + 0.35 * wf)
            + 22.0 * torch.sin(phi_th + 0.45 * sy * torch.cos(2.0 * math.pi * 0.07 * tc))
            + 12.0 * beta_r * torch.sin(2.0 * math.pi * 10.6 * tc - 0.55 * wf)
            + 15.0 * beta_r * torch.cos(2.0 * math.pi * 20.0 * tc - 0.65 * wf)
            + 13.0 * gam_g * torch.sin(2.0 * math.pi * 74.0 * tc + 0.70 * wf)
            + 14.0 * gam_g * torch.sin(2.0 * math.pi * 40.0 * tc + 0.50 * (sx * pat_rot + sy))
            + 20.0 * rip * torch.sin(2.0 * math.pi * 89.5 * tc + 0.20 * sx)
        )

    @staticmethod
    def _ciplv_real(psi_re: torch.Tensor, psi_im: torch.Tensor, eps_reg: float = 0.16) -> torch.Tensor:
        re_c = psi_re.clamp(-0.995, 0.995)
        return (psi_im * torch.rsqrt(1.0 - re_c * re_c + eps_reg)).clamp(-1.0, 1.0)

    @staticmethod
    def _unit_vec(v: torch.Tensor) -> torch.Tensor:
        return v * torch.rsqrt((v * v).sum() + 1e-6)

    @torch.no_grad()
    def step_single_gpu(
        self,
        x_t: torch.Tensor,
        topdown_beta_120: torch.Tensor | None = None,
        bottomup_error_120: torch.Tensor | None = None,
        lateral_state_120: torch.Tensor | None = None,
        ping_trigger: torch.Tensor | None = None,
        aud_tag: torch.Tensor | None = None,
        vis_tag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # STRICT SCIENTIFIC DATA INTEGRITY:
        # Store 100% unaltered raw ADC signal (x_t). NEVER zero, clip, or mute any channel!
        self.last_raw_16.copy_(x_t)
        self.eeg_ring_256x16.copy_(torch.roll(self.eeg_ring_256x16, shifts=-1, dims=0))
        self.eeg_ring_256x16[-1].copy_(x_t)

        # Read-only ADC rail diagnostic flag (does NOT alter signal!)
        sat_now = (x_t.abs() >= self.rail_uv_gpu).to(torch.float32)
        self.sat_mask_16.copy_(sat_now)
        self.sat_count.copy_(sat_now.sum())

        self.dc_state.add_(x_t - self.dc_state, alpha=self.alpha_dc)
        x_ac_raw = x_t - self.dc_state

        # Analysis-only 50 Hz + 100 Hz IIR Notch (raw ring stays 100% untouched)
        y50 = self.n50_b0 * x_ac_raw + self.n50_z1
        n50_z1_next = self.n50_b1 * x_ac_raw - self.n50_a1 * y50 + self.n50_z2
        self.n50_z2.copy_(self.n50_b2 * x_ac_raw - self.n50_a2 * y50)
        self.n50_z1.copy_(n50_z1_next)

        x_ac = self.n100_b0 * y50 + self.n100_z1
        n100_z1_next = self.n100_b1 * y50 - self.n100_a1 * x_ac + self.n100_z2
        self.n100_z2.copy_(self.n100_b2 * y50 - self.n100_a2 * x_ac)
        self.n100_z1.copy_(n100_z1_next)

        self.ch_rms_16.lerp_(x_ac_raw.abs(), 0.04)
        rms_raw_now = torch.sqrt((x_ac_raw * x_ac_raw).mean() + 1e-6)
        rms_clean_now = torch.sqrt((x_ac * x_ac).mean() + 1e-6)
        hum_now = (torch.sqrt(((x_ac_raw - x_ac) ** 2).mean() + 1e-6) / (rms_raw_now + 1e-3)).clamp(0.0, 1.0)
        self.rms_raw_uv.lerp_(rms_raw_now, 0.02)
        self.rms_uv.lerp_(rms_clean_now, 0.02)
        self.hum50_ratio.lerp_(hum_now, 0.02)

        self.lp25_state_16.lerp_(x_ac, self.alpha_lp25)
        x_th_clean = x_ac - self.lp25_state_16

        self.lp30_state_16.lerp_(x_ac, self.alpha_lp30)
        self.ch_trf_var_16.lerp_(self.lp30_state_16 * self.lp30_state_16 + 1.0, 0.01)
        x_trf_16 = self.lp30_state_16 * torch.rsqrt(self.ch_trf_var_16 + 1.0)

        r_ref = torch.sqrt((x_ac.index_select(0, self.ref_ring_idx) ** 2).mean() + 1e-6)
        r_gnd = torch.sqrt((x_ac.index_select(0, self.gnd_ring_idx) ** 2).mean() + 1e-6)
        self.ref_gnd_asym.lerp_(((r_gnd - r_ref) / (r_gnd + r_ref + 1e-3)).clamp(-1.0, 1.0), 0.02)

        self.ac_hist_64x16.copy_(torch.roll(self.ac_hist_64x16, shifts=1, dims=0))
        self.ac_hist_64x16[0].copy_(x_ac)
        self.acf_var0.lerp_((x_ac * x_ac).mean(), self.alpha_acf)
        lag_vals = self.ac_hist_64x16.index_select(0, self.acf_lags_6)
        self.acf_cov_6.lerp_((lag_vals * x_ac.unsqueeze(0)).mean(dim=1), self.alpha_acf)
        self.int_tau_ms.lerp_((torch.relu((self.acf_cov_6 / (self.acf_var0 + 1e-4)).clamp(-1.0, 1.0)) * self.acf_dt_weights_6).sum().clamp(5.0, 140.0), 0.05)

        auto_inv = 1.0 / (self.rms_uv.clamp(min=8.0) * 1.5)
        x_glob = torch.tanh(x_ac * auto_inv).unsqueeze(0)
        x_th_glob = torch.tanh(x_th_clean * auto_inv * 1.4).unsqueeze(0)
        x_in = torch.tanh((x_ac - x_ac.mean()) * auto_inv * 1.2).unsqueeze(0)
        if self.fpga_sim_q15:
            x_glob, x_th_glob, x_in = quantize_q15(x_glob), quantize_q15(x_th_glob), quantize_q15(x_in)

        # 2. Kuramoto Delta & Drift-Free Theta PLLs
        nph_re = self.ph_c * self.z_ph_re - self.ph_s * self.z_ph_im + self.ph_g * x_glob
        nph_im = self.ph_s * self.z_ph_re + self.ph_c * self.z_ph_im
        self.z_ph_re.copy_(nph_re); self.z_ph_im.copy_(nph_im)
        ph_amp = torch.sqrt((self.z_ph_re ** 2 + self.z_ph_im ** 2).mean() + 1e-8)
        self.phrase_env_fast.lerp_(ph_amp, self.alpha_ph_fast)
        self.phrase_env_slow.lerp_(ph_amp, self.alpha_ph_slow)

        ndl_re = self.dl_c * self.z_dl_re - self.dl_s * self.z_dl_im + self.dl_g * x_glob
        ndl_im = self.dl_s * self.z_dl_re + self.dl_c * self.z_dl_im
        nth_re = self.th_c * self.z_th_re - self.th_s * self.z_th_im + self.th_g * x_th_glob
        nth_im = self.th_s * self.z_th_re + self.th_c * self.z_th_im
        self.z_dl_re.copy_(ndl_re); self.z_dl_im.copy_(ndl_im)
        self.z_th_re.copy_(nth_re); self.z_th_im.copy_(nth_im)

        dl_m2 = self.z_dl_re ** 2 + self.z_dl_im ** 2
        u_dl = torch.rsqrt(dl_m2 + 1e-8)
        dl_kr, dl_ki = (self.z_dl_re * u_dl).mean(), (self.z_dl_im * u_dl).mean()
        r_dl_now = torch.sqrt(dl_kr * dl_kr + dl_ki * dl_ki + 1e-8).clamp(0.0, 1.0)
        p_dl_re, p_dl_im = dl_kr / (r_dl_now + 1e-6), dl_ki / (r_dl_now + 1e-6)

        u_th = torch.rsqrt(self.z_th_re ** 2 + self.z_th_im ** 2 + 1e-8)
        th_kr, th_ki = (self.z_th_re * u_th).mean(), (self.z_th_im * u_th).mean()
        r_th_now = torch.sqrt(th_kr * th_kr + th_ki * th_ki + 1e-8).clamp(0.0, 1.0)
        p_th_re, p_th_im = th_kr / (r_th_now + 1e-6), th_ki / (r_th_now + 1e-6)

        self.R_delta.lerp_(r_dl_now, 0.05)
        self.R_theta.lerp_(r_th_now, 0.05)
        self.coherence_gate.lerp_((torch.sqrt(self.R_delta * self.R_theta + 1e-6) * 1.45 - 0.12).clamp(0.0, 1.0) * torch.tanh(self.rms_uv * 0.15), 0.08)

        eog_amp = torch.sqrt(dl_m2.mean() + 1e-8)
        self.eog_base.lerp_(eog_amp, self.alpha_eog_base)
        self.eog_index.lerp_((torch.relu((eog_amp / (self.eog_base + 1e-4)) - 1.85) * torch.sigmoid(5.0 * (r_dl_now - 0.70)) * torch.tanh(self.rms_uv / 42.0)).clamp(0.0, 1.0), self.alpha_eog_idx)

        self.prev_p_dl_re.copy_(p_dl_re); self.prev_p_dl_im.copy_(p_dl_im)
        self.prev_p_th_re.copy_(p_th_re); self.prev_p_th_im.copy_(p_th_im)

        # 3. 48x16 ENBW-Normalized Filterbank + 6 Filtered Band Waves
        n_re = self.c_rot * self.z_re - self.s_rot * self.z_im + self.g_in * x_in
        n_im = self.s_rot * self.z_re + self.c_rot * self.z_im
        if self.fpga_sim_q15:
            n_re, n_im = quantize_q15(n_re), quantize_q15(n_im)
        self.z_re.copy_(n_re); self.z_im.copy_(n_im)

        w6_now = torch.stack([
            self.z_re[0:8].mean(), self.z_re[8:16].mean(), self.z_re[16:19].mean(),
            self.z_re[19:24].mean(), self.z_re[24:32].mean(), self.z_re[32:40].mean(),
        ])
        self.band_ring_256x6.copy_(torch.roll(self.band_ring_256x6, shifts=-1, dims=0))
        self.band_ring_256x6[-1].copy_(w6_now)

        mag2_48x16 = self.z_re ** 2 + self.z_im ** 2
        inv_m = torch.rsqrt(mag2_48x16 + 1e-8)
        p_re, p_im = self.z_re * inv_m, self.z_im * inv_m

        psd_48x16 = mag2_48x16 / self.enbw_gain_48.unsqueeze(1)
        psd_48 = psd_48x16.mean(dim=1)
        self.psd_48_ema.lerp_(psd_48, 0.08)
        psd_6x8 = psd_48.view(NUM_BANDS, BINS_PER_GROUP)

        band_psd_6 = torch.stack([psd_48[0:8].mean(), psd_48[8:16].mean(), psd_48[16:19].mean(), psd_48[19:24].mean(), psd_48[24:32].mean(), psd_48[32:40].mean()])
        self.band_logp_ema.lerp_(torch.log(band_psd_6 + 1e-7), self.alpha_band_env)
        self.aperiodic_slope.lerp_((self.band_logp_ema * self.slope_w6).sum().clamp(-1.0, 4.5), self.alpha_slope)
        log_m6 = self.band_logp_ema.mean()
        bumps_6 = torch.relu(self.band_logp_ema - (log_m6 - self.aperiodic_slope * self.x_f6))
        self.band_bumps_6.copy_(bumps_6)

        flat_dl8 = torch.log(psd_48[0:8] + 1e-7) - (log_m6 - self.aperiodic_slope * self.x_f24[0:8])
        flat_th8 = torch.log(psd_48[8:16] + 1e-7) - (log_m6 - self.aperiodic_slope * self.x_f24[8:16])
        dl_hz_now = (torch.softmax(flat_dl8 * 3.5, dim=0) * self.freqs_24[0:8]).sum().clamp(1.1, 3.4)
        th_hz_now = (torch.softmax(flat_th8 * 3.5, dim=0) * self.freqs_24[8:16]).sum().clamp(3.8, 8.4)
        self.dl_freq_hz.lerp_(dl_hz_now, 0.025)
        self.th_freq_hz.lerp_(th_hz_now, 0.030)

        dl_a = self.dl_phase_01 * (2.0 * math.pi)
        self.dl_phase_01.add_((self.dl_freq_hz / self.eeg_fs) + (0.045 * self.R_delta) * (p_dl_im * torch.cos(dl_a) - p_dl_re * torch.sin(dl_a))).remainder_(1.0)
        th_a = self.th_phase_01 * (2.0 * math.pi)
        self.th_phase_01.add_((self.th_freq_hz / self.eeg_fs) + (0.060 * self.R_theta) * (p_th_im * torch.cos(th_a) - p_th_re * torch.sin(th_a))).remainder_(1.0)

        w_dl = torch.softmax(3.5 * (torch.cos(self.dl_phase_01 * 2.0 * math.pi) * self.cos_mu_G + torch.sin(self.dl_phase_01 * 2.0 * math.pi) * self.sin_mu_G), dim=0)
        w_th = torch.softmax(4.0 * (torch.cos(self.th_phase_01 * 2.0 * math.pi) * self.cos_nu_L + torch.sin(self.th_phase_01 * 2.0 * math.pi) * self.sin_nu_L), dim=0)
        self.w_delta_G.copy_(w_dl); self.w_theta_L.copy_(w_th)

        lp_4x16 = torch.log(torch.stack([
            psd_48x16[16:19].mean(dim=0), psd_48x16[19:24].mean(dim=0),
            psd_48x16[24:32].mean(dim=0), psd_48x16[32:40].mean(dim=0),
        ], dim=0) + 1e-7)
        lp_4x120 = 0.5 * (lp_4x16.index_select(1, self.pair_i_120) + lp_4x16.index_select(1, self.pair_j_120))
        self.dip_logp_4x120.lerp_(lp_4x120, self.alpha_band_env)
        d_osc = (self.dip_logp_4x120 - self.dip_logp_4x120.mean(dim=0, keepdim=True)) - self.dip_osc_mean_4x120
        self.dip_osc_mean_4x120.add_(d_osc, alpha=self.alpha_band_base)
        self.dip_osc_var_4x120.lerp_(d_osc * d_osc, self.alpha_band_base)
        z4 = (d_osc * torch.rsqrt(self.dip_osc_var_4x120 + 0.05)).clamp(-3.5, 3.5)
        b_al, b_be, b_sg, b_fg = z4[0], z4[1], z4[2], z4[3]
        b_gam = torch.maximum(b_fg, b_sg)

        bump_lobeta = torch.relu(torch.log(psd_48[19:21].mean() + 1e-7) - (log_m6 - self.aperiodic_slope * self.x_f24[19:21].mean()))
        bump_hibeta = torch.relu(torch.log(psd_48[21:24].mean() + 1e-7) - (log_m6 - self.aperiodic_slope * self.x_f24[21:24].mean()))
        self.nat_freq_hz.lerp_((torch.softmax(torch.relu(torch.log(psd_48[:24] + 1e-7) - (log_m6 - self.aperiodic_slope * self.x_f24)) * 3.5, dim=0) * self.freqs_24).sum(), 0.04)

        # 4. Energy-Weighted 8-Bin ciPLV (120 + 16 REF dipoles) & 136-Dipole Traveling Waves
        c_re = torch.bmm(p_re.unsqueeze(2), p_re.unsqueeze(1)) + torch.bmm(p_im.unsqueeze(2), p_im.unsqueeze(1))
        c_im = torch.bmm(p_im.unsqueeze(2), p_re.unsqueeze(1)) - torch.bmm(p_re.unsqueeze(2), p_im.unsqueeze(1))
        self.psi_re.add_((c_re.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120) - self.psi_re) * self.alpha_psi_48)
        self.psi_im.add_((c_im.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120) - self.psi_im) * self.alpha_psi_48)

        pr_r = p_re.index_select(1, self.ref_ring_idx).mean(dim=1, keepdim=True)
        pi_r = p_im.index_select(1, self.ref_ring_idx).mean(dim=1, keepdim=True)
        p_inv = torch.rsqrt(pr_r * pr_r + pi_r * pi_r + 1e-8)
        p_ref_re, p_ref_im = pr_r * p_inv, pi_r * p_inv
        self.psi_ref_re.add_(((p_re * p_ref_re + p_im * p_ref_im) - self.psi_ref_re) * self.alpha_psi_48)
        self.psi_ref_im.add_(((p_im * p_ref_re - p_re * p_ref_im) - self.psi_ref_im) * self.alpha_psi_48)

        sub_w = (psd_6x8 + 1e-7) / (psd_6x8.sum(dim=1, keepdim=True) + 8e-7)
        psi_re_6 = (self.psi_re.view(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w.unsqueeze(-1)).sum(dim=1)
        psi_im_6 = (self.psi_im.view(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w.unsqueeze(-1)).sum(dim=1)
        C_6x120 = self._ciplv_real(psi_re_6, psi_im_6)
        C_ref_6 = self._ciplv_real(
            (self.psi_ref_re.view(NUM_BANDS, BINS_PER_GROUP, NUM_CHANNELS) * sub_w.unsqueeze(-1)).sum(dim=1),
            (self.psi_ref_im.view(NUM_BANDS, BINS_PER_GROUP, NUM_CHANNELS) * sub_w.unsqueeze(-1)).sum(dim=1),
        )
        self.C_bands_6x120.copy_(C_6x120); self.C_ref_6x16.copy_(C_ref_6)

        v_theta, v_beta, v_slowg, v_fastg, v_rip = C_6x120[1], C_6x120[2], C_6x120[3], C_6x120[4], C_6x120[5]
        if bottomup_error_120 is not None:
            v_fastg = v_fastg + bottomup_error_120 * 0.45

        C_6x136 = torch.cat([C_6x120, C_ref_6], dim=1)
        wx_6, wy_6, wc_6 = torch.mv(C_6x136, self.ux_136), torch.mv(C_6x136, self.uy_136), torch.mv(C_6x136, self.curl_w_136)
        self.wave_vec_6x2.copy_(torch.stack([wx_6, wy_6], dim=1))
        self.wave_curl_6.copy_(wc_6)
        inv_wb = torch.rsqrt(wx_6[2] ** 2 + wy_6[2] ** 2 + 1e-8)
        inv_wg = torch.rsqrt(wx_6[4] ** 2 + wy_6[4] ** 2 + 1e-8)
        self.wave_rel_cos_bg.lerp_(((wx_6[2] * inv_wb) * (wx_6[4] * inv_wg) + (wy_6[2] * inv_wb) * (wy_6[4] * inv_wg)).clamp(-1.0, 1.0), 0.08)

        # 5. Activity-Silent Per-Dipole Push-Pull Gate & Multi-Band 23,040-D Cortical WM Write
        p_beta_u = self._unit_vec(v_beta if topdown_beta_120 is None else (v_beta * 0.55 + topdown_beta_120 * 0.45))
        pred_err = self._unit_vec(v_fastg) - p_beta_u
        err_120 = (pred_err.abs() * math.sqrt(float(NUM_PAIRS))).clamp(0.25, 1.60)

        gate_in_now = torch.sigmoid(1.2 * (b_gam - 0.55 * b_be - 0.35 * b_al))
        clear_drv = torch.relu(b_be - 0.45) * torch.relu(0.65 - b_gam)
        tau_scale = (45.0 / self.int_tau_ms.clamp(15.0, 120.0)).clamp(0.40, 2.20)
        clear_rate = (self.eta_clear * 0.45 * clear_drv * tau_scale).clamp(0.0, 0.06)
        prosp_now = torch.tanh(0.9 * (b_sg - b_fg))

        self.gate_in_120.lerp_(gate_in_now, 0.15)
        self.clear_out_120.lerp_(clear_drv.clamp(0.0, 1.0), 0.15)
        self.prosp_120.lerp_(prosp_now, self.alpha_prosp)
        self.wm_gate_in.copy_(self.gate_in_120.mean())
        self.wm_clear_out.copy_(self.clear_out_120.mean())
        self.prosp_mode.copy_(self.prosp_120.mean())

        p_now = 0.5 * (1.0 + prosp_now)
        v_gam_now = (1.0 - p_now) * v_fastg + p_now * v_slowg
        v_wm_now = 0.28 * v_theta + 0.24 * v_beta + 0.48 * v_gam_now

        write_gate_120 = 0.20 + 0.80 * torch.sigmoid(4.0 * (gate_in_now - 0.45))
        eff_write = self.eta_write * err_120 * write_gate_120
        write_GxLx120 = (w_dl[:, None] * w_th[None, :]).unsqueeze(-1) * eff_write.view(1, 1, NUM_PAIRS)

        self.M_word_GxLx120.mul_(1.0 - clear_rate.view(1, 1, NUM_PAIRS))
        self.M_bar_6xGxLx120.add_(write_GxLx120.unsqueeze(0) * (C_6x120[:, None, None, :] - self.M_bar_6xGxLx120))
        self.M_word_GxLx120.add_(write_GxLx120 * (v_wm_now.view(1, 1, NUM_PAIRS) - self.M_word_GxLx120))

        # 6. 120-D Trajectory & 89.5 Hz Anti-EMG Co-Ripples
        S_cur = torch.einsum("g,gld->ld", w_dl, self.M_word_GxLx120)
        z_past, z_now, z_fut = S_cur[0:2].mean(dim=0), S_cur[3:5].mean(dim=0), S_cur[6:8].mean(dim=0)
        raw_chord = z_fut - z_past
        self.v_chord_base.lerp_(raw_chord, self.alpha_vel_base)
        v_chord = raw_chord - self.v_chord_base
        rel_mid = z_now - z_past
        v_sag = rel_mid - ((rel_mid * raw_chord).sum() / ((raw_chord * raw_chord).sum() + 1e-5)) * raw_chord
        st_p, st_f = (z_now - z_past).abs(), (z_fut - z_now).abs()

        s_next = self.s_state_120 + self.alpha_vel * v_chord + self.alpha_pred * (p_beta_u - self.s_state_120)
        if lateral_state_120 is not None:
            s_next = s_next + 0.12 * (lateral_state_120 - self.s_state_120)
        self.s_state_120.copy_(self._unit_vec(s_next))
        self.S_cur_Lx120.copy_(S_cur); self.v_chord_120.copy_(v_chord); self.v_sagitta_120.copy_(v_sag)
        self.v_temp_120.copy_((st_f - st_p) / (st_f + st_p + 1e-4))
        self.p_beta_120.copy_(p_beta_u); self.e_gamma_120.copy_(pred_err); self.c_rip_120.copy_(v_rip)

        l_rip = torch.log(mag2_48x16[41:47].mean(dim=0) + 1e-7)
        l_flk = torch.log(torch.maximum(mag2_48x16[32:35].mean(dim=0), mag2_48x16[47]) + 1e-7)
        d_rip = l_rip - self.rip_log_mean_16
        self.rip_log_mean_16.add_(d_rip, alpha=self.alpha_burst)
        self.rip_log_var_16.lerp_(d_rip * d_rip, self.alpha_burst)
        z_rip = (d_rip * torch.rsqrt(self.rip_log_var_16 + 0.05)).clamp(-3.5, 5.0)
        d_flk = l_flk - self.flank_log_mean_16
        self.flank_log_mean_16.add_(d_flk, alpha=self.alpha_burst)
        self.flank_log_var_16.lerp_(d_flk * d_flk, self.alpha_burst)
        z_flk = (d_flk * torch.rsqrt(self.flank_log_var_16 + 0.05)).clamp(-3.5, 5.0)
        self.corip_ch_16.lerp_(torch.sigmoid(2.2 * (torch.relu(z_rip - 0.85 * torch.relu(z_flk)) - 1.6)), self.alpha_corip)
        self.corip_frac.copy_(self.corip_ch_16.mean())
        rip_plv = torch.sqrt(psi_re_6[5] ** 2 + psi_im_6[5] ** 2 + 1e-8).clamp(0.0, 1.0)
        co_pair = self.corip_ch_16.index_select(0, self.pair_i_120) * self.corip_ch_16.index_select(0, self.pair_j_120)
        self.burst_z_120.copy_((3.0 * co_pair * rip_plv * (1.0 + 2.0 * self.corip_frac)).clamp(0.0, 3.0))

        # 7. Factorized Content, Toroidal RDM, Sensory Subspace & Passive TRF/Region
        mu_120 = self.M_word_GxLx120.mean(dim=(0, 1))
        u_G = self.M_word_GxLx120.mean(dim=1) - mu_120.unsqueeze(0)
        u_L = self.M_word_GxLx120.mean(dim=0) - mu_120.unsqueeze(0)
        self.M_content_GxLx120.copy_(self.M_word_GxLx120 - mu_120.view(1, 1, NUM_PAIRS) - u_G.unsqueeze(1) - u_L.unsqueeze(0))

        self.dip_var_120.lerp_(((self.M_word_GxLx120 - mu_120.view(1, 1, NUM_PAIRS)) ** 2).mean(dim=(0, 1)) + 0.01, self.alpha_dip_var)
        M_16w = self.M_word_GxLx120.view(G_DELTA_SLOTS, 4, 2, NUM_PAIRS).mean(dim=2).reshape(16, NUM_PAIRS) * torch.rsqrt(self.dip_var_120 + 0.015).unsqueeze(0)
        sq16 = (M_16w * M_16w).sum(dim=1, keepdim=True)
        rdm16 = torch.sqrt((sq16 + sq16.T - 2.0 * torch.mm(M_16w, M_16w.T)).clamp(min=1e-6))
        self.neural_rdm_16x16.copy_(rdm16)
        rdm_c = rdm16.reshape(256).index_select(0, self.flat_triu_120)
        rdm_c = rdm_c - rdm_c.mean()
        rdm_u = rdm_c * torch.rsqrt((rdm_c * rdm_c).sum() + 1e-6)
        corr_171 = torch.mv(self.rdm_models_171x120, rdm_u)
        w_m = torch.softmax(corr_171 * 12.0, dim=0)
        self.rdm_fit_r.lerp_(corr_171.amax().clamp(0.0, 1.0), 0.08)
        self.wm_lga_deg.lerp_((w_m * self.rdm_lga_table_171).sum(), 0.08)
        self.wm_lgs.lerp_((w_m * self.rdm_lgs_table_171).sum(), 0.08)
        self.wm_hrs.lerp_((rdm_u * self.rdm_orth_120).sum() - (rdm_u * self.rdm_chain_120).sum(), 0.08)

        q0 = self._unit_vec(u_G[0])
        q1 = self._unit_vec(u_G[1] - (u_G[1] * q0).sum() * q0)
        q2 = self._unit_vec(u_G[2] - (u_G[2] * q0).sum() * q0 - (u_G[2] * q1).sum() * q1)
        q3 = self._unit_vec(u_G[3] - (u_G[3] * q0).sum() * q0 - (u_G[3] * q1).sum() * q1 - (u_G[3] * q2).sum() * q2)
        self.fastg_slow_120.lerp_(v_wm_now, self.alpha_sens_slow)
        x_sens = v_wm_now - self.fastg_slow_120
        c0, c1, c2, c3 = (x_sens * q0).sum(), (x_sens * q1).sum(), (x_sens * q2).sum(), (x_sens * q3).sum()
        self.sens_novelty_120.copy_(x_sens - (c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3))
        vaf = (c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3) / ((x_sens * x_sens).sum() + 1e-6)
        self.wm_gate_transfer.lerp_(((vaf - 4.0 / NUM_PAIRS) / 0.45).clamp(0.0, 1.0), 0.10)
        uG_u = u_G * torch.rsqrt((u_G * u_G).sum(dim=1, keepdim=True) + 1e-6)
        se4 = (torch.mv(uG_u, x_sens) ** 2) + 1e-6
        self.slot_route_4.lerp_(se4 / se4.sum(), 0.12)

        trig_val = (self.dl_phase_01 < 0.05).to(torch.float32) if ping_trigger is None else ping_trigger
        is_trig = (trig_val > 0.5) & (self.prev_ping_trig <= 0.5)
        self.prev_ping_trig.copy_(trig_val)
        self.ping_age_sec.copy_(torch.where(is_trig, torch.zeros_like(self.ping_age_sec), (self.ping_age_sec + 1.0 / self.eeg_fs).clamp(max=2.0)))
        v_pr = self._unit_vec(v_beta + v_slowg)
        self.ping_pre_120.copy_(torch.where(is_trig, v_pr, self.ping_pre_120))
        self.ping_uG_120.copy_(torch.where(is_trig, self._unit_vec(torch.mv(u_G.T, w_dl)), self.ping_uG_120))
        self.ping_reactivation.add_(torch.exp(-0.5 * ((self.ping_age_sec - 0.330) / 0.065) ** 2) * 0.15 * ((torch.sqrt(((v_pr - self.ping_pre_120) ** 2).sum() + 1e-6) * 0.7 * (0.35 + 0.65 * (v_pr * self.ping_uG_120).sum().abs())).clamp(0.0, 1.0) - self.ping_reactivation))

        self.eeg_trf_hist_256x16.copy_(torch.roll(self.eeg_trf_hist_256x16, shifts=1, dims=0))
        self.eeg_trf_hist_256x16[0].copy_(x_trf_16)
        ym = self.eeg_trf_hist_256x16[128]
        for pfx, tag, prob_buf in (("aud", aud_tag, self.prob_listening), ("vis", vis_tag, self.prob_watching)):
            tv = self._zero_scalar if tag is None else tag
            t_var, t_hist = getattr(self, f"{pfx}_tag_var"), getattr(self, f"{pfx}_tag_hist_256")
            trf_p, trf_n = getattr(self, f"{pfx}_trf_pos_12x16"), getattr(self, f"{pfx}_trf_neg_12x16")
            t_z, t_lag = getattr(self, f"{pfx}_track_z"), getattr(self, f"{pfx}_lag_ms")
            t_var.lerp_(tv * tv, self.alpha_trf)
            t_hist.copy_(torch.roll(t_hist, shifts=1, dims=0)); t_hist[0].copy_(tv)
            trf_p.lerp_(t_hist.index_select(0, self.track_pos_idx_12).unsqueeze(1) * ym.unsqueeze(0), self.alpha_trf)
            trf_n.lerp_(t_hist.index_select(0, self.track_neg_idx_12).unsqueeze(1) * ym.unsqueeze(0), self.alpha_trf)
            pp, pn = (trf_p * trf_p).mean(dim=1), (trf_n * trf_n).mean(dim=1)
            pnm = pn.mean()
            pns = torch.sqrt(((pn - pnm) ** 2).mean() + 1e-10)
            has_t = torch.sigmoid(40.0 * (torch.sqrt(t_var + 1e-8) - 0.05))
            t_z.lerp_(((pp.amax() - pnm) / (pns + pnm * 0.25 + 1e-6)).clamp(-2.0, 12.0) * has_t, 0.06)
            t_lag.lerp_((torch.softmax((pp / (pnm + 1e-6)).clamp(0.0, 10.0) * 1.8, dim=0) * self.track_lags_ms_12).sum(), 0.06)
            prob_buf.lerp_(torch.sigmoid(1.25 * (t_z - 1.35)) * has_t, 0.06)

        f_int, f_sl, f_eog, nf = (self.int_tau_ms - 45.0) / 30.0, self.aperiodic_slope - 1.0, self.eog_index, self.nat_freq_hz
        aud_ev = self.prob_listening * (self.aud_track_z / 3.0).clamp(0.0, 2.0)
        vis_ev = self.prob_watching * (self.vis_track_z / 3.0).clamp(0.0, 2.0)
        ve = vis_ev * torch.exp(-0.5 * ((self.vis_lag_ms - 85.0) / 30.0) ** 2)
        vm = vis_ev * torch.exp(-0.5 * ((self.vis_lag_ms - 140.0) / 35.0) ** 2)
        vl = vis_ev * torch.exp(-0.5 * ((self.vis_lag_ms - 190.0) / 40.0) ** 2)
        am = aud_ev * torch.exp(-0.5 * ((self.aud_lag_ms - 115.0) / 35.0) ** 2)
        al = aud_ev * torch.exp(-0.5 * ((self.aud_lag_ms - 180.0) / 40.0) ** 2)
        b_th, b_al_b, b_gm = bumps_6[1], bumps_6[2], 0.5 * (bumps_6[4] + bumps_6[5])
        sc = torch.stack([
            2.1 * b_al_b - 1.4 * f_int - 2.4 * f_eog - 0.7 * bump_hibeta - 0.6 * f_sl + 0.4 * b_gm - 0.45 * (nf - 10.0).abs() / 4.0 + 2.8 * ve - 0.6 * am,
            1.4 * b_al_b + 1.3 * bump_lobeta - 0.4 * f_int.abs() - 1.9 * f_eog - 0.40 * (nf - 12.5).abs() / 5.0 + 2.2 * vm + 0.6 * am,
            1.6 * bump_lobeta + 1.6 * bump_hibeta - 1.5 * f_eog - 0.4 * f_int.abs() - 0.40 * (nf - 18.0).abs() / 6.0 + 1.4 * am,
            1.7 * b_th + 0.5 * f_int - 0.5 * (f_eog - 0.22).abs() - 0.7 * b_al_b - 0.35 * (nf - 6.5).abs() / 4.0 + 2.4 * am + 0.6 * vl,
            1.9 * bump_hibeta + 0.9 * f_int + 0.6 * f_sl + 0.5 * f_eog - 1.0 * b_al_b - 0.40 * (nf - 22.0).abs() / 6.0 + 1.5 * al + 1.2 * vl,
            2.6 * f_eog + 1.5 * f_int + 1.1 * b_th + 0.8 * f_sl - 1.3 * b_al_b - 0.8 * bump_hibeta + 1.2 * al + 1.2 * vl,
        ])
        self.region_probs_6.lerp_(torch.softmax(sc, dim=0), self.alpha_region)
        rmax, rarg = torch.max(self.region_probs_6, dim=0)
        self.region_pred_idx.copy_(rarg.to(torch.float32)); self.region_conf.copy_(rmax)
        return self.s_state_120

    @torch.no_grad()
    def step_samples_gpu(self, x_Mx16: torch.Tensor, **kw) -> torch.Tensor:
        x_gpu = x_Mx16 if x_Mx16.device == self.device else x_Mx16.to(self.device, dtype=torch.float32)
        if x_gpu.ndim == 1:
            return self.step_single_gpu(x_gpu, **kw)
        for m in range(x_gpu.shape[0]):
            self.step_single_gpu(x_gpu[m], **kw)
        return self.s_state_120

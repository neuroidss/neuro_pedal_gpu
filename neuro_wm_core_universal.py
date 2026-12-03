#!/usr/bin/env python3
"""
===================================================================================
neuro_wm_core_universal.py — 23,040-D Full-Rank Biological JEPA & Pattern WM Core
===================================================================================
- ZERO CPU MATH, ZERO FFT, ZERO COMPLEX, ZERO ATAN2: pure real MAC + rsqrt on GPU.
- ALL 6 BANDS x 120 DIPOLES = 720 LIVE COHERENCES PER SAMPLE:
  0: Delta (1.1-3.4 Hz)  | 1: Theta (3.8-8.4 Hz)  | 2: Beta (14-29 Hz)
  3: SlowG (31-55 Hz)    | 4: FastG (58-94 Hz)    | 5: Ripples (76-99 Hz)
- 23,040-D BAR PATTERN TENSOR M_bar[6 bands x G=4 beats x L=8 substeps x 120 dipoles]:
  Stores the brain's complete 32-step x 120-dipole x 6-band rhythmic & melodic score
  across the 4-beat Delta bar (Fan 2024; Kornysheva 2019; Ding 2016; Miller 2018),
  plus 120-D Chord (direction), 120-D Sagitta (curvature), and 120-D Temporality.
===================================================================================
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn

NUM_CHANNELS = 16
NUM_PAIRS = (NUM_CHANNELS * (NUM_CHANNELS - 1)) // 2  # 120 unique bipolar dipoles

HETERARCHY_LEVEL = {
    "OZ": 0, "PZ": 1, "CZ": 2, "FCZ": 2, "F3": 3, "F4": 3, "AFZ": 4, "FPZ": 5,
}

NUM_BANDS = 6           # 0:Delta, 1:Theta, 2:Beta, 3:SlowG, 4:FastG, 5:Ripples
BINS_PER_GROUP = 8
NUM_CONTENT_FREQS = NUM_BANDS * BINS_PER_GROUP  # 48 resonators x 16 channels
G_DELTA_SLOTS = 4       # 4 beats per Delta bar/word
L_THETA_SLOTS = 8       # 8 subdivisions per beat (32 steps per bar)


def quantize_q15(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(x * 32768.0), -32768.0, 32767.0) * (1.0 / 32768.0)


def _build_resonator_coeffs(freqs: torch.Tensor, bws: torch.Tensor, fs: float, q15: bool):
    omega = 2.0 * math.pi * freqs / fs
    r_pole = torch.exp(-math.pi * bws / fs).clamp(0.50, 0.9993)
    c_rot = (r_pole * torch.cos(omega)).unsqueeze(-1)
    s_rot = (r_pole * torch.sin(omega)).unsqueeze(-1)
    g_in = (1.0 - r_pole).unsqueeze(-1)
    if q15:
        c_rot, s_rot, g_in = quantize_q15(c_rot), quantize_q15(s_rot), quantize_q15(g_in)
    return c_rot, s_rot, g_in


class CanonicalJEPAWMCore(nn.Module):
    """Full-rank 23,040-D Working Memory & Pattern Core (~45 KB in Q1.15 BSRAM)."""

    def __init__(
        self,
        eeg_fs: float = 250.0,
        gain_pga: float = 32.0,
        region: str = "FCz",
        fpga_sim_q15: bool = False,
        alpha_vel: float = 0.22,
        alpha_pred: float = 0.08,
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
        self.uv_scale = float((1.2 / float(gain_pga) / 8388607.0) * 1e6)
        self.alpha_vel = float(alpha_vel)
        self.alpha_pred = float(alpha_pred)

        # 1. Global Kuramoto phase carriers for Delta (2.1 Hz) & Theta (5.2 Hz)
        dl_c, dl_s, dl_g = _build_resonator_coeffs(torch.tensor([2.1]), torch.tensor([1.8]), self.eeg_fs, self.fpga_sim_q15)
        th_c, th_s, th_g = _build_resonator_coeffs(torch.tensor([5.2]), torch.tensor([3.0]), self.eeg_fs, self.fpga_sim_q15)
        self.register_buffer("dl_c", dl_c.view(1, 1))
        self.register_buffer("dl_s", dl_s.view(1, 1))
        self.register_buffer("dl_g", dl_g.view(1, 1))
        self.register_buffer("th_c", th_c.view(1, 1))
        self.register_buffer("th_s", th_s.view(1, 1))
        self.register_buffer("th_g", th_g.view(1, 1))

        mu_g = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / G_DELTA_SLOTS), G_DELTA_SLOTS)
        nu_l = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / L_THETA_SLOTS), L_THETA_SLOTS)
        self.register_buffer("cos_mu_G", torch.cos(mu_g))
        self.register_buffer("sin_mu_G", torch.sin(mu_g))
        self.register_buffer("cos_nu_L", torch.cos(nu_l))
        self.register_buffer("sin_nu_L", torch.sin(nu_l))
        self.register_buffer("theta_prosp_mask_Lx1", torch.linspace(0.0, 1.0, L_THETA_SLOTS).view(L_THETA_SLOTS, 1))

        # 2. All 6 Bands x 8 bins = 48 dipole resonators (Delta, Theta, Beta, SlowG, FastG, Ripples)
        f_delta = torch.linspace(1.1, 3.4, BINS_PER_GROUP)
        f_theta = torch.linspace(3.8, 8.4, BINS_PER_GROUP)
        f_beta  = torch.linspace(14.0, 29.0, BINS_PER_GROUP)
        f_slowg = torch.tensor([31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 53.0, 55.0])
        f_fastg = torch.linspace(58.0, 94.0, BINS_PER_GROUP)
        f_rip   = torch.linspace(76.0, 99.0, BINS_PER_GROUP)
        freqs_48 = torch.cat([f_delta, f_theta, f_beta, f_slowg, f_fastg, f_rip], dim=0)
        bws_48 = torch.cat([
            torch.full((BINS_PER_GROUP,), 0.8),
            torch.full((BINS_PER_GROUP,), 1.5),
            torch.full((BINS_PER_GROUP,), 3.0),
            torch.full((BINS_PER_GROUP,), 4.5),
            torch.full((BINS_PER_GROUP,), 6.0),
            torch.full((BINS_PER_GROUP,), 4.5),
        ], dim=0)

        c_rot, s_rot, g_in = _build_resonator_coeffs(freqs_48, bws_48, self.eeg_fs, self.fpga_sim_q15)
        self.register_buffer("c_rot", c_rot)
        self.register_buffer("s_rot", s_rot)
        self.register_buffer("g_in", g_in)

        tau_groups = torch.tensor([0.110, 0.060, 0.040, 0.025, 0.020, 0.018], dtype=torch.float32)
        tau_48 = tau_groups.repeat_interleave(BINS_PER_GROUP)
        alpha_48 = (1.0 - torch.exp(-1.0 / (self.eeg_fs * tau_48).clamp(min=1.0))).clamp(0.015, 0.65).view(NUM_CONTENT_FREQS, 1)
        self.register_buffer("alpha_psi_48", alpha_48)

        self.alpha_dc = float(1.0 - math.exp(-2.0 * math.pi * 0.5 / self.eeg_fs))
        self.eta_write = float(min(0.45, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.025))))
        self.alpha_vel_base = float(min(0.03, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 2.0))))
        self.alpha_burst = float(min(0.06, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.80))))

        i_idx, j_idx = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1)
        self.register_buffer("flat_triu_120", (i_idx * NUM_CHANNELS + j_idx).to(torch.long))

        # 3. Accelerator-resident state buffers
        self.register_buffer("dc_state", torch.zeros(NUM_CHANNELS))
        self.register_buffer("rms_uv", torch.tensor(0.0))

        self.register_buffer("z_dl_re", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("z_dl_im", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("z_th_re", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("z_th_im", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("prev_p_dl_re", torch.tensor(1.0))
        self.register_buffer("prev_p_dl_im", torch.tensor(0.0))
        self.register_buffer("prev_p_th_re", torch.tensor(1.0))
        self.register_buffer("prev_p_th_im", torch.tensor(0.0))

        self.register_buffer("R_delta", torch.tensor(0.0))
        self.register_buffer("R_theta", torch.tensor(0.0))
        self.register_buffer("coherence_gate", torch.tensor(0.0))
        self.register_buffer("dl_freq_hz", torch.tensor(2.2))
        self.register_buffer("th_freq_hz", torch.tensor(4.5))
        self.register_buffer("dl_phase_01", torch.tensor(0.0))
        self.register_buffer("th_phase_01", torch.tensor(0.0))

        self.register_buffer("z_re", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("z_im", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("psi_re", torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS))
        self.register_buffer("psi_im", torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS))

        # Live 6-Band x 120-Dipole matrix C_6x120 and full 23,040-D Bar Pattern Tensor M_bar[6, 4, 8, 120]!
        self.register_buffer("C_bands_6x120", torch.zeros(NUM_BANDS, NUM_PAIRS))
        self.register_buffer("M_bar_6xGxLx120", torch.zeros(NUM_BANDS, G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS))
        self.register_buffer("M_word_GxLx120", torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS))
        self.register_buffer("w_delta_G", torch.full((G_DELTA_SLOTS,), 1.0 / G_DELTA_SLOTS))
        self.register_buffer("w_theta_L", torch.full((L_THETA_SLOTS,), 1.0 / L_THETA_SLOTS))

        init_s = torch.ones(NUM_PAIRS) / math.sqrt(float(NUM_PAIRS))
        self.register_buffer("s_state_120", init_s.clone())
        self.register_buffer("v_chord_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("v_chord_base", torch.zeros(NUM_PAIRS))
        self.register_buffer("v_sagitta_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("v_temp_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("p_beta_120", init_s.clone())
        self.register_buffer("e_gamma_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("c_rip_120", torch.zeros(NUM_PAIRS))

        self.register_buffer("S_cur_Lx120", torch.zeros(L_THETA_SLOTS, NUM_PAIRS))
        self.register_buffer("K_word_GxG", torch.eye(G_DELTA_SLOTS))
        self.register_buffer("word_coherence", torch.tensor(0.0))
        self.register_buffer("beta_alignment", torch.tensor(0.0))
        self.register_buffer("burst_ema_mean", torch.full((NUM_PAIRS,), 0.12))
        self.register_buffer("burst_ema_var", torch.full((NUM_PAIRS,), 0.02))
        self.register_buffer("burst_z_120", torch.zeros(NUM_PAIRS))

        self.register_buffer("_sim_step", torch.zeros(1))
        self.register_buffer("_sim_ch", torch.arange(NUM_CHANNELS, dtype=torch.float32))
        self.register_buffer("_sim_idx_8", torch.arange(8, dtype=torch.float32))

        self.to(self.device)

    @torch.no_grad()
    def unpack_freeeeg16_payload_gpu(self, payload_Mx48_uint8: torch.Tensor) -> torch.Tensor:
        b = payload_Mx48_uint8.to(device=self.device, dtype=torch.int32).view(-1, NUM_CHANNELS, 3)
        val = (b[:, :, 0] << 16) | (b[:, :, 1] << 8) | b[:, :, 2]
        val = torch.where(val >= 0x800000, val - 0x1000000, val)
        return val.to(torch.float32) * self.uv_scale

    @torch.no_grad()
    def synthesize_eeg_sample_gpu(self, n_samples: int = 1) -> torch.Tensor:
        t = (self._sim_step + self._sim_idx_8[:n_samples]) / self.eeg_fs
        self._sim_step.add_(float(n_samples))
        tc = t.unsqueeze(1)
        ch = self._sim_ch.unsqueeze(0)

        tempo_drift = 0.08 * torch.sin(2.0 * math.pi * 0.05 * tc)
        phi_dl = 2.0 * math.pi * (2.28 * tc + tempo_drift)
        phi_th = 2.0 * phi_dl

        fast_g_env = torch.relu(torch.cos(phi_th))
        slow_g_env = torch.relu(torch.sin(phi_th))
        mid_g_env  = torch.relu(torch.cos(phi_th - 0.785))

        # Evolving spatial patterns in Delta, Theta, and Beta so rhythmic patterns morph organically!
        pat_rot = torch.sin(2.0 * math.pi * 0.11 * tc)
        ripple_burst = torch.pow(torch.relu(torch.sin(2.0 * math.pi * 1.15 * tc)), 14.0)
        ripple_spot = torch.exp(-0.5 * ((ch - (7.5 + 5.5 * pat_rot)) / 2.6) ** 2)

        return (
            26.0 * torch.sin(phi_dl + ch * 0.14 * pat_rot)
            + 26.0 * torch.sin(phi_th + ch * 0.22 * torch.cos(2.0 * math.pi * 0.07 * tc))
            + 20.0 * torch.cos(2.0 * math.pi * 20.0 * tc + ch * 0.35 * pat_rot)
            + 22.0 * fast_g_env * torch.sin(2.0 * math.pi * 74.0 * tc - ch * 0.40)
            + 18.0 * mid_g_env  * torch.cos(2.0 * math.pi * 62.0 * tc + ch * 0.25)
            + 22.0 * slow_g_env * torch.sin(2.0 * math.pi * 40.0 * tc + ch * 0.45 * pat_rot)
            + 28.0 * ripple_burst * ripple_spot * torch.sin(2.0 * math.pi * 89.5 * tc + ch * 0.70)
        )

    @staticmethod
    def _ciplv_real(psi_re: torch.Tensor, psi_im: torch.Tensor, eps_reg: float = 0.04) -> torch.Tensor:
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
    ) -> torch.Tensor:
        # 1. Causal DC blocker + signal RMS diagnostics
        self.dc_state.add_(x_t - self.dc_state, alpha=self.alpha_dc)
        x_ac = x_t - self.dc_state
        self.rms_uv.lerp_(torch.sqrt((x_ac * x_ac).mean() + 1e-6), 0.02)

        x_glob = torch.tanh(x_ac * 0.015).unsqueeze(0)
        x_car = x_ac - x_ac.mean()
        x_in = torch.tanh(x_car * 0.015).unsqueeze(0)
        if self.fpga_sim_q15:
            x_glob, x_in = quantize_q15(x_glob), quantize_q15(x_in)

        # 2. Kuramoto Delta & Theta Carriers (amplitude-invariant across 16 channels)
        ndl_re = self.dl_c * self.z_dl_re - self.dl_s * self.z_dl_im + self.dl_g * x_glob
        ndl_im = self.dl_s * self.z_dl_re + self.dl_c * self.z_dl_im
        nth_re = self.th_c * self.z_th_re - self.th_s * self.z_th_im + self.th_g * x_glob
        nth_im = self.th_s * self.z_th_re + self.th_c * self.z_th_im
        self.z_dl_re.copy_(ndl_re)
        self.z_dl_im.copy_(ndl_im)
        self.z_th_re.copy_(nth_re)
        self.z_th_im.copy_(nth_im)

        u_dl_inv = torch.rsqrt(self.z_dl_re * self.z_dl_re + self.z_dl_im * self.z_dl_im + 1e-8)
        z_dl_k_re, z_dl_k_im = (self.z_dl_re * u_dl_inv).mean(), (self.z_dl_im * u_dl_inv).mean()
        r_dl_now = torch.sqrt(z_dl_k_re * z_dl_k_re + z_dl_k_im * z_dl_k_im + 1e-8).clamp(0.0, 1.0)
        p_dl_re, p_dl_im = z_dl_k_re / (r_dl_now + 1e-6), z_dl_k_im / (r_dl_now + 1e-6)

        u_th_inv = torch.rsqrt(self.z_th_re * self.z_th_re + self.z_th_im * self.z_th_im + 1e-8)
        z_th_k_re, z_th_k_im = (self.z_th_re * u_th_inv).mean(), (self.z_th_im * u_th_inv).mean()
        r_th_now = torch.sqrt(z_th_k_re * z_th_k_re + z_th_k_im * z_th_k_im + 1e-8).clamp(0.0, 1.0)
        p_th_re, p_th_im = z_th_k_re / (r_th_now + 1e-6), z_th_k_im / (r_th_now + 1e-6)

        self.R_delta.lerp_(r_dl_now, 0.05)
        self.R_theta.lerp_(r_th_now, 0.05)
        sig_present = torch.tanh(self.rms_uv * 0.15)
        raw_gate = (torch.sqrt(self.R_delta * self.R_theta + 1e-6) * 1.45 - 0.18).clamp(0.0, 1.0) * sig_present
        self.coherence_gate.lerp_(raw_gate, 0.08)

        sin_d_dl = (p_dl_im * self.prev_p_dl_re - p_dl_re * self.prev_p_dl_im).clamp(-0.5, 0.5)
        sin_d_th = (p_th_im * self.prev_p_th_re - p_th_re * self.prev_p_th_im).clamp(-0.5, 0.5)
        self.prev_p_dl_re.copy_(p_dl_re)
        self.prev_p_dl_im.copy_(p_dl_im)
        self.prev_p_th_re.copy_(p_th_re)
        self.prev_p_th_im.copy_(p_th_im)

        inst_f_dl = (sin_d_dl * (self.eeg_fs / (2.0 * math.pi))).clamp(1.1, 3.2)
        inst_f_th = (sin_d_th * (self.eeg_fs / (2.0 * math.pi))).clamp(3.5, 8.8)
        self.dl_freq_hz.lerp_(inst_f_dl, 0.015 * self.R_delta)
        self.th_freq_hz.lerp_(inst_f_th, 0.020 * self.R_theta)

        dl_ang = self.dl_phase_01 * (2.0 * math.pi)
        dl_pll_err = p_dl_im * torch.cos(dl_ang) - p_dl_re * torch.sin(dl_ang)
        self.dl_phase_01.add_((self.dl_freq_hz / self.eeg_fs) + (0.045 * self.R_delta) * dl_pll_err).remainder_(1.0)

        th_ang = self.th_phase_01 * (2.0 * math.pi)
        th_pll_err = p_th_im * torch.cos(th_ang) - p_th_re * torch.sin(th_ang)
        self.th_phase_01.add_((self.th_freq_hz / self.eeg_fs) + (0.060 * self.R_theta) * th_pll_err).remainder_(1.0)

        dl_c_pll, dl_s_pll = torch.cos(self.dl_phase_01 * (2.0 * math.pi)), torch.sin(self.dl_phase_01 * (2.0 * math.pi))
        th_c_pll, th_s_pll = torch.cos(self.th_phase_01 * (2.0 * math.pi)), torch.sin(self.th_phase_01 * (2.0 * math.pi))
        w_dl = torch.softmax(3.5 * (dl_c_pll * self.cos_mu_G + dl_s_pll * self.sin_mu_G), dim=0)
        w_th = torch.softmax(4.0 * (th_c_pll * self.cos_nu_L + th_s_pll * self.sin_nu_L), dim=0)
        self.w_delta_G.copy_(w_dl)
        self.w_theta_L.copy_(w_th)

        # 3. 48 content resonators x 16 channels (ALL 6 bands: Delta, Theta, Beta, SlowG, FastG, Ripples!)
        n_re = self.c_rot * self.z_re - self.s_rot * self.z_im + self.g_in * x_in
        n_im = self.s_rot * self.z_re + self.c_rot * self.z_im
        if self.fpga_sim_q15:
            n_re, n_im = quantize_q15(n_re), quantize_q15(n_im)
        self.z_re.copy_(n_re)
        self.z_im.copy_(n_im)

        inv_m = torch.rsqrt(self.z_re * self.z_re + self.z_im * self.z_im + 1e-8)
        p_re, p_im = self.z_re * inv_m, self.z_im * inv_m

        # 4. Real batched matrix multiplication ciPLV across all 48 frequencies x 120 dipoles
        c_re = torch.bmm(p_re.unsqueeze(2), p_re.unsqueeze(1)) + torch.bmm(p_im.unsqueeze(2), p_im.unsqueeze(1))
        c_im = torch.bmm(p_im.unsqueeze(2), p_re.unsqueeze(1)) - torch.bmm(p_re.unsqueeze(2), p_im.unsqueeze(1))
        inst_re = c_re.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120)
        inst_im = c_im.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120)

        self.psi_re.add_((inst_re - self.psi_re) * self.alpha_psi_48)
        self.psi_im.add_((inst_im - self.psi_im) * self.alpha_psi_48)
        if self.fpga_sim_q15:
            self.psi_re.copy_(quantize_q15(self.psi_re))
            self.psi_im.copy_(quantize_q15(self.psi_im))

        ciplv_6x8x120 = self._ciplv_real(self.psi_re, self.psi_im, eps_reg=0.04).view(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS)

        # Signed-peak across the 8 sub-bins of each of the 6 bands -> C_bands_6x120 [6, 120]
        idx_max = torch.argmax(ciplv_6x8x120.abs(), dim=1, keepdim=True)  # [6, 1, 120]
        C_6x120 = torch.gather(ciplv_6x8x120, 1, idx_max).squeeze(1)     # [6, 120]
        self.C_bands_6x120.copy_(C_6x120)

        v_beta  = C_6x120[2]  # Beta [120]
        v_slowg = C_6x120[3]  # Slow Gamma [120]
        v_fastg = C_6x120[4]  # Fast Gamma [120]
        v_rip   = C_6x120[5]  # Ripples [120]

        if bottomup_error_120 is not None:
            v_fastg = v_fastg + bottomup_error_120 * 0.45

        # 5. Update 23,040-D Bar Pattern Tensor M_bar[6, G=4, L=8, 120] and M_word[G=4, L=8, 120]!
        p_beta_unit = self._unit_vec(v_beta if topdown_beta_120 is None else (v_beta * 0.55 + topdown_beta_120 * 0.45))
        fastg_unit = self._unit_vec(v_fastg)
        pred_err_120 = fastg_unit - p_beta_unit
        err_mag = torch.sqrt((pred_err_120 * pred_err_120).mean() + 1e-6).clamp(0.15, 1.5)

        write_2d = (w_dl[:, None] * w_th[None, :]).unsqueeze(-1) * (self.eta_write * err_mag)  # [G, L, 1]
        # Write ALL 6 bands x 120 dipoles into the current (Beat g, Substep l) cell of M_bar!
        self.M_bar_6xGxLx120.add_(write_2d.unsqueeze(0) * (C_6x120[:, None, None, :] - self.M_bar_6xGxLx120))

        c_slot_Lx120 = (1.0 - self.theta_prosp_mask_Lx1) * v_fastg.unsqueeze(0) + self.theta_prosp_mask_Lx1 * v_slowg.unsqueeze(0)
        self.M_word_GxLx120.add_(write_2d * (c_slot_Lx120.unsqueeze(0) - self.M_word_GxLx120))
        if self.fpga_sim_q15:
            self.M_word_GxLx120.copy_(quantize_q15(self.M_word_GxLx120))
            self.M_bar_6xGxLx120.copy_(quantize_q15(self.M_bar_6xGxLx120))

        # 6. Full 120-D Geometric Decomposition (Chord, Sagitta, Temporality)
        S_cur = torch.einsum("g,gld->ld", w_dl, self.M_word_GxLx120)  # [8, 120]
        z_past = S_cur[0:2].mean(dim=0)
        z_now  = S_cur[3:5].mean(dim=0)
        z_fut  = S_cur[6:8].mean(dim=0)

        raw_chord = z_fut - z_past
        self.v_chord_base.lerp_(raw_chord, self.alpha_vel_base)
        v_chord = raw_chord - self.v_chord_base

        rel_mid = z_now - z_past
        proj_c = (rel_mid * raw_chord).sum() / ((raw_chord * raw_chord).sum() + 1e-5)
        v_sagitta = rel_mid - proj_c * raw_chord

        step_past = (z_now - z_past).abs()
        step_fut  = (z_fut - z_now).abs()
        v_temp = (step_fut - step_past) / (step_fut + step_past + 1e-4)

        s_next = self.s_state_120 + self.alpha_vel * v_chord + self.alpha_pred * (p_beta_unit - self.s_state_120)
        if lateral_state_120 is not None:
            s_next = s_next + 0.12 * (lateral_state_120 - self.s_state_120)
        self.s_state_120.copy_(self._unit_vec(s_next))

        self.S_cur_Lx120.copy_(S_cur)
        self.v_chord_120.copy_(v_chord)
        self.v_sagitta_120.copy_(v_sagitta)
        self.v_temp_120.copy_(v_temp)
        self.p_beta_120.copy_(p_beta_unit)
        self.e_gamma_120.copy_(pred_err_120)
        self.c_rip_120.copy_(v_rip)

        # 7. Word Gram matrix K[G x G]
        M_flat = self.M_word_GxLx120.reshape(G_DELTA_SLOTS, L_THETA_SLOTS * NUM_PAIRS)
        M_norm = M_flat * torch.rsqrt((M_flat * M_flat).sum(dim=1, keepdim=True) + 1e-6)
        K_mat = torch.mm(M_norm, M_norm.T)
        self.K_word_GxG.copy_(K_mat)
        off_sum = K_mat.sum() - torch.trace(K_mat)
        self.word_coherence.copy_(off_sum / float(G_DELTA_SLOTS * (G_DELTA_SLOTS - 1)))
        self.beta_alignment.copy_((self.s_state_120 * self.p_beta_120).sum())

        # 8. Sparse ripple burst detector
        r_abs = v_rip.abs()
        diff_b = r_abs - self.burst_ema_mean
        self.burst_ema_mean.add_(diff_b, alpha=self.alpha_burst)
        self.burst_ema_var.lerp_(diff_b * diff_b, self.alpha_burst)
        z_b = diff_b * torch.rsqrt(self.burst_ema_var + 2e-3)
        self.burst_z_120.copy_(torch.relu(z_b - 0.90).clamp(0.0, 3.0))

        return self.s_state_120

    @torch.no_grad()
    def step_samples_gpu(self, x_Mx16: torch.Tensor, **kw) -> torch.Tensor:
        x_gpu = x_Mx16 if x_Mx16.device == self.device else x_Mx16.to(self.device, dtype=torch.float32)
        if x_gpu.ndim == 1:
            return self.step_single_gpu(x_gpu, **kw)
        for m in range(x_gpu.shape[0]):
            self.step_single_gpu(x_gpu[m], **kw)
        return self.s_state_120

    def export_npu_step_onnx(self, out_path: str = "wm_jepa_core_npu.onnx"):
        """Export self-contained 6-band single-sample JEPA WM step to static ONNX."""
        class _StaticJEPAONNX(nn.Module):
            def __init__(self, core: CanonicalJEPAWMCore):
                super().__init__()
                for name in (
                    "dl_c", "dl_s", "dl_g", "th_c", "th_s", "th_g",
                    "cos_mu_G", "sin_mu_G", "cos_nu_L", "sin_nu_L", "theta_prosp_mask_Lx1",
                    "c_rot", "s_rot", "g_in", "alpha_psi_48", "flat_triu_120",
                ):
                    self.register_buffer(name, getattr(core, name).cpu())
                self.alpha_dc = float(core.alpha_dc)
                self.eta_write = float(core.eta_write)
                self.alpha_vel = float(core.alpha_vel)
                self.alpha_pred = float(core.alpha_pred)

            def forward(self, x_1x16, dc, z_dl_re, z_dl_im, z_th_re, z_th_im, z_re, z_im, psi_re, psi_im, M_word, s_state):
                new_dc = dc + (x_1x16 - dc) * self.alpha_dc
                x_ac = x_1x16 - new_dc
                x_glob = torch.tanh(x_ac * 0.015)
                x_in = torch.tanh((x_ac - x_ac.mean(dim=1, keepdim=True)) * 0.015)

                ndl_re = self.dl_c * z_dl_re - self.dl_s * z_dl_im + self.dl_g * x_glob
                ndl_im = self.dl_s * z_dl_re + self.dl_c * z_dl_im
                nth_re = self.th_c * z_th_re - self.th_s * z_th_im + self.th_g * x_glob
                nth_im = self.th_s * z_th_re + self.th_c * z_th_im

                u_dl = torch.sqrt(ndl_re * ndl_re + ndl_im * ndl_im + 1e-8)
                dl_r, dl_i = (ndl_re / u_dl).mean(), (ndl_im / u_dl).mean()
                r_dl = torch.sqrt(dl_r * dl_r + dl_i * dl_i + 1e-8)

                u_th = torch.sqrt(nth_re * nth_re + nth_im * nth_im + 1e-8)
                th_r, th_i = (nth_re / u_th).mean(), (nth_im / u_th).mean()
                r_th = torch.sqrt(th_r * th_r + th_i * th_i + 1e-8)

                w_dl = torch.softmax(3.5 * ((dl_r / r_dl) * self.cos_mu_G + (dl_i / r_dl) * self.sin_mu_G), dim=0)
                w_th = torch.softmax(4.0 * ((th_r / r_th) * self.cos_nu_L + (th_i / r_th) * self.sin_nu_L), dim=0)

                n_re = self.c_rot * z_re - self.s_rot * z_im + self.g_in * x_in
                n_im = self.s_rot * z_re + self.c_rot * z_im
                mag = torch.sqrt(n_re * n_re + n_im * n_im + 1e-8)
                p_re, p_im = n_re / mag, n_im / mag

                c_re = torch.bmm(p_re.unsqueeze(2), p_re.unsqueeze(1)) + torch.bmm(p_im.unsqueeze(2), p_im.unsqueeze(1))
                c_im = torch.bmm(p_im.unsqueeze(2), p_re.unsqueeze(1)) - torch.bmm(p_re.unsqueeze(2), p_im.unsqueeze(1))
                inst_re = torch.index_select(c_re.reshape(NUM_CONTENT_FREQS, 256), 1, self.flat_triu_120)
                inst_im = torch.index_select(c_im.reshape(NUM_CONTENT_FREQS, 256), 1, self.flat_triu_120)

                n_psi_re = psi_re + (inst_re - psi_re) * self.alpha_psi_48
                n_psi_im = psi_im + (inst_im - psi_im) * self.alpha_psi_48
                re_c = torch.clamp(n_psi_re, -0.995, 0.995)
                ciplv = torch.clamp(n_psi_im / torch.sqrt(1.0 - re_c * re_c + 0.04), -1.0, 1.0).reshape(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS)

                v_beta, v_slowg, v_fastg = ciplv[2].mean(dim=0), ciplv[3].mean(dim=0), ciplv[4].mean(dim=0)
                p_beta_u = v_beta / torch.sqrt((v_beta * v_beta).sum() + 1e-6)
                c_slot = (1.0 - self.theta_prosp_mask_Lx1) * v_fastg.unsqueeze(0) + self.theta_prosp_mask_Lx1 * v_slowg.unsqueeze(0)
                w2d = (w_dl.unsqueeze(1) * w_th.unsqueeze(0)).unsqueeze(2) * self.eta_write
                new_M = M_word + w2d * (c_slot.unsqueeze(0) - M_word)

                S_cur = torch.matmul(w_dl.unsqueeze(0), new_M.reshape(G_DELTA_SLOTS, L_THETA_SLOTS * NUM_PAIRS)).reshape(L_THETA_SLOTS, NUM_PAIRS)
                z_past, z_now, z_fut = S_cur[0:2].mean(dim=0), S_cur[3:5].mean(dim=0), S_cur[6:8].mean(dim=0)
                v_chord = z_fut - z_past
                rel_mid = z_now - z_past
                v_sag = rel_mid - ((rel_mid * v_chord).sum() / ((v_chord * v_chord).sum() + 1e-5)) * v_chord
                s_raw = s_state + self.alpha_vel * v_chord + self.alpha_pred * (p_beta_u - s_state)
                new_s = s_raw / torch.sqrt((s_raw * s_raw).sum() + 1e-6)
                return new_s, v_chord, v_sag, p_beta_u, r_dl, r_th, new_M, new_dc, ndl_re, ndl_im, nth_re, nth_im, n_re, n_im, n_psi_re, n_psi_im

        wrapper = _StaticJEPAONNX(self).eval()
        dummy = (
            torch.zeros(1, NUM_CHANNELS), torch.zeros(1, NUM_CHANNELS),
            torch.zeros(1, NUM_CHANNELS), torch.zeros(1, NUM_CHANNELS),
            torch.zeros(1, NUM_CHANNELS), torch.zeros(1, NUM_CHANNELS),
            torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS), torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS),
            torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS), torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS),
            torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS),
            torch.ones(NUM_PAIRS) / math.sqrt(float(NUM_PAIRS)),
        )
        torch.onnx.export(
            wrapper, dummy, out_path, opset_version=14,
            input_names=["x", "dc", "z_dl_re", "z_dl_im", "z_th_re", "z_th_im", "z_re", "z_im", "psi_re", "psi_im", "M_word", "s_state"],
            output_names=["s_next", "v_chord", "v_sag", "p_beta", "R_dl", "R_th", "M_next", "dc_n", "dl_re_n", "dl_im_n", "th_re_n", "th_im_n", "z_re_n", "z_im_n", "psi_re_n", "psi_im_n"],
        )
        print(f"[NPU ONNX] Exported 6-band Kuramoto+JEPA WM graph: {out_path}", flush=True)


class HeterarchyStitcher(nn.Module):
    def __init__(self, modules: list[CanonicalJEPAWMCore]):
        super().__init__()
        self.mods = nn.ModuleList(modules)

    @torch.no_grad()
    def step_heterarchy_gpu(self, samples_by_mod: list[torch.Tensor]) -> torch.Tensor:
        if len(self.mods) == 1:
            return self.mods[0].step_samples_gpu(samples_by_mod[0])
        prev_beta = [m.p_beta_120.clone() for m in self.mods]
        prev_err  = [m.e_gamma_120.clone() for m in self.mods]
        prev_s    = [m.s_state_120.clone() for m in self.mods]
        prev_rip  = [m.burst_z_120.mean() for m in self.mods]
        out_states = []
        for i, m in enumerate(self.mods):
            td_l, bu_l, lat_l = [], [], []
            for j, other in enumerate(self.mods):
                if i == j:
                    continue
                if other.level > m.level:
                    td_l.append(prev_beta[j])
                elif other.level < m.level:
                    bu_l.append(prev_err[j])
                else:
                    lat_l.append(prev_s[j] * (0.5 + 0.5 * prev_rip[j]))
            td = torch.stack(td_l, dim=0).mean(dim=0) if td_l else None
            bu = torch.stack(bu_l, dim=0).mean(dim=0) if bu_l else None
            lat = torch.stack(lat_l, dim=0).mean(dim=0) if lat_l else None
            out_states.append(m.step_samples_gpu(samples_by_mod[i], topdown_beta_120=td, bottomup_error_120=bu, lateral_state_120=lat))
        consensus = torch.stack(out_states, dim=0).mean(dim=0)
        return consensus * torch.rsqrt((consensus * consensus).sum() + 1e-6)

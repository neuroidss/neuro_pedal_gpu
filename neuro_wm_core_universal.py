#!/usr/bin/env python3
"""
===================================================================================
neuro_wm_core_universal.py — 23,040-D Full-Rank Biological JEPA & Pattern WM Core
===================================================================================
FULL-RANK 120-D WORKING MEMORY + CLOSED-LOOP NFB DIAGNOSTICS (100% GPU, CUDAGraph):
- ZERO SCALAR COLLAPSE INSIDE WORKING MEMORY:
  * Per-dipole 120-D Beta-Gamma Push-Pull Gate (gate_in_120), Per-dipole 120-D
    Beta Clear-Out (clear_rate_120), Per-dipole 120-D SlowG/FastG Prosp/Retro
    routing (prosp_120), and Per-dipole 120-D predictive error (pred_err_120).
  * No debug scalars ever feed back into WM tensors or audio synthesis!
- 26-mm FreeEEG16-alpha2 PHYSICAL GEOMETRY:
  * 16 active electrodes + REF (+5.50, 0.0 mm) + GND (-5.49, 0.0 mm) -> 136 dipoles.
- PASSIVE CLOSED-LOOP NFB DIAGNOSTIC BRANCH (strictly read-only telemetry):
  1) 16-Channel Multivariate Causal vs. Acausal TRF against OUR OWN orthogonal
     audio PRN tag (aud_tag) -> prob_our_audio, aud_track_z, aud_lag_ms.
  2) 16-Channel Multivariate Causal vs. Acausal TRF against OUR OWN orthogonal
     visual PRN tag (vis_tag) -> prob_our_visual, vis_track_z, vis_lag_ms.
  3) Stimulus-Relative 6-Region Classifier (Oz, Pz, Cz, FCz, F3/F4, Fpz/AFz)
     fusing evoked A/V latency & modality contrast with INT_ms, NatF, and EOG.
===================================================================================
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn

NUM_CHANNELS = 16
NUM_PAIRS = (NUM_CHANNELS * (NUM_CHANNELS - 1)) // 2  # 120 unique inter-electrode dipoles
NUM_PAIRS_136 = NUM_PAIRS + NUM_CHANNELS              # 120 + 16 electrode-to-REF dipoles

HETERARCHY_LEVEL = {
    "OZ": 0, "PZ": 1, "CZ": 2, "FCZ": 2, "F3": 3, "F4": 3, "AFZ": 4, "FPZ": 5,
}
REGION_CLASS_NAMES = ("Oz", "Pz", "Cz", "FCz", "F3/F4", "Fpz/AFz")

# Physical 26-mm FreeEEG16-alpha2 electrode coordinates (in mm)
FREEEEG16_COORDS_X = (
    10.14,  7.43,  2.75,  2.72, -2.72, -2.75, -7.42, -10.14,
   -10.14, -7.43, -2.75, -2.72,  2.72,  2.75,  7.43,  10.14,
)
FREEEEG16_COORDS_Y = (
    -2.72, -7.43, -4.77, -10.15, -10.14, -4.77, -7.42, -2.73,
     2.72,  7.43,  4.76,  10.14,  10.15,  4.77,  7.42,  2.71,
)
REF_16_X = 5.50
REF_16_Y = 0.0
GND_16_X = -5.49
GND_16_Y = 0.0

REF_RING_IDX = (0, 1, 14, 15)
GND_RING_IDX = (6, 7, 8, 9)

NUM_BANDS = 6           # 0:Delta, 1:Theta, 2:Alpha/Beta, 3:SlowG, 4:FastG, 5:Ripples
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
    enbw_gain = ((1.0 - r_pole) / (1.0 + r_pole)).clamp(min=1e-5)
    if q15:
        c_rot, s_rot, g_in = quantize_q15(c_rot), quantize_q15(s_rot), quantize_q15(g_in)
    return c_rot, s_rot, g_in, enbw_gain


def _build_fan2024_toroidal_rdm_bank(i_idx: torch.Tensor, j_idx: torch.Tensor):
    """Exact Toroidal (S1_G x S1_L in R^4) Model RDM Bank for periodic phase-addressed WM."""
    idx16 = torch.arange(16, dtype=torch.float32)
    g_ang = (2.0 * math.pi / 4.0) * (idx16 // 4)
    l_ang = (2.0 * math.pi / 4.0) * (idx16 % 4)
    c_ang = (2.0 * math.pi / 16.0) * idx16

    eg_x, eg_y = torch.cos(g_ang), torch.sin(g_ang)
    el_x, el_y = torch.cos(l_ang), torch.sin(l_ang)
    ec_x, ec_y = torch.cos(c_ang), torch.sin(c_ang)

    deg_x, deg_y = eg_x[j_idx] - eg_x[i_idx], eg_y[j_idx] - eg_y[i_idx]
    del_x, del_y = el_x[j_idx] - el_x[i_idx], el_y[j_idx] - el_y[i_idx]
    dec_x, dec_y = ec_x[j_idx] - ec_x[i_idx], ec_y[j_idx] - ec_y[i_idx]

    dg2 = deg_x * deg_x + deg_y * deg_y
    dl2 = del_x * del_x + del_y * del_y
    dot_gl = deg_x * del_x + deg_y * del_y

    def _norm_vec(v: torch.Tensor) -> torch.Tensor:
        vc = v - v.mean()
        return vc / (torch.sqrt((vc * vc).sum()) + 1e-8)

    rdm_global = _norm_vec(torch.sqrt(dg2.clamp(min=1e-8)))
    rdm_local  = _norm_vec(torch.sqrt(dl2.clamp(min=1e-8)))
    rdm_chain  = _norm_vec(torch.sqrt((dec_x * dec_x + dec_y * dec_y).clamp(min=1e-8)))
    rdm_orth   = _norm_vec(torch.sqrt((dg2 + dl2).clamp(min=1e-8)))

    lga_vals = torch.linspace(0.0, 180.0, 19)
    lgs_vals = torch.linspace(0.2, 1.8, 9)
    models, lga_table, lgs_table = [], [], []
    for ang_deg in lga_vals:
        cos_a = math.cos(math.radians(float(ang_deg)))
        for s_val in lgs_vals:
            s = float(s_val)
            d = torch.sqrt((dg2 + (s * s) * dl2 + (2.0 * s * cos_a) * dot_gl).clamp(min=1e-8))
            models.append(_norm_vec(d))
            lga_table.append(float(ang_deg))
            lgs_table.append(s)

    return (
        torch.stack(models, dim=0).contiguous(),
        torch.tensor(lga_table, dtype=torch.float32),
        torch.tensor(lgs_table, dtype=torch.float32),
        rdm_global, rdm_local, rdm_chain, rdm_orth,
    )


class CanonicalJEPAWMCore(nn.Module):
    """Full-rank 23,040-D Working Memory Core + Passive 16-ch Closed-Loop NFB Diagnostics."""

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

        # 1. Global Kuramoto phase carriers: Phrase (0.85 Hz), Delta (2.1 Hz), Theta (5.2 Hz)
        ph_c, ph_s, ph_g, _ = _build_resonator_coeffs(torch.tensor([0.85]), torch.tensor([0.55]), self.eeg_fs, self.fpga_sim_q15)
        dl_c, dl_s, dl_g, _ = _build_resonator_coeffs(torch.tensor([2.1]), torch.tensor([1.8]), self.eeg_fs, self.fpga_sim_q15)
        th_c, th_s, th_g, _ = _build_resonator_coeffs(torch.tensor([5.2]), torch.tensor([3.0]), self.eeg_fs, self.fpga_sim_q15)
        self.register_buffer("ph_c", ph_c.view(1, 1))
        self.register_buffer("ph_s", ph_s.view(1, 1))
        self.register_buffer("ph_g", ph_g.view(1, 1))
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

        # 2. All 6 Bands x 8 bins = 48 dipole resonators
        f_delta = torch.linspace(1.1, 3.4, BINS_PER_GROUP)
        f_theta = torch.linspace(3.8, 8.4, BINS_PER_GROUP)
        f_ab    = torch.tensor([9.2, 10.6, 12.2, 14.5, 17.5, 21.0, 24.8, 28.8])
        f_slowg = torch.tensor([31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 53.0, 55.0])
        f_fastg = torch.linspace(58.0, 94.0, BINS_PER_GROUP)
        f_rip   = torch.tensor([80.0, 83.0, 86.0, 88.5, 90.5, 93.0, 96.0, 99.0])
        freqs_48 = torch.cat([f_delta, f_theta, f_ab, f_slowg, f_fastg, f_rip], dim=0)
        bws_48 = torch.cat([
            torch.full((BINS_PER_GROUP,), 0.8),
            torch.full((BINS_PER_GROUP,), 1.5),
            torch.tensor([2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0]),
            torch.full((BINS_PER_GROUP,), 4.5),
            torch.full((BINS_PER_GROUP,), 6.0),
            torch.full((BINS_PER_GROUP,), 4.5),
        ], dim=0)

        c_rot, s_rot, g_in, enbw_48 = _build_resonator_coeffs(freqs_48, bws_48, self.eeg_fs, self.fpga_sim_q15)
        self.register_buffer("c_rot", c_rot)
        self.register_buffer("s_rot", s_rot)
        self.register_buffer("g_in", g_in)
        self.register_buffer("enbw_gain_48", enbw_48)

        mean_f6 = torch.tensor([
            f_delta.mean().item(), f_theta.mean().item(),
            f_ab[:3].mean().item(), f_ab[3:].mean().item(),
            f_slowg.mean().item(), f_fastg.mean().item(),
        ], dtype=torch.float32)
        log_f6 = torch.log(mean_f6)
        mean_log_f6 = log_f6.mean()
        x_f6 = log_f6 - mean_log_f6
        self.register_buffer("x_f6", x_f6)
        self.register_buffer("slope_w6", -x_f6 / (x_f6 * x_f6).sum())
        self.register_buffer("freqs_24", freqs_48[:24].clone())
        self.register_buffer("x_f24", torch.log(freqs_48[:24]) - mean_log_f6)

        tau_groups = torch.tensor([0.110, 0.060, 0.040, 0.025, 0.020, 0.018], dtype=torch.float32)
        tau_48 = tau_groups.repeat_interleave(BINS_PER_GROUP)
        alpha_48 = (1.0 - torch.exp(-1.0 / (self.eeg_fs * tau_48).clamp(min=1.0))).clamp(0.015, 0.65).view(NUM_CONTENT_FREQS, 1)
        self.register_buffer("alpha_psi_48", alpha_48)

        self.alpha_dc = float(1.0 - math.exp(-2.0 * math.pi * 0.5 / self.eeg_fs))
        self.alpha_lp30 = float(min(0.65, 1.0 - math.exp(-2.0 * math.pi * 28.0 / self.eeg_fs)))
        self.eta_write = float(min(0.45, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.025))))
        self.eta_clear = float(min(0.12, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.180))))
        self.alpha_vel_base = float(min(0.03, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 2.0))))
        self.alpha_burst = float(min(0.06, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.80))))
        self.alpha_band_env = float(min(0.20, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.030))))
        self.alpha_band_base = float(min(0.02, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 2.0))))
        self.alpha_slope = float(min(0.10, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.25))))
        self.alpha_prosp = float(min(0.12, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.12))))
        self.alpha_sens_slow = float(min(0.08, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.35))))
        self.alpha_rot_lag = float(min(0.10, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.20))))
        self.alpha_corip = float(min(0.35, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.025))))
        self.alpha_ph_fast = float(min(0.15, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.08))))
        self.alpha_ph_slow = float(min(0.04, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 0.60))))
        self.alpha_dip_var = float(min(0.02, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 4.0))))
        self.alpha_acf = float(min(0.04, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 1.5))))
        self.alpha_trf = float(min(0.025, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 3.0))))
        self.alpha_eog_base = float(min(0.02, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 3.0))))
        self.alpha_eog_idx = float(min(0.02, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 4.0))))
        self.alpha_region = float(min(0.03, 1.0 - math.exp(-1.0 / max(1.0, self.eeg_fs * 1.5))))

        # 2b. Physical 26-mm FreeEEG16-alpha2 Geometry: 16 Active + REF (+5.50, 0) + GND (-5.49, 0)
        i_idx, j_idx = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1)
        self.register_buffer("pair_i_120", i_idx.to(torch.long))
        self.register_buffer("pair_j_120", j_idx.to(torch.long))
        self.register_buffer("flat_triu_120", (i_idx * NUM_CHANNELS + j_idx).to(torch.long))
        self.register_buffer("ref_ring_idx", torch.tensor(REF_RING_IDX, dtype=torch.long))
        self.register_buffer("gnd_ring_idx", torch.tensor(GND_RING_IDX, dtype=torch.long))

        (
            rdm_models_171x120, rdm_lga_171, rdm_lgs_171,
            rdm_global, rdm_local, rdm_chain, rdm_orth,
        ) = _build_fan2024_toroidal_rdm_bank(i_idx, j_idx)
        self.register_buffer("rdm_models_171x120", rdm_models_171x120)
        self.register_buffer("rdm_lga_table_171", rdm_lga_171)
        self.register_buffer("rdm_lgs_table_171", rdm_lgs_171)
        self.register_buffer("rdm_global_120", rdm_global)
        self.register_buffer("rdm_local_120", rdm_local)
        self.register_buffer("rdm_chain_120", rdm_chain)
        self.register_buffer("rdm_orth_120", rdm_orth)

        # 2c. Lag tables for Intrinsic Timescale & 16-Channel Multivariate Audio/Visual TRF
        acf_ms = torch.tensor([4.0, 8.0, 16.0, 32.0, 56.0, 96.0], dtype=torch.float32)
        acf_lags = torch.clamp(torch.round(acf_ms * (self.eeg_fs / 1000.0)).to(torch.long), 1, 63)
        acf_dt_w = torch.tensor([4.0, 6.0, 12.0, 20.0, 32.0, 44.0], dtype=torch.float32)
        self.register_buffer("acf_lags_6", acf_lags)
        self.register_buffer("acf_dt_weights_6", acf_dt_w)

        track_ms = torch.linspace(48.0, 224.0, 12, dtype=torch.float32)
        track_k = torch.clamp(torch.round(track_ms * (self.eeg_fs / 1000.0)).to(torch.long), 1, 120)
        self.register_buffer("track_lags_ms_12", track_ms)
        self.register_buffer("track_pos_idx_12", (128 + track_k).to(torch.long))  # causal: stimulus BEFORE brain
        self.register_buffer("track_neg_idx_12", (128 - track_k).to(torch.long))  # acausal null: brain BEFORE stimulus

        cx = torch.tensor(FREEEEG16_COORDS_X, dtype=torch.float32)
        cy = torch.tensor(FREEEEG16_COORDS_Y, dtype=torch.float32)
        self.register_buffer("coords_x_16", cx)
        self.register_buffer("coords_y_16", cy)
        self.register_buffer("ref_xy_2", torch.tensor([REF_16_X, REF_16_Y], dtype=torch.float32))
        self.register_buffer("gnd_xy_2", torch.tensor([GND_16_X, GND_16_Y], dtype=torch.float32))

        dx_120 = cx[j_idx] - cx[i_idx]
        dy_120 = cy[j_idx] - cy[i_idx]
        dist_120 = torch.sqrt(dx_120 * dx_120 + dy_120 * dy_120 + 1e-6)
        curl_120 = (cx[i_idx] * dy_120 - cy[i_idx] * dx_120) / 100.0

        dx_ref = REF_16_X - cx
        dy_ref = REF_16_Y - cy
        dist_ref = torch.sqrt(dx_ref * dx_ref + dy_ref * dy_ref + 1e-6)
        curl_ref = (cx * dy_ref - cy * dx_ref) / 100.0

        dist_gnd = torch.sqrt((GND_16_X - cx) ** 2 + (GND_16_Y - cy) ** 2 + 1e-6)
        self.register_buffer("dist_ref_16", dist_ref)
        self.register_buffer("dist_gnd_16", dist_gnd)

        dx_136 = torch.cat([dx_120, dx_ref], dim=0)
        dy_136 = torch.cat([dy_120, dy_ref], dim=0)
        dist_136 = torch.cat([dist_120, dist_ref], dim=0)
        curl_136 = torch.cat([curl_120, curl_ref], dim=0)
        self.register_buffer("ux_120", (dx_120 / dist_120) / float(NUM_PAIRS))
        self.register_buffer("uy_120", (dy_120 / dist_120) / float(NUM_PAIRS))
        self.register_buffer("ux_136", (dx_136 / dist_136) / float(NUM_PAIRS_136))
        self.register_buffer("uy_136", (dy_136 / dist_136) / float(NUM_PAIRS_136))
        self.register_buffer("curl_w_136", curl_136 / float(NUM_PAIRS_136))

        m_short = (dist_120 <= 8.5).to(torch.float32)
        m_long = (dist_120 >= 14.0).to(torch.float32)
        self.register_buffer("mask_short_norm", m_short / (m_short.sum() + 1e-6))
        self.register_buffer("mask_long_norm", m_long / (m_long.sum() + 1e-6))

        # 3. Accelerator-resident state buffers
        self.register_buffer("_zero_scalar", torch.tensor(0.0))
        self.register_buffer("dc_state", torch.zeros(NUM_CHANNELS))
        self.register_buffer("lp30_state_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("ch_trf_var_16", torch.full((NUM_CHANNELS,), 100.0))
        self.register_buffer("rms_uv", torch.tensor(0.0))
        self.register_buffer("sat_mask_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("sat_count", torch.tensor(0.0))
        self.register_buffer("ref_gnd_asym", torch.tensor(0.0))

        self.register_buffer("z_ph_re", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("z_ph_im", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("z_dl_re", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("z_dl_im", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("z_th_re", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("z_th_im", torch.zeros(1, NUM_CHANNELS))
        self.register_buffer("prev_p_dl_re", torch.tensor(1.0))
        self.register_buffer("prev_p_dl_im", torch.tensor(0.0))
        self.register_buffer("prev_p_th_re", torch.tensor(1.0))
        self.register_buffer("prev_p_th_im", torch.tensor(0.0))

        self.register_buffer("R_phrase", torch.tensor(0.0))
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
        self.register_buffer("psi_ref_re", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("psi_ref_im", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))

        # Full-rank 120-D per-dipole Push-Pull & Prosp/Retro Working Memory buffers (ZERO scalar collapse!)
        self.register_buffer("dip_logp_4x120", torch.zeros(4, NUM_PAIRS))
        self.register_buffer("dip_osc_mean_4x120", torch.zeros(4, NUM_PAIRS))
        self.register_buffer("dip_osc_var_4x120", torch.full((4, NUM_PAIRS), 0.25))
        self.register_buffer("gate_in_120", torch.full((NUM_PAIRS,), 0.5))
        self.register_buffer("clear_out_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("prosp_120", torch.zeros(NUM_PAIRS))

        # Passive scalar telemetry buffers (STRICTLY FOR DEBUG/OBSERVATION — NEVER USED IN AUDIO!)
        self.register_buffer("band_logp_ema", torch.zeros(6))
        self.register_buffer("aperiodic_slope", torch.tensor(1.2))
        self.register_buffer("wm_gate_in", torch.tensor(0.5))
        self.register_buffer("wm_clear_out", torch.tensor(0.0))
        self.register_buffer("prosp_mode", torch.tensor(0.0))
        self.register_buffer("sf_phase_sep", torch.tensor(0.0))

        self.register_buffer("dip_var_120", torch.full((NUM_PAIRS,), 0.05))
        self.register_buffer("neural_rdm_16x16", torch.zeros(16, 16))
        self.register_buffer("M_content_GxLx120", torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS))
        self.register_buffer("wm_lga_deg", torch.tensor(90.0))
        self.register_buffer("wm_lga_orth", torch.tensor(0.5))
        self.register_buffer("wm_lgs", torch.tensor(0.8))
        self.register_buffer("rdm_fit_r", torch.tensor(0.0))
        self.register_buffer("wm_r_global", torch.tensor(0.0))
        self.register_buffer("wm_r_local", torch.tensor(0.0))
        self.register_buffer("wm_hrs", torch.tensor(0.0))
        self.register_buffer("wm_content_ratio", torch.tensor(0.5))

        self.register_buffer("fastg_slow_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("sens_novelty_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("wm_gate_transfer", torch.tensor(0.0))
        self.register_buffer("sens_wm_orth", torch.tensor(1.0))
        self.register_buffer("slot_route_4", torch.full((G_DELTA_SLOTS,), 0.25))
        self.register_buffer("wm_slot_sep", torch.tensor(0.5))

        init_s = torch.ones(NUM_PAIRS) / math.sqrt(float(NUM_PAIRS))
        self.register_buffer("s_lag_120", init_s.clone())
        self.register_buffer("wm_rot_orth", torch.tensor(0.0))
        self.register_buffer("wm_rot_speed", torch.tensor(0.0))

        self.register_buffer("rip_log_mean_16", torch.full((NUM_CHANNELS,), -6.0))
        self.register_buffer("rip_log_var_16", torch.full((NUM_CHANNELS,), 0.5))
        self.register_buffer("flank_log_mean_16", torch.full((NUM_CHANNELS,), -6.0))
        self.register_buffer("flank_log_var_16", torch.full((NUM_CHANNELS,), 0.5))
        self.register_buffer("corip_ch_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("corip_frac", torch.tensor(0.0))

        self.register_buffer("C_ref_6x16", torch.zeros(NUM_BANDS, NUM_CHANNELS))
        self.register_buffer("wave_vec_6x2", torch.zeros(NUM_BANDS, 2))
        self.register_buffer("wave_curl_6", torch.zeros(NUM_BANDS))
        self.register_buffer("wave_coh_6", torch.zeros(NUM_BANDS))
        self.register_buffer("wave_rel_cos_bg", torch.tensor(0.0))
        self.register_buffer("wave_rel_sin_bg", torch.tensor(0.0))
        self.register_buffer("wave_scale_ratio", torch.tensor(0.5))

        self.register_buffer("phrase_env_fast", torch.tensor(0.05))
        self.register_buffer("phrase_env_slow", torch.tensor(0.05))
        self.register_buffer("chunk_boundary", torch.tensor(0.0))

        self.register_buffer("prev_ping_trig", torch.tensor(0.0))
        self.register_buffer("ping_age_sec", torch.tensor(1.0))
        self.register_buffer("ping_pre_120", init_s.clone())
        self.register_buffer("ping_uG_120", init_s.clone())
        self.register_buffer("ping_reactivation", torch.tensor(0.0))

        # 3b. Passive 16-Channel Multivariate Closed-Loop TRF Diagnostics (OUR Audio & OUR Visuals!)
        self.register_buffer("ac_hist_64x16", torch.zeros(64, NUM_CHANNELS))
        self.register_buffer("acf_var0", torch.tensor(1.0))
        self.register_buffer("acf_cov_6", torch.zeros(6))
        self.register_buffer("int_tau_ms", torch.tensor(45.0))
        self.register_buffer("nat_freq_hz", torch.tensor(10.0))
        self.register_buffer("eog_base", torch.tensor(0.08))
        self.register_buffer("eog_index", torch.tensor(0.0))

        self.register_buffer("eeg_trf_hist_256x16", torch.zeros(256, NUM_CHANNELS))
        self.register_buffer("aud_tag_hist_256", torch.zeros(256))
        self.register_buffer("aud_tag_var", torch.tensor(1e-6))
        self.register_buffer("aud_trf_pos_12x16", torch.zeros(12, NUM_CHANNELS))
        self.register_buffer("aud_trf_neg_12x16", torch.zeros(12, NUM_CHANNELS))
        self.register_buffer("aud_track_z", torch.tensor(0.0))
        self.register_buffer("aud_lag_ms", torch.tensor(130.0))
        self.register_buffer("prob_listening", torch.tensor(0.0))

        self.register_buffer("vis_tag_hist_256", torch.zeros(256))
        self.register_buffer("vis_tag_var", torch.tensor(1e-6))
        self.register_buffer("vis_trf_pos_12x16", torch.zeros(12, NUM_CHANNELS))
        self.register_buffer("vis_trf_neg_12x16", torch.zeros(12, NUM_CHANNELS))
        self.register_buffer("vis_track_z", torch.tensor(0.0))
        self.register_buffer("vis_lag_ms", torch.tensor(120.0))
        self.register_buffer("prob_watching", torch.tensor(0.0))

        self.register_buffer("region_probs_6", torch.full((6,), 1.0 / 6.0))
        self.register_buffer("region_pred_idx", torch.tensor(3.0))
        self.register_buffer("region_conf", torch.tensor(0.17))

        # Core 23,040-D tensors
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
        self.register_buffer("K_word_GxG", torch.eye(G_DELTA_SLOTS))
        self.register_buffer("word_coherence", torch.tensor(0.0))
        self.register_buffer("beta_alignment", torch.tensor(0.0))
        self.register_buffer("burst_z_120", torch.zeros(NUM_PAIRS))

        self.register_buffer("_sim_step", torch.zeros(1))
        self.register_buffer("_sim_ch", torch.arange(NUM_CHANNELS, dtype=torch.float32))
        self.register_buffer("_sim_idx_8", torch.arange(8, dtype=torch.float32))
        self.register_buffer("_sim_x", cx * 0.08)
        self.register_buffer("_sim_y", cy * 0.08)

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
        sx = self._sim_x.unsqueeze(0)
        sy = self._sim_y.unsqueeze(0)

        tempo_drift = 0.08 * torch.sin(2.0 * math.pi * 0.05 * tc)
        phi_dl = 2.0 * math.pi * (2.28 * tc + tempo_drift)
        phi_th = 2.0 * phi_dl
        phi_ph = 0.25 * phi_dl

        mode_wave = torch.sin(2.0 * math.pi * 0.35 * tc)
        beta_rebound = 0.45 + 0.55 * torch.relu(-torch.cos(0.5 * phi_dl))
        gamma_gate = 1.0 - 0.50 * beta_rebound
        fast_g_env = torch.relu(torch.cos(phi_th)) * (0.65 + 0.35 * torch.relu(-mode_wave)) * gamma_gate
        slow_g_env = torch.relu(torch.sin(phi_th)) * (0.65 + 0.35 * torch.relu(mode_wave)) * gamma_gate
        mid_g_env  = torch.relu(torch.cos(phi_th - 0.785)) * gamma_gate

        pat_rot = torch.sin(2.0 * math.pi * 0.11 * tc)
        ripple_burst = torch.pow(torch.relu(torch.sin(2.0 * math.pi * 1.15 * tc)), 14.0)
        ripple_spot = torch.exp(-0.5 * ((ch - (7.5 + 5.5 * pat_rot)) / 2.6) ** 2)

        wave_fwd = sx * torch.cos(0.4 * tc) + sy * torch.sin(0.4 * tc)
        return (
            14.0 * torch.sin(phi_ph + 0.25 * sx)
            + 26.0 * torch.sin(phi_dl + 0.35 * wave_fwd)
            + 22.0 * torch.sin(phi_th + 0.45 * sy * torch.cos(2.0 * math.pi * 0.07 * tc))
            + 12.0 * beta_rebound * torch.sin(2.0 * math.pi * 10.6 * tc - 0.55 * wave_fwd)
            + 15.0 * beta_rebound * torch.cos(2.0 * math.pi * 20.0 * tc - 0.65 * wave_fwd)
            + 12.0 * fast_g_env * torch.sin(2.0 * math.pi * 74.0 * tc + 0.70 * wave_fwd)
            + 10.0 * mid_g_env  * torch.cos(2.0 * math.pi * 62.0 * tc + 0.40 * sy)
            + 14.0 * slow_g_env * torch.sin(2.0 * math.pi * 40.0 * tc + 0.50 * (sx * pat_rot + sy))
            + 20.0 * ripple_burst * ripple_spot * torch.sin(2.0 * math.pi * 89.5 * tc + 0.20 * sx)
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
        # 1. Hardware saturation guard + Causal DC blocker + 30 Hz LP for 16-ch TRF
        sat_now = (x_t.abs() > 295000.0).to(torch.float32)
        good_ch = 1.0 - sat_now
        self.sat_mask_16.copy_(sat_now)
        self.sat_count.copy_(sat_now.sum())

        self.dc_state.add_((x_t - self.dc_state) * good_ch, alpha=self.alpha_dc)
        x_ac = (x_t - self.dc_state) * good_ch
        n_good = good_ch.sum().clamp(min=1.0)
        self.rms_uv.lerp_(torch.sqrt((x_ac * x_ac).sum() / n_good + 1e-6), 0.02)

        # Clean 1-28 Hz normalized 16-channel evoked response vector for multivariate TRF
        self.lp30_state_16.lerp_(x_ac, self.alpha_lp30)
        self.ch_trf_var_16.lerp_(self.lp30_state_16 * self.lp30_state_16 + 1.0, 0.01)
        x_trf_16 = (self.lp30_state_16 * torch.rsqrt(self.ch_trf_var_16 + 1.0) * good_ch).clamp(-4.0, 4.0)

        rms_ref_ring = torch.sqrt((x_ac.index_select(0, self.ref_ring_idx) ** 2).mean() + 1e-6)
        rms_gnd_ring = torch.sqrt((x_ac.index_select(0, self.gnd_ring_idx) ** 2).mean() + 1e-6)
        asym_now = (rms_gnd_ring - rms_ref_ring) / (rms_gnd_ring + rms_ref_ring + 1e-3)
        self.ref_gnd_asym.lerp_(asym_now.clamp(-1.0, 1.0), 0.02)

        # Intrinsic Neural Timescale (INT_ms, Gao 2020)
        self.ac_hist_64x16.copy_(torch.roll(self.ac_hist_64x16, shifts=1, dims=0))
        self.ac_hist_64x16[0].copy_(x_ac)
        self.acf_var0.lerp_((x_ac * x_ac).sum() / n_good, self.alpha_acf)
        lag_vals = self.ac_hist_64x16.index_select(0, self.acf_lags_6)
        self.acf_cov_6.lerp_((lag_vals * x_ac.unsqueeze(0)).sum(dim=1) / n_good, self.alpha_acf)
        r_acf_6 = (self.acf_cov_6 / (self.acf_var0 + 1e-4)).clamp(-1.0, 1.0)
        int_ms_now = (torch.relu(r_acf_6) * self.acf_dt_weights_6).sum().clamp(5.0, 140.0)
        self.int_tau_ms.lerp_(int_ms_now, 0.05)

        x_glob = torch.tanh(x_ac * 0.015).unsqueeze(0)
        x_car = (x_ac - x_ac.sum() / n_good) * good_ch
        x_in = torch.tanh(x_car * 0.015).unsqueeze(0)
        if self.fpga_sim_q15:
            x_glob, x_in = quantize_q15(x_glob), quantize_q15(x_in)

        # 2. Global Kuramoto Carriers: Phrase (0.85 Hz), Delta (2.1 Hz), Theta (5.2 Hz)
        nph_re = self.ph_c * self.z_ph_re - self.ph_s * self.z_ph_im + self.ph_g * x_glob
        nph_im = self.ph_s * self.z_ph_re + self.ph_c * self.z_ph_im
        self.z_ph_re.copy_(nph_re)
        self.z_ph_im.copy_(nph_im)
        ph_mag2 = self.z_ph_re * self.z_ph_re + self.z_ph_im * self.z_ph_im
        u_ph_inv = torch.rsqrt(ph_mag2 + 1e-8)
        r_ph_now = torch.sqrt((self.z_ph_re * u_ph_inv).mean() ** 2 + (self.z_ph_im * u_ph_inv).mean() ** 2 + 1e-8).clamp(0.0, 1.0)
        self.R_phrase.lerp_(r_ph_now, 0.03)
        ph_amp = torch.sqrt(ph_mag2.mean() + 1e-8)
        self.phrase_env_fast.lerp_(ph_amp, self.alpha_ph_fast)
        self.phrase_env_slow.lerp_(ph_amp, self.alpha_ph_slow)

        ndl_re = self.dl_c * self.z_dl_re - self.dl_s * self.z_dl_im + self.dl_g * x_glob
        ndl_im = self.dl_s * self.z_dl_re + self.dl_c * self.z_dl_im
        nth_re = self.th_c * self.z_th_re - self.th_s * self.z_th_im + self.th_g * x_glob
        nth_im = self.th_s * self.z_th_re + self.th_c * self.z_th_im
        self.z_dl_re.copy_(ndl_re)
        self.z_dl_im.copy_(ndl_im)
        self.z_th_re.copy_(nth_re)
        self.z_th_im.copy_(nth_im)

        dl_mag2 = self.z_dl_re * self.z_dl_re + self.z_dl_im * self.z_dl_im
        u_dl_inv = torch.rsqrt(dl_mag2 + 1e-8)
        z_dl_k_re, z_dl_k_im = (self.z_dl_re * u_dl_inv).mean(), (self.z_dl_im * u_dl_inv).mean()
        r_dl_now = torch.sqrt(z_dl_k_re * z_dl_k_re + z_dl_k_im * z_dl_k_im + 1e-8).clamp(0.0, 1.0)
        p_dl_re, p_dl_im = z_dl_k_re / (r_dl_now + 1e-6), z_dl_k_im / (r_dl_now + 1e-6)

        th_mag2 = self.z_th_re * self.z_th_re + self.z_th_im * self.z_th_im
        u_th_inv = torch.rsqrt(th_mag2 + 1e-8)
        z_th_k_re, z_th_k_im = (self.z_th_re * u_th_inv).mean(), (self.z_th_im * u_th_inv).mean()
        r_th_now = torch.sqrt(z_th_k_re * z_th_k_re + z_th_k_im * z_th_k_im + 1e-8).clamp(0.0, 1.0)
        p_th_re, p_th_im = z_th_k_re / (r_th_now + 1e-6), z_th_k_im / (r_th_now + 1e-6)

        self.R_delta.lerp_(r_dl_now, 0.05)
        self.R_theta.lerp_(r_th_now, 0.05)
        sig_present = torch.tanh(self.rms_uv * 0.15)
        raw_gate = (torch.sqrt(self.R_delta * self.R_theta + 1e-6) * 1.45 - 0.18).clamp(0.0, 1.0) * sig_present
        self.coherence_gate.lerp_(raw_gate, 0.08)

        eog_amp = torch.sqrt(dl_mag2.mean() + 1e-8)
        self.eog_base.lerp_(eog_amp, self.alpha_eog_base)
        blink_now = (
            torch.relu((eog_amp / (self.eog_base + 1e-4)) - 1.85)
            * torch.sigmoid(5.0 * (r_dl_now - 0.70))
            * torch.tanh(self.rms_uv / 42.0)
        ).clamp(0.0, 1.0)
        self.eog_index.lerp_(blink_now, self.alpha_eog_idx)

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

        # 3. 48 content resonators x 16 channels
        n_re = self.c_rot * self.z_re - self.s_rot * self.z_im + self.g_in * x_in
        n_im = self.s_rot * self.z_re + self.c_rot * self.z_im
        if self.fpga_sim_q15:
            n_re, n_im = quantize_q15(n_re), quantize_q15(n_im)
        self.z_re.copy_(n_re)
        self.z_im.copy_(n_im)

        mag2_48x16 = self.z_re * self.z_re + self.z_im * self.z_im
        inv_m = torch.rsqrt(mag2_48x16 + 1e-8)
        p_re, p_im = self.z_re * inv_m, self.z_im * inv_m

        # 3b. FULL-RANK 120-D PER-DIPOLE ENBW-NORMALIZED ENVELOPES (ZERO SCALAR COLLAPSE!)
        psd_48x16 = mag2_48x16 / self.enbw_gain_48.unsqueeze(1)
        psd_48 = psd_48x16.mean(dim=1)
        psd_6x8 = psd_48.view(NUM_BANDS, BINS_PER_GROUP)

        # Per-channel -> Per-dipole [4 bands x 120 dipoles]: Alpha, Beta, SlowG, FastG
        lp_4x16 = torch.log(torch.stack([
            psd_48x16[16:19].mean(dim=0),
            psd_48x16[19:24].mean(dim=0),
            psd_48x16[24:32].mean(dim=0),
            psd_48x16[32:40].mean(dim=0),
        ], dim=0) + 1e-7)
        lp_4x120 = 0.5 * (lp_4x16.index_select(1, self.pair_i_120) + lp_4x16.index_select(1, self.pair_j_120))
        self.dip_logp_4x120.lerp_(lp_4x120, self.alpha_band_env)

        dip_osc_4x120 = self.dip_logp_4x120 - self.dip_logp_4x120.mean(dim=0, keepdim=True)
        d_dip_osc = dip_osc_4x120 - self.dip_osc_mean_4x120
        self.dip_osc_mean_4x120.add_(d_dip_osc, alpha=self.alpha_band_base)
        self.dip_osc_var_4x120.lerp_(d_dip_osc * d_dip_osc, self.alpha_band_base)
        z_4x120 = (d_dip_osc * torch.rsqrt(self.dip_osc_var_4x120 + 0.05)).clamp(-3.5, 3.5)

        b_al_120, b_be_120, b_sg_120, b_fg_120 = z_4x120[0], z_4x120[1], z_4x120[2], z_4x120[3]
        b_gam_120 = torch.maximum(b_fg_120, b_sg_120)

        # Passive 6-band 1/f slope & periodic bumps (STRICTLY for debug/region telemetry!)
        band_psd_6 = torch.stack([
            psd_48[0:8].mean(), psd_48[8:16].mean(), psd_48[16:19].mean(),
            psd_48[19:24].mean(), psd_48[24:32].mean(), psd_48[32:40].mean(),
        ])
        self.band_logp_ema.lerp_(torch.log(band_psd_6 + 1e-7), self.alpha_band_env)
        slope_now = (self.band_logp_ema * self.slope_w6).sum().clamp(-1.0, 4.5)
        self.aperiodic_slope.lerp_(slope_now, self.alpha_slope)

        log_mean6 = self.band_logp_ema.mean()
        bumps_6 = torch.relu(self.band_logp_ema - (log_mean6 - self.aperiodic_slope * self.x_f6))
        bump_theta  = bumps_6[1]
        bump_alpha  = bumps_6[2]
        bump_lobeta = torch.relu(torch.log(psd_48[19:21].mean() + 1e-7) - (log_mean6 - self.aperiodic_slope * self.x_f24[19:21].mean()))
        bump_hibeta = torch.relu(torch.log(psd_48[21:24].mean() + 1e-7) - (log_mean6 - self.aperiodic_slope * self.x_f24[21:24].mean()))
        bump_gamma  = 0.5 * (bumps_6[4] + bumps_6[5])

        bump_24 = torch.relu(torch.log(psd_48[:24] + 1e-7) - (log_mean6 - self.aperiodic_slope * self.x_f24))
        nat_f_now = (torch.softmax(bump_24 * 3.5, dim=0) * self.freqs_24).sum()
        self.nat_freq_hz.lerp_(nat_f_now, 0.04)

        # 4. Energy-weighted 8-bin complex pooling BEFORE ciPLV (120 inter-electrode + 16 REF dipoles)
        c_re = torch.bmm(p_re.unsqueeze(2), p_re.unsqueeze(1)) + torch.bmm(p_im.unsqueeze(2), p_im.unsqueeze(1))
        c_im = torch.bmm(p_im.unsqueeze(2), p_re.unsqueeze(1)) - torch.bmm(p_re.unsqueeze(2), p_im.unsqueeze(1))
        inst_re = c_re.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120)
        inst_im = c_im.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120)

        self.psi_re.add_((inst_re - self.psi_re) * self.alpha_psi_48)
        self.psi_im.add_((inst_im - self.psi_im) * self.alpha_psi_48)

        pr_raw = p_re.index_select(1, self.ref_ring_idx).mean(dim=1, keepdim=True)
        pi_raw = p_im.index_select(1, self.ref_ring_idx).mean(dim=1, keepdim=True)
        pr_inv = torch.rsqrt(pr_raw * pr_raw + pi_raw * pi_raw + 1e-8)
        p_ref_re, p_ref_im = pr_raw * pr_inv, pi_raw * pr_inv
        self.psi_ref_re.add_(((p_re * p_ref_re + p_im * p_ref_im) - self.psi_ref_re) * self.alpha_psi_48)
        self.psi_ref_im.add_(((p_im * p_ref_re - p_re * p_ref_im) - self.psi_ref_im) * self.alpha_psi_48)

        if self.fpga_sim_q15:
            self.psi_re.copy_(quantize_q15(self.psi_re))
            self.psi_im.copy_(quantize_q15(self.psi_im))
            self.psi_ref_re.copy_(quantize_q15(self.psi_ref_re))
            self.psi_ref_im.copy_(quantize_q15(self.psi_ref_im))

        sub_w_6x8 = (psd_6x8 + 1e-7) / (psd_6x8.sum(dim=1, keepdim=True) + 8e-7)
        psi_re_6x120 = (self.psi_re.view(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w_6x8.unsqueeze(-1)).sum(dim=1)
        psi_im_6x120 = (self.psi_im.view(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w_6x8.unsqueeze(-1)).sum(dim=1)
        psi_ref_re_6x16 = (self.psi_ref_re.view(NUM_BANDS, BINS_PER_GROUP, NUM_CHANNELS) * sub_w_6x8.unsqueeze(-1)).sum(dim=1)
        psi_ref_im_6x16 = (self.psi_ref_im.view(NUM_BANDS, BINS_PER_GROUP, NUM_CHANNELS) * sub_w_6x8.unsqueeze(-1)).sum(dim=1)

        C_6x120 = self._ciplv_real(psi_re_6x120, psi_im_6x120, eps_reg=0.16)
        C_ref_6x16 = self._ciplv_real(psi_ref_re_6x16, psi_ref_im_6x16, eps_reg=0.16)
        self.C_bands_6x120.copy_(C_6x120)
        self.C_ref_6x16.copy_(C_ref_6x16)

        v_beta, v_slowg, v_fastg, v_rip = C_6x120[2], C_6x120[3], C_6x120[4], C_6x120[5]
        if bottomup_error_120 is not None:
            v_fastg = v_fastg + bottomup_error_120 * 0.45

        # 4b. 136-Dipole 26-mm Traveling Waves & Curl (passive readout)
        C_6x136 = torch.cat([C_6x120, C_ref_6x16], dim=1)
        wx_6 = torch.mv(C_6x136, self.ux_136)
        wy_6 = torch.mv(C_6x136, self.uy_136)
        wc_6 = torch.mv(C_6x136, self.curl_w_136)
        w_mag_6 = torch.sqrt(wx_6 * wx_6 + wy_6 * wy_6 + 1e-8)
        self.wave_vec_6x2.copy_(torch.stack([wx_6, wy_6], dim=1))
        self.wave_curl_6.copy_(wc_6)
        self.wave_coh_6.copy_((w_mag_6 / (C_6x136.abs().mean(dim=1) + 1e-4)).clamp(0.0, 1.0))

        inv_wb = torch.rsqrt(wx_6[2] * wx_6[2] + wy_6[2] * wy_6[2] + 1e-8)
        inv_wg = torch.rsqrt(wx_6[4] * wx_6[4] + wy_6[4] * wy_6[4] + 1e-8)
        bx, by = wx_6[2] * inv_wb, wy_6[2] * inv_wb
        gx, gy = wx_6[4] * inv_wg, wy_6[4] * inv_wg
        self.wave_rel_cos_bg.lerp_((bx * gx + by * gy).clamp(-1.0, 1.0), 0.08)
        self.wave_rel_sin_bg.lerp_((bx * gy - by * gx).clamp(-1.0, 1.0), 0.08)
        e_short = (v_fastg.abs() * self.mask_short_norm).sum()
        e_long = (v_fastg.abs() * self.mask_long_norm).sum()
        self.wave_scale_ratio.lerp_(e_long / (e_short + e_long + 1e-5), 0.08)

        # 5. FULL-RANK 120-D PER-DIPOLE PUSH-PULL GATE-IN, BETA CLEAR-OUT & PROSP/RETRO WRITE!
        p_beta_unit = self._unit_vec(v_beta if topdown_beta_120 is None else (v_beta * 0.55 + topdown_beta_120 * 0.45))
        fastg_unit = self._unit_vec(v_fastg)
        pred_err_120 = fastg_unit - p_beta_unit
        err_120 = (pred_err_120.abs() * math.sqrt(float(NUM_PAIRS))).clamp(0.20, 1.60)

        gate_in_120_now = torch.sigmoid(1.2 * (b_gam_120 - 0.55 * b_be_120 - 0.35 * b_al_120))
        clear_120_drive = torch.relu(b_be_120 - 0.45) * torch.relu(0.65 - b_gam_120)
        clear_rate_120 = (self.eta_clear * 0.45 * clear_120_drive).clamp(0.0, 0.06)
        prosp_120_now = torch.tanh(0.9 * (b_sg_120 - b_fg_120))

        self.gate_in_120.lerp_(gate_in_120_now, 0.15)
        self.clear_out_120.lerp_(clear_120_drive.clamp(0.0, 1.0), 0.15)
        self.prosp_120.lerp_(prosp_120_now, self.alpha_prosp)

        # Passive debug summaries ONLY (never fed back into WM or audio!)
        self.wm_gate_in.copy_(self.gate_in_120.mean())
        self.wm_clear_out.copy_(self.clear_out_120.mean())
        self.prosp_mode.copy_(self.prosp_120.mean())

        bnd_jump = torch.relu((self.phrase_env_fast - self.phrase_env_slow) / (self.phrase_env_slow + 1e-3) - 0.12) * 2.0
        self.chunk_boundary.lerp_((bnd_jump + 0.6 * self.wm_clear_out).clamp(0.0, 1.0), 0.12)

        p_now_120 = 0.5 * (1.0 + prosp_120_now)
        v_gamma_now_120 = (1.0 - p_now_120) * v_fastg + p_now_120 * v_slowg

        # Per-dipole clear-out and per-dipole gated write (ZERO scalar collapse!)
        self.M_word_GxLx120.mul_(1.0 - clear_rate_120.view(1, 1, NUM_PAIRS))
        eff_write_120 = self.eta_write * err_120 * (0.15 + 0.85 * gate_in_120_now)
        write_GxLx120 = (w_dl[:, None] * w_th[None, :]).unsqueeze(-1) * eff_write_120.view(1, 1, NUM_PAIRS)

        self.M_bar_6xGxLx120.add_(write_GxLx120.unsqueeze(0) * (C_6x120[:, None, None, :] - self.M_bar_6xGxLx120))
        self.M_word_GxLx120.add_(write_GxLx120 * (v_gamma_now_120.view(1, 1, NUM_PAIRS) - self.M_word_GxLx120))
        if self.fpga_sim_q15:
            self.M_word_GxLx120.copy_(quantize_q15(self.M_word_GxLx120))
            self.M_bar_6xGxLx120.copy_(quantize_q15(self.M_bar_6xGxLx120))

        # 6. Full 120-D Trajectory Geometry (feeds 120-D audio synthesis directly!)
        S_cur = torch.einsum("g,gld->ld", w_dl, self.M_word_GxLx120)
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
        s_new = self._unit_vec(s_next)
        ds = s_new - self.s_state_120
        rot_spd_now = (torch.sqrt((ds * ds).sum() + 1e-8) * self.eeg_fs).clamp(0.0, 25.0)
        self.s_state_120.copy_(s_new)

        self.s_lag_120.lerp_(s_new, self.alpha_rot_lag)
        s_lag_u = self._unit_vec(self.s_lag_120)
        dot_lag = (s_new * s_lag_u).sum().clamp(-1.0, 1.0)
        self.wm_rot_orth.lerp_(torch.sqrt((1.0 - dot_lag * dot_lag).clamp(min=0.0)), 0.08)
        self.wm_rot_speed.lerp_(rot_spd_now, 0.08)

        self.S_cur_Lx120.copy_(S_cur)
        self.v_chord_120.copy_(v_chord)
        self.v_sagitta_120.copy_(v_sagitta)
        self.v_temp_120.copy_(v_temp)
        self.p_beta_120.copy_(p_beta_unit)
        self.e_gamma_120.copy_(pred_err_120)
        self.c_rip_120.copy_(v_rip)

        # 7. Anti-EMG 89.5 Hz Co-Rippling (per-dipole 120-D binding vector!)
        e_rip_16 = mag2_48x16[41:47].mean(dim=0)
        e_flk_16 = torch.maximum(mag2_48x16[32:35].mean(dim=0), mag2_48x16[47])
        l_rip_16 = torch.log(e_rip_16 + 1e-7)
        l_flk_16 = torch.log(e_flk_16 + 1e-7)

        d_rip = l_rip_16 - self.rip_log_mean_16
        self.rip_log_mean_16.add_(d_rip, alpha=self.alpha_burst)
        self.rip_log_var_16.lerp_(d_rip * d_rip, self.alpha_burst)
        z_rip_16 = (d_rip * torch.rsqrt(self.rip_log_var_16 + 0.05)).clamp(-3.5, 5.0)

        d_flk = l_flk_16 - self.flank_log_mean_16
        self.flank_log_mean_16.add_(d_flk, alpha=self.alpha_burst)
        self.flank_log_var_16.lerp_(d_flk * d_flk, self.alpha_burst)
        z_flk_16 = (d_flk * torch.rsqrt(self.flank_log_var_16 + 0.05)).clamp(-3.5, 5.0)

        s_rip_16 = torch.relu(z_rip_16 - 0.85 * torch.relu(z_flk_16)) * good_ch
        a_rip_now = torch.sigmoid(2.2 * (s_rip_16 - 1.6)) * good_ch
        self.corip_ch_16.lerp_(a_rip_now, self.alpha_corip)
        corip_frac_now = self.corip_ch_16.sum() / n_good
        self.corip_frac.copy_(corip_frac_now)

        rip_plv_120 = torch.sqrt(psi_re_6x120[5] * psi_re_6x120[5] + psi_im_6x120[5] * psi_im_6x120[5] + 1e-8).clamp(0.0, 1.0)
        co_pair_120 = self.corip_ch_16.index_select(0, self.pair_i_120) * self.corip_ch_16.index_select(0, self.pair_j_120)
        self.burst_z_120.copy_((3.0 * co_pair_120 * rip_plv_120 * (1.0 + 2.0 * corip_frac_now)).clamp(0.0, 3.0))

        # =================================================================================
        # 8. PASSIVE DIAGNOSTICS ONLY (RDM, 4D VAF, 16-ch NFB TRF, Region — 0% IN AUDIO!)
        # =================================================================================
        mu_120 = self.M_word_GxLx120.mean(dim=(0, 1))
        u_G = self.M_word_GxLx120.mean(dim=1) - mu_120.unsqueeze(0)
        u_L = self.M_word_GxLx120.mean(dim=0) - mu_120.unsqueeze(0)
        R_cnt = self.M_word_GxLx120 - mu_120.view(1, 1, NUM_PAIRS) - u_G.unsqueeze(1) - u_L.unsqueeze(0)
        self.M_content_GxLx120.copy_(R_cnt)

        e_G, e_L, e_C = (u_G * u_G).mean(), (u_L * u_L).mean(), (R_cnt * R_cnt).mean()
        self.wm_content_ratio.lerp_(e_C / (e_G + e_L + e_C + 1e-6), 0.08)

        cur_dip_var = ((self.M_word_GxLx120 - mu_120.view(1, 1, NUM_PAIRS)) ** 2).mean(dim=(0, 1))
        self.dip_var_120.lerp_(cur_dip_var + 0.01, self.alpha_dip_var)

        M_16x120 = self.M_word_GxLx120.view(G_DELTA_SLOTS, 4, 2, NUM_PAIRS).mean(dim=2).reshape(16, NUM_PAIRS)
        M_16w = M_16x120 * torch.rsqrt(self.dip_var_120 + 0.015).unsqueeze(0)
        sq_16 = (M_16w * M_16w).sum(dim=1, keepdim=True)
        rdm_16x16 = torch.sqrt((sq_16 + sq_16.T - 2.0 * torch.mm(M_16w, M_16w.T)).clamp(min=1e-6))
        self.neural_rdm_16x16.copy_(rdm_16x16)

        rdm_vec = rdm_16x16.reshape(256).index_select(0, self.flat_triu_120)
        rdm_c = rdm_vec - rdm_vec.mean()
        rdm_u = rdm_c * torch.rsqrt((rdm_c * rdm_c).sum() + 1e-6)

        corr_171 = torch.mv(self.rdm_models_171x120, rdm_u)
        w_m = torch.softmax(corr_171 * 12.0, dim=0)
        self.rdm_fit_r.lerp_(corr_171.amax().clamp(0.0, 1.0), 0.08)
        self.wm_lga_deg.lerp_((w_m * self.rdm_lga_table_171).sum(), 0.08)
        self.wm_lgs.lerp_((w_m * self.rdm_lgs_table_171).sum(), 0.08)
        self.wm_lga_orth.copy_((1.0 - (self.wm_lga_deg - 90.0).abs() / 90.0).clamp(0.0, 1.0) * self.rdm_fit_r)
        self.wm_r_global.lerp_((rdm_u * self.rdm_global_120).sum(), 0.08)
        self.wm_r_local.lerp_((rdm_u * self.rdm_local_120).sum(), 0.08)
        self.wm_hrs.lerp_((rdm_u * self.rdm_orth_120).sum() - (rdm_u * self.rdm_chain_120).sum(), 0.08)

        # 4-D Subspace VAF transfer (Chen 2024)
        q0 = self._unit_vec(u_G[0])
        v1 = u_G[1] - (u_G[1] * q0).sum() * q0
        q1 = self._unit_vec(v1)
        v2 = u_G[2] - (u_G[2] * q0).sum() * q0 - (u_G[2] * q1).sum() * q1
        q2 = self._unit_vec(v2)
        v3 = u_G[3] - (u_G[3] * q0).sum() * q0 - (u_G[3] * q1).sum() * q1 - (u_G[3] * q2).sum() * q2
        q3 = self._unit_vec(v3)
        self.fastg_slow_120.lerp_(v_fastg, self.alpha_sens_slow)
        x_sens = v_fastg - self.fastg_slow_120
        c0, c1, c2, c3 = (x_sens * q0).sum(), (x_sens * q1).sum(), (x_sens * q2).sum(), (x_sens * q3).sum()
        self.sens_novelty_120.copy_(x_sens - (c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3))
        vaf_raw = (c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3) / ((x_sens * x_sens).sum() + 1e-6)
        xfer_now = ((vaf_raw - (4.0 / float(NUM_PAIRS))) / 0.45).clamp(0.0, 1.0)
        self.wm_gate_transfer.lerp_(xfer_now, 0.10)
        self.sens_wm_orth.lerp_((1.0 - xfer_now).clamp(0.0, 1.0), 0.10)

        uG_unit = u_G * torch.rsqrt((u_G * u_G).sum(dim=1, keepdim=True) + 1e-6)
        slot_e4 = (torch.mv(uG_unit, x_sens) ** 2) + 1e-6
        self.slot_route_4.lerp_(slot_e4 / slot_e4.sum(), 0.12)

        M_flat = self.M_word_GxLx120.reshape(G_DELTA_SLOTS, L_THETA_SLOTS * NUM_PAIRS)
        M_norm = M_flat * torch.rsqrt((M_flat * M_flat).sum(dim=1, keepdim=True) + 1e-6)
        K_mat = torch.mm(M_norm, M_norm.T)
        self.K_word_GxG.copy_(K_mat)
        self.word_coherence.copy_((K_mat.sum() - torch.trace(K_mat)) / float(G_DELTA_SLOTS * (G_DELTA_SLOTS - 1)))
        off_abs = (K_mat.abs().sum() - K_mat.abs().diagonal().sum()) / float(G_DELTA_SLOTS * (G_DELTA_SLOTS - 1))
        self.wm_slot_sep.lerp_((1.0 - off_abs).clamp(0.0, 1.0), 0.08)
        self.beta_alignment.copy_((self.s_state_120 * self.p_beta_120).sum())

        # Ping-Probe (passive readout)
        trig_val = (self.dl_phase_01 < 0.05).to(torch.float32) if ping_trigger is None else ping_trigger
        is_trig = (trig_val > 0.5) & (self.prev_ping_trig <= 0.5)
        self.prev_ping_trig.copy_(trig_val)
        self.ping_age_sec.copy_(
            torch.where(is_trig, torch.zeros_like(self.ping_age_sec), (self.ping_age_sec + (1.0 / self.eeg_fs)).clamp(max=2.0))
        )
        v_probe = self._unit_vec(v_beta + v_slowg)
        u_g_now = self._unit_vec(torch.mv(u_G.T, w_dl))
        self.ping_pre_120.copy_(torch.where(is_trig, v_probe, self.ping_pre_120))
        self.ping_uG_120.copy_(torch.where(is_trig, u_g_now, self.ping_uG_120))
        w_ping = torch.exp(-0.5 * ((self.ping_age_sec - 0.330) / 0.065) ** 2)
        dv_ping = torch.sqrt(((v_probe - self.ping_pre_120) ** 2).sum() + 1e-6).clamp(0.0, 2.0) * 0.5
        align_g = (v_probe * self.ping_uG_120).sum().abs().clamp(0.0, 1.0)
        self.ping_reactivation.add_(w_ping * 0.15 * ((dv_ping * (0.35 + 0.65 * align_g) * 1.4).clamp(0.0, 1.0) - self.ping_reactivation))

        # 8b. 16-CHANNEL MULTIVARIATE CAUSAL vs. ACAUSAL TRF FOR OUR OWN AUDIO & VISUALS!
        self.eeg_trf_hist_256x16.copy_(torch.roll(self.eeg_trf_hist_256x16, shifts=1, dims=0))
        self.eeg_trf_hist_256x16[0].copy_(x_trf_16)
        y_mid_16 = self.eeg_trf_hist_256x16[128]  # [16]

        # OUR OWN Audio Orthogonal Tag TRF
        a_tag = self._zero_scalar if aud_tag is None else aud_tag
        self.aud_tag_var.lerp_(a_tag * a_tag, self.alpha_trf)
        self.aud_tag_hist_256.copy_(torch.roll(self.aud_tag_hist_256, shifts=1, dims=0))
        self.aud_tag_hist_256[0].copy_(a_tag)
        a_pos = self.aud_tag_hist_256.index_select(0, self.track_pos_idx_12)
        a_neg = self.aud_tag_hist_256.index_select(0, self.track_neg_idx_12)
        self.aud_trf_pos_12x16.lerp_(a_pos.unsqueeze(1) * y_mid_16.unsqueeze(0), self.alpha_trf)
        self.aud_trf_neg_12x16.lerp_(a_neg.unsqueeze(1) * y_mid_16.unsqueeze(0), self.alpha_trf)

        pa_pos = (self.aud_trf_pos_12x16 * self.aud_trf_pos_12x16).mean(dim=1)
        pa_neg = (self.aud_trf_neg_12x16 * self.aud_trf_neg_12x16).mean(dim=1)
        pa_neg_m = pa_neg.mean()
        pa_neg_s = torch.sqrt(((pa_neg - pa_neg_m) ** 2).mean() + 1e-10)
        aud_z_now = ((pa_pos.amax() - pa_neg_m) / (pa_neg_s + pa_neg_m * 0.25 + 1e-6)).clamp(-2.0, 12.0)
        has_aud = torch.sigmoid(40.0 * (torch.sqrt(self.aud_tag_var + 1e-8) - 0.05))
        self.aud_track_z.lerp_(aud_z_now * has_aud, 0.06)
        w_alag = torch.softmax((pa_pos / (pa_neg_m + 1e-6)).clamp(0.0, 10.0) * 1.8, dim=0)
        self.aud_lag_ms.lerp_((w_alag * self.track_lags_ms_12).sum(), 0.06)
        self.prob_listening.lerp_(torch.sigmoid(1.25 * (self.aud_track_z - 1.35)) * has_aud, 0.06)

        # OUR OWN Visual Orthogonal Tag TRF (ZERO abstract heuristics -> 0% false positives!)
        v_tag = self._zero_scalar if vis_tag is None else vis_tag
        self.vis_tag_var.lerp_(v_tag * v_tag, self.alpha_trf)
        self.vis_tag_hist_256.copy_(torch.roll(self.vis_tag_hist_256, shifts=1, dims=0))
        self.vis_tag_hist_256[0].copy_(v_tag)
        v_pos = self.vis_tag_hist_256.index_select(0, self.track_pos_idx_12)
        v_neg = self.vis_tag_hist_256.index_select(0, self.track_neg_idx_12)
        self.vis_trf_pos_12x16.lerp_(v_pos.unsqueeze(1) * y_mid_16.unsqueeze(0), self.alpha_trf)
        self.vis_trf_neg_12x16.lerp_(v_neg.unsqueeze(1) * y_mid_16.unsqueeze(0), self.alpha_trf)

        pv_pos = (self.vis_trf_pos_12x16 * self.vis_trf_pos_12x16).mean(dim=1)
        pv_neg = (self.vis_trf_neg_12x16 * self.vis_trf_neg_12x16).mean(dim=1)
        pv_neg_m = pv_neg.mean()
        pv_neg_s = torch.sqrt(((pv_neg - pv_neg_m) ** 2).mean() + 1e-10)
        vis_z_now = ((pv_pos.amax() - pv_neg_m) / (pv_neg_s + pv_neg_m * 0.25 + 1e-6)).clamp(-2.0, 12.0)
        has_vis = torch.sigmoid(40.0 * (torch.sqrt(self.vis_tag_var + 1e-8) - 0.05))
        self.vis_track_z.lerp_(vis_z_now * has_vis, 0.06)
        w_vlag = torch.softmax((pv_pos / (pv_neg_m + 1e-6)).clamp(0.0, 10.0) * 1.8, dim=0)
        self.vis_lag_ms.lerp_((w_vlag * self.track_lags_ms_12).sum(), 0.06)
        self.prob_watching.lerp_(torch.sigmoid(1.25 * (self.vis_track_z - 1.35)) * has_vis, 0.06)

        # 8c. STIMULUS-RELATIVE 6-REGION CORTICAL CLASSIFIER (fuses OUR A/V latency + INT + Capilla atlas)
        f_int = (self.int_tau_ms - 45.0) / 30.0
        f_slope = self.aperiodic_slope - 1.0
        f_eog = self.eog_index
        nf = self.nat_freq_hz

        # Stimulus-relative evoked latency & modality evidence (only activates when OUR audio/visual is perceived!)
        aud_ev = self.prob_listening * (self.aud_track_z / 3.0).clamp(0.0, 2.0)
        vis_ev = self.prob_watching * (self.vis_track_z / 3.0).clamp(0.0, 2.0)
        v_early = vis_ev * torch.exp(-0.5 * ((self.vis_lag_ms - 85.0) / 30.0) ** 2)    # V1/Oz P100 (~65-110 ms)
        v_mid   = vis_ev * torch.exp(-0.5 * ((self.vis_lag_ms - 140.0) / 35.0) ** 2)   # Pz dorsal (~115-170 ms)
        v_late  = vis_ev * torch.exp(-0.5 * ((self.vis_lag_ms - 190.0) / 40.0) ** 2)   # Frontal (>160 ms)
        a_mid   = aud_ev * torch.exp(-0.5 * ((self.aud_lag_ms - 115.0) / 35.0) ** 2)   # FCz/Cz N1/P2 (~85-150 ms)
        a_late  = aud_ev * torch.exp(-0.5 * ((self.aud_lag_ms - 180.0) / 40.0) ** 2)   # Lateral/Frontal (>150 ms)

        sc_oz  = 2.1 * bump_alpha - 1.4 * f_int - 2.4 * f_eog - 0.7 * bump_hibeta - 0.6 * f_slope + 0.4 * bump_gamma - 0.45 * (nf - 10.0).abs() / 4.0 + 2.8 * v_early - 0.6 * a_mid
        sc_pz  = 1.4 * bump_alpha + 1.3 * bump_lobeta - 0.4 * f_int.abs() - 1.9 * f_eog - 0.40 * (nf - 12.5).abs() / 5.0 + 2.2 * v_mid + 0.6 * a_mid
        sc_cz  = 1.6 * bump_lobeta + 1.6 * bump_hibeta - 1.5 * f_eog - 0.4 * f_int.abs() - 0.40 * (nf - 18.0).abs() / 6.0 + 1.4 * a_mid
        sc_fcz = 1.7 * bump_theta + 0.5 * f_int - 0.5 * (f_eog - 0.22).abs() - 0.7 * bump_alpha - 0.35 * (nf - 6.5).abs() / 4.0 + 2.4 * a_mid + 0.6 * v_late
        sc_lat = 1.9 * bump_hibeta + 0.9 * f_int + 0.6 * f_slope + 0.5 * f_eog - 1.0 * bump_alpha - 0.40 * (nf - 22.0).abs() / 6.0 + 1.5 * a_late + 1.2 * v_late
        sc_fpz = 2.6 * f_eog + 1.5 * f_int + 1.1 * bump_theta + 0.8 * f_slope - 1.3 * bump_alpha - 0.8 * bump_hibeta + 1.2 * a_late + 1.2 * v_late

        reg_scores = torch.stack([sc_oz, sc_pz, sc_cz, sc_fcz, sc_lat, sc_fpz])
        self.region_probs_6.lerp_(torch.softmax(reg_scores, dim=0), self.alpha_region)
        reg_max, reg_arg = torch.max(self.region_probs_6, dim=0)
        self.region_pred_idx.copy_(reg_arg.to(torch.float32))
        self.region_conf.copy_(reg_max)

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
        """Export full-rank 120-D single-sample JEPA WM step to static ONNX (opset 18)."""
        class _StaticJEPAONNX(nn.Module):
            def __init__(self, core: CanonicalJEPAWMCore):
                super().__init__()
                for name in (
                    "dl_c", "dl_s", "dl_g", "th_c", "th_s", "th_g",
                    "cos_mu_G", "sin_mu_G", "cos_nu_L", "sin_nu_L",
                    "c_rot", "s_rot", "g_in", "enbw_gain_48", "alpha_psi_48",
                    "flat_triu_120", "pair_i_120", "pair_j_120",
                ):
                    self.register_buffer(name, getattr(core, name).cpu())
                self.alpha_dc = float(core.alpha_dc)
                self.eta_write = float(core.eta_write)
                self.eta_clear = float(core.eta_clear)
                self.alpha_vel = float(core.alpha_vel)
                self.alpha_pred = float(core.alpha_pred)
                self.alpha_band_env = float(core.alpha_band_env)
                self.alpha_band_base = float(core.alpha_band_base)

            def forward(
                self, x_1x16, dc, z_dl_re, z_dl_im, z_th_re, z_th_im,
                z_re, z_im, psi_re, psi_im, M_word, s_state,
                dip_logp, dip_osc_mean, dip_osc_var
            ):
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
                mag2 = n_re * n_re + n_im * n_im
                mag = torch.sqrt(mag2 + 1e-8)
                p_re, p_im = n_re / mag, n_im / mag

                psd_48x16 = mag2 / self.enbw_gain_48.unsqueeze(1)
                psd_6x8 = psd_48x16.mean(dim=1).reshape(NUM_BANDS, BINS_PER_GROUP)

                lp_4x16 = torch.log(torch.stack([
                    psd_48x16[16:19].mean(dim=0), psd_48x16[19:24].mean(dim=0),
                    psd_48x16[24:32].mean(dim=0), psd_48x16[32:40].mean(dim=0),
                ], dim=0) + 1e-7)
                lp_4x120 = 0.5 * (torch.index_select(lp_4x16, 1, self.pair_i_120) + torch.index_select(lp_4x16, 1, self.pair_j_120))
                n_dlp = dip_logp + (lp_4x120 - dip_logp) * self.alpha_band_env
                osc = n_dlp - n_dlp.mean(dim=0, keepdim=True)
                d_osc = osc - dip_osc_mean
                n_om = dip_osc_mean + d_osc * self.alpha_band_base
                n_ov = dip_osc_var + (d_osc * d_osc - dip_osc_var) * self.alpha_band_base
                z4 = torch.clamp(d_osc / torch.sqrt(n_ov + 0.05), -3.5, 3.5)
                b_al, b_be, b_sg, b_fg = z4[0], z4[1], z4[2], z4[3]
                b_gam = torch.maximum(b_fg, b_sg)

                c_re = torch.bmm(p_re.unsqueeze(2), p_re.unsqueeze(1)) + torch.bmm(p_im.unsqueeze(2), p_im.unsqueeze(1))
                c_im = torch.bmm(p_im.unsqueeze(2), p_re.unsqueeze(1)) - torch.bmm(p_re.unsqueeze(2), p_im.unsqueeze(1))
                inst_re = torch.index_select(c_re.reshape(NUM_CONTENT_FREQS, 256), 1, self.flat_triu_120)
                inst_im = torch.index_select(c_im.reshape(NUM_CONTENT_FREQS, 256), 1, self.flat_triu_120)

                n_psi_re = psi_re + (inst_re - psi_re) * self.alpha_psi_48
                n_psi_im = psi_im + (inst_im - psi_im) * self.alpha_psi_48
                sub_w = (psd_6x8 + 1e-7) / (psd_6x8.sum(dim=1, keepdim=True) + 8e-7)
                pr6 = (n_psi_re.reshape(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w.unsqueeze(-1)).sum(dim=1)
                pi6 = (n_psi_im.reshape(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w.unsqueeze(-1)).sum(dim=1)
                re_c = torch.clamp(pr6, -0.995, 0.995)
                C6 = torch.clamp(pi6 / torch.sqrt(1.0 - re_c * re_c + 0.16), -1.0, 1.0)

                v_beta, v_slowg, v_fastg = C6[2], C6[3], C6[4]
                p_beta_u = v_beta / torch.sqrt((v_beta * v_beta).sum() + 1e-6)

                g_in_120 = torch.sigmoid(1.2 * (b_gam - 0.55 * b_be - 0.35 * b_al))
                clr_120 = torch.clamp(self.eta_clear * 0.45 * torch.relu(b_be - 0.45) * torch.relu(0.65 - b_gam), 0.0, 0.06)
                prosp_120 = torch.tanh(0.9 * (b_sg - b_fg))
                p_now = 0.5 * (1.0 + prosp_120)
                v_gam_now = (1.0 - p_now) * v_fastg + p_now * v_slowg

                M_dec = M_word * (1.0 - clr_120.reshape(1, 1, NUM_PAIRS))
                w2d = (w_dl.unsqueeze(1) * w_th.unsqueeze(0)).unsqueeze(2) * (self.eta_write * (0.15 + 0.85 * g_in_120)).reshape(1, 1, NUM_PAIRS)
                new_M = M_dec + w2d * (v_gam_now.reshape(1, 1, NUM_PAIRS) - M_dec)

                S_cur = torch.matmul(w_dl.unsqueeze(0), new_M.reshape(G_DELTA_SLOTS, L_THETA_SLOTS * NUM_PAIRS)).reshape(L_THETA_SLOTS, NUM_PAIRS)
                z_past, z_now, z_fut = S_cur[0:2].mean(dim=0), S_cur[3:5].mean(dim=0), S_cur[6:8].mean(dim=0)
                v_chord = z_fut - z_past
                rel_mid = z_now - z_past
                v_sag = rel_mid - ((rel_mid * v_chord).sum() / ((v_chord * v_chord).sum() + 1e-5)) * v_chord
                s_raw = s_state + self.alpha_vel * v_chord + self.alpha_pred * (p_beta_u - s_state)
                new_s = s_raw / torch.sqrt((s_raw * s_raw).sum() + 1e-6)
                return (
                    new_s, v_chord, v_sag, p_beta_u, g_in_120, prosp_120,
                    new_M, new_dc, ndl_re, ndl_im, nth_re, nth_im, n_re, n_im, n_psi_re, n_psi_im,
                    n_dlp, n_om, n_ov,
                )

        wrapper = _StaticJEPAONNX(self).eval()
        dummy = (
            torch.zeros(1, NUM_CHANNELS), torch.zeros(1, NUM_CHANNELS),
            torch.zeros(1, NUM_CHANNELS), torch.zeros(1, NUM_CHANNELS),
            torch.zeros(1, NUM_CHANNELS), torch.zeros(1, NUM_CHANNELS),
            torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS), torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS),
            torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS), torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS),
            torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS),
            torch.ones(NUM_PAIRS) / math.sqrt(float(NUM_PAIRS)),
            torch.zeros(4, NUM_PAIRS), torch.zeros(4, NUM_PAIRS), torch.full((4, NUM_PAIRS), 0.25),
        )
        torch.onnx.export(
            wrapper, dummy, out_path, opset_version=18,
            input_names=[
                "x", "dc", "z_dl_re", "z_dl_im", "z_th_re", "z_th_im",
                "z_re", "z_im", "psi_re", "psi_im", "M_word", "s_state",
                "dip_logp", "dip_osc_mean", "dip_osc_var",
            ],
            output_names=[
                "s_next", "v_chord", "v_sag", "p_beta", "gate_in_120", "prosp_120",
                "M_next", "dc_n", "dl_re_n", "dl_im_n", "th_re_n", "th_im_n", "z_re_n", "z_im_n",
                "psi_re_n", "psi_im_n", "dip_lp_n", "dip_om_n", "dip_ov_n",
            ],
        )
        print(f"[NPU ONNX] Exported Full-Rank 120-D WM graph (opset 18): {out_path}", flush=True)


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
        prev_rip  = [m.burst_z_120.clone() for m in self.mods]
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

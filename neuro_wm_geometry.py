#!/usr/bin/env python3
"""Physical 26-mm FreeEEG16-alpha2 geometry, Hodge O(120) basis, RDM bank, Notch & spherical blending."""

from __future__ import annotations
import math
import torch

NUM_CHANNELS = 16
NUM_PAIRS = (NUM_CHANNELS * (NUM_CHANNELS - 1)) // 2  # 120
NUM_PAIRS_136 = NUM_PAIRS + NUM_CHANNELS              # 136

HETERARCHY_LEVEL = {"OZ": 0, "PZ": 1, "CZ": 2, "FCZ": 2, "F3": 3, "F4": 3, "AFZ": 4, "FPZ": 5}
REGION_CLASS_NAMES = ("Oz", "Pz", "Cz", "FCz", "F3/F4", "Fpz/AFz")

FREEEEG16_COORDS_X = (
    10.14,  7.43,  2.75,  2.72, -2.72, -2.75, -7.42, -10.14,
   -10.14, -7.43, -2.75, -2.72,  2.72,  2.75,  7.43,  10.14,
)
FREEEEG16_COORDS_Y = (
    -2.72, -7.43, -4.77, -10.15, -10.14, -4.77, -7.42, -2.73,
     2.72,  7.43,  4.76,  10.14,  10.15,  4.77,  7.42,  2.71,
)
REF_16_X, REF_16_Y = 5.50, 0.0
GND_16_X, GND_16_Y = -5.49, 0.0
REF_RING_IDX = (0, 1, 14, 15)
GND_RING_IDX = (6, 7, 8, 9)

NUM_BANDS = 6
BINS_PER_GROUP = 8
NUM_CONTENT_FREQS = NUM_BANDS * BINS_PER_GROUP  # 48
G_DELTA_SLOTS = 4
L_THETA_SLOTS = 8


def quantize_q15(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(x * 32768.0), -32768.0, 32767.0) * (1.0 / 32768.0)


def build_notch_biquad_coeffs(f0_hz: float, fs: float, q: float = 12.0) -> tuple[float, float, float, float, float]:
    """Causal 2nd-order IIR notch filter (exact -inf dB null at f0_hz, unity DC gain)."""
    if f0_hz <= 0.0 or f0_hz >= 0.48 * fs:
        return 1.0, 0.0, 0.0, 0.0, 0.0
    w0 = 2.0 * math.pi * f0_hz / fs
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    inv_a0 = 1.0 / (1.0 + alpha)
    b0 = inv_a0
    b1 = -2.0 * cw * inv_a0
    b2 = inv_a0
    a1 = -2.0 * cw * inv_a0
    a2 = (1.0 - alpha) * inv_a0
    return b0, b1, b2, a1, a2


def build_resonator_coeffs(freqs: torch.Tensor, bws: torch.Tensor, fs: float, q15: bool):
    omega = 2.0 * math.pi * freqs / fs
    r_pole = torch.exp(-math.pi * bws / fs).clamp(0.50, 0.9993)
    c_rot = (r_pole * torch.cos(omega)).unsqueeze(-1)
    s_rot = (r_pole * torch.sin(omega)).unsqueeze(-1)
    g_in = (1.0 - r_pole).unsqueeze(-1)
    enbw_gain = ((1.0 - r_pole) / (1.0 + r_pole)).clamp(min=1e-5)
    if q15:
        c_rot, s_rot, g_in = quantize_q15(c_rot), quantize_q15(s_rot), quantize_q15(g_in)
    return c_rot, s_rot, g_in, enbw_gain


def build_fan2024_toroidal_rdm_bank(i_idx: torch.Tensor, j_idx: torch.Tensor):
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
    dg2, dl2 = deg_x * deg_x + deg_y * deg_y, del_x * del_x + del_y * del_y
    dot_gl = deg_x * del_x + deg_y * del_y

    def _norm(v: torch.Tensor) -> torch.Tensor:
        vc = v - v.mean()
        return vc / (torch.sqrt((vc * vc).sum()) + 1e-8)

    rdm_global = _norm(torch.sqrt(dg2.clamp(min=1e-8)))
    rdm_local = _norm(torch.sqrt(dl2.clamp(min=1e-8)))
    rdm_chain = _norm(torch.sqrt((dec_x * dec_x + dec_y * dec_y).clamp(min=1e-8)))
    rdm_orth = _norm(torch.sqrt((dg2 + dl2).clamp(min=1e-8)))

    models, lga_table, lgs_table = [], [], []
    for ang_deg in torch.linspace(0.0, 180.0, 19):
        cos_a = math.cos(math.radians(float(ang_deg)))
        for s_val in torch.linspace(0.2, 1.8, 9):
            s = float(s_val)
            d = torch.sqrt((dg2 + (s * s) * dl2 + (2.0 * s * cos_a) * dot_gl).clamp(min=1e-8))
            models.append(_norm(d))
            lga_table.append(float(ang_deg))
            lgs_table.append(s)

    return (
        torch.stack(models, dim=0).contiguous(),
        torch.tensor(lga_table, dtype=torch.float32),
        torch.tensor(lgs_table, dtype=torch.float32),
        rdm_global, rdm_local, rdm_chain, rdm_orth,
    )


def build_hodge_26mm_basis() -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Discrete Hodge Decomposition O(120): rows 0..14 Gradient, rows 15..119 Curl."""
    M = NUM_PAIRS
    cx = torch.tensor(FREEEEG16_COORDS_X, dtype=torch.float64)
    cy = torch.tensor(FREEEEG16_COORDS_Y, dtype=torch.float64)
    i_idx, j_idx = torch.triu_indices(16, 16, offset=1)

    dx, dy = cx[j_idx] - cx[i_idx], cy[j_idx] - cy[i_idx]
    ux_120 = (dx / torch.sqrt(dx * dx + dy * dy + 1e-12)).to(torch.float32)

    B1 = torch.zeros(16, M, dtype=torch.float64)
    e_ar = torch.arange(M, dtype=torch.long)
    B1[i_idx, e_ar] = -1.0
    B1[j_idx, e_ar] = 1.0

    dmat2 = (cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2
    W16 = torch.exp(-dmat2 / (2.0 * 6.5 ** 2))
    W16.fill_diagonal_(0.0)
    _, evecs_16 = torch.linalg.eigh(torch.diag(W16.sum(dim=1)) - W16)

    Q_grad, _ = torch.linalg.qr(torch.mm(B1.T, evecs_16[:, 1:16]), mode="reduced")
    P_perp = torch.eye(M, dtype=torch.float64) - torch.mm(Q_grad, Q_grad.T)
    mx, my = 0.5 * (cx[i_idx] + cx[j_idx]), 0.5 * (cy[i_idx] + cy[j_idx])
    K_edge = torch.exp(-((mx[:, None] - mx[None, :]) ** 2 + (my[:, None] - my[None, :]) ** 2) / (2.0 * 6.0 ** 2))
    K_curl = torch.mm(torch.mm(P_perp, K_edge), P_perp)
    _, evecs_c = torch.linalg.eigh(0.5 * (K_curl + K_curl.T))
    Q_curl = evecs_c[:, 15:].flip(dims=[1])

    U_120 = torch.cat([Q_grad, Q_curl], dim=1).T.to(torch.float32).contiguous()
    return U_120, (ux_120 * 0.45).contiguous()


def build_1pole_lpf_matrix(cutoff_hz: float, fs: float, N: int) -> tuple[torch.Tensor, torch.Tensor]:
    r = math.exp(-2.0 * math.pi * cutoff_hz / fs)
    n_idx = torch.arange(N, dtype=torch.float32)
    diff = n_idx[:, None] - n_idx[None, :]
    H = ((1.0 - r) * (r ** diff.clamp(min=0.0)) * (diff >= 0).to(torch.float32)).contiguous()
    A = (r ** (n_idx + 1.0)).contiguous()
    return H, A


def sblend_norm_preserving(v_emu: torch.Tensor, v_eeg: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """
    True equal-authority spherical interpolation on S^(D-1) (CUDAGraph safe):
    Normalizes BOTH v_emu and v_eeg to unit vectors BEFORE blending directions,
    so real EEG never gets drowned out by norm mismatch and keeps 100% steering
    authority at the exact target energy of v_emu!
    """
    n_emu = torch.sqrt((v_emu * v_emu).sum(dim=-1, keepdim=True) + 1e-8)
    n_eeg = torch.sqrt((v_eeg * v_eeg).sum(dim=-1, keepdim=True) + 1e-8)
    u_emu = v_emu / n_emu
    u_eeg = v_eeg / n_eeg
    u_lin = (1.0 - a) * u_emu + a * u_eeg
    u_out = u_lin * torch.rsqrt((u_lin * u_lin).sum(dim=-1, keepdim=True) + 1e-8)
    return u_out * n_emu

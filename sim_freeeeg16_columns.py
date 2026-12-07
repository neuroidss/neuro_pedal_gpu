#!/usr/bin/env python3
"""
===================================================================================
sim_freeeeg16_columns.py — Biophysical 26-mm FreeEEG16-alpha2 Forward Model & Audit
===================================================================================
Models a 2D sheet of ~400 coupled cortical columns (Hawkins TBT 2.0 / Kuramoto
cortical patch) beneath a 12-mm skull/scalp volume conductor, projected onto the
exact 16 active pogo-pins of FreeEEG16-alpha2 with local REF (+5.50, 0.0 mm)
subtraction, and audits:
1. Exact SVD effective rank & spatial resolution of the 26-mm sensor patch.
2. Discrete Hodge Decomposition (15 Gradient vs. 105 Curl/Loop modes) response to
   planar traveling waves vs. spiral cortical vortices.
3. SO(2) rotation invariance of the Beta/Gamma relative traveling-wave angle under
   an arbitrary physical rotation (+73 deg) of the 26-mm PCB on the scalp!
===================================================================================
"""

from __future__ import annotations
import math
import torch

from neuro_wm_core_universal import (
    CanonicalJEPAWMCore,
    FREEEEG16_COORDS_X,
    FREEEEG16_COORDS_Y,
    REF_16_X,
    REF_16_Y,
)
from neuro_dsp_engine import _build_hodge_26mm_basis


def build_freeeeg16_lead_field(
    grid_n: int = 20,
    patch_radius_mm: float = 16.0,
    skull_depth_mm: float = 12.0,
    rot_deg: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes exact 16 x (grid_n^2) surface-dipole Lead Field matrix L with local REF
    subtraction: V_c = Phi(r_c) - Phi(r_REF), using quasi-static radial dipole kernel
    z / (||r - r_col||^2 + z^2)^(3/2).
    """
    lin = torch.linspace(-patch_radius_mm, patch_radius_mm, grid_n, dtype=torch.float64)
    gx, gy = torch.meshgrid(lin, lin, indexing="ij")
    col_x = gx.reshape(-1)  # [N_col]
    col_y = gy.reshape(-1)  # [N_col]

    # Rotate sensor patch by rot_deg to test SO(2) invariance
    th = math.radians(rot_deg)
    ct, st = math.cos(th), math.sin(th)
    ex0 = torch.tensor(FREEEEG16_COORDS_X, dtype=torch.float64)
    ey0 = torch.tensor(FREEEEG16_COORDS_Y, dtype=torch.float64)
    ex = ex0 * ct - ey0 * st
    ey = ex0 * st + ey0 * ct
    rx = REF_16_X * ct - REF_16_Y * st
    ry = REF_16_X * st + REF_16_Y * ct

    z2 = skull_depth_mm ** 2
    d2_el = (ex[:, None] - col_x[None, :]) ** 2 + (ey[:, None] - col_y[None, :]) ** 2 + z2
    d2_ref = (rx - col_x) ** 2 + (ry - col_y) ** 2 + z2

    # Local-referenced Lead Field [16, N_col]
    L_el = skull_depth_mm * torch.pow(d2_el, -1.5)
    L_ref = skull_depth_mm * torch.pow(d2_ref, -1.5)
    L_16xN = L_el - L_ref[None, :]
    # Normalize gain so 1 uV column sheet yields realistic ~30 uV scalp EEG
    L_16xN = L_16xN * (30.0 / (L_16xN.abs().sum(dim=1).mean() + 1e-12))
    return L_16xN.to(torch.float32), col_x.to(torch.float32), col_y.to(torch.float32)


def simulate_cortical_sheet_eeg(
    L_16xN: torch.Tensor,
    col_x: torch.Tensor,
    col_y: torch.Tensor,
    mode: str = "planar",
    n_samples: int = 750,
    fs: float = 250.0,
) -> torch.Tensor:
    """
    Generates 3 seconds of 400-column cortical sheet activity projected through L_16xN:
    - mode='planar': Counter-propagating Beta (20 Hz, -x) and Fast-Gamma (72 Hz, +x)
      planar traveling waves (Luo & Ester, 2025; Hawkins TBT 2.0).
    - mode='spiral': Rotating spiral vortex in Gamma around the disk center (0, 0).
    """
    t = torch.arange(n_samples, dtype=torch.float32) / fs  # [T]
    ang = torch.atan2(col_y, col_x)                        # [N_col]
    rad = torch.sqrt(col_x * col_x + col_y * col_y + 1e-4) # [N_col]

    # Shared slow Delta (2.1 Hz) & Theta (5.4 Hz) carriers
    dl = 0.8 * torch.sin(2.0 * math.pi * 2.1 * t[:, None] + 0.04 * col_x[None, :])
    th = 0.7 * torch.sin(2.0 * math.pi * 5.4 * t[:, None] + 0.05 * col_y[None, :])

    if mode == "planar":
        # Top-down Beta traveling in -x, Bottom-up Fast-Gamma traveling in +x (anti-parallel -> cos_bg ~ -1)
        beta = 1.0 * torch.sin(2.0 * math.pi * 20.0 * t[:, None] - 0.16 * col_x[None, :])
        gam  = 1.2 * torch.sin(2.0 * math.pi * 72.0 * t[:, None] + 0.18 * col_x[None, :])
    else:
        # Spiral vortex wave in Gamma (phase winds 2*pi around the disk!) + radial Beta
        beta = 1.0 * torch.sin(2.0 * math.pi * 20.0 * t[:, None] - 0.12 * rad[None, :])
        gam  = 1.2 * torch.sin(2.0 * math.pi * 72.0 * t[:, None] + ang[None, :] + 0.08 * rad[None, :])

    sheet_TxN = dl + th + beta + gam
    eeg_Tx16 = torch.mm(sheet_TxN, L_16xN.T)
    # Add realistic pink/white sensor noise (1.5 uV)
    eeg_Tx16 = eeg_Tx16 + torch.randn_like(eeg_Tx16) * 1.5
    return eeg_Tx16


def main():
    torch.manual_seed(42)
    L0, col_x, col_y = build_freeeeg16_lead_field(skull_depth_mm=12.0, rot_deg=0.0)
    L73, _, _ = build_freeeeg16_lead_field(skull_depth_mm=12.0, rot_deg=73.0)

    # 1. Exact SVD Effective Spatial Rank of the 26-mm FreeEEG16-alpha2 patch
    s_vals = torch.linalg.svdvals(L0)
    var_frac = (s_vals ** 2) / (s_vals ** 2).sum()
    cum_var = torch.cumsum(var_frac, dim=0)
    eff_rank_99 = int((cum_var < 0.99).sum().item()) + 1
    eff_rank_999 = int((cum_var < 0.999).sum().item()) + 1

    print("=" * 84)
    print("1. BIOPHYSICAL SVD RANK OF 26-MM FreeEEG16-alpha2 (16 pins + local REF, z=12 mm)")
    print(f"   Singular values (top 10): {[round(v, 3) for v in s_vals[:10].tolist()]}")
    print(f"   Modes capturing 99.0% of variance: {eff_rank_99} / 16  |  99.9%: {eff_rank_999} / 16")
    print("=" * 84)

    U_hodge, _ = _build_hodge_26mm_basis()
    U_grad = U_hodge[0:15]    # 15 exact gradient modes
    U_curl = U_hodge[15:120]  # 105 co-exact curl/spiral modes

    for label, L_mat, mode in [
        ("Planar Wave (0 deg PCB)",  L0,  "planar"),
        ("Planar Wave (+73 deg PCB)", L73, "planar"),
        ("Spiral Vortex (0 deg PCB)", L0,  "spiral"),
    ]:
        core = CanonicalJEPAWMCore(eeg_fs=250.0, device="cpu")
        eeg = simulate_cortical_sheet_eeg(L_mat, col_x, col_y, mode=mode, n_samples=750)
        for n in range(eeg.shape[0]):
            core.step_single_gpu(eeg[n])

        c_gam = core.C_bands_6x120[4]  # Fast Gamma 120-dipole ciPLV
        e_grad = float((torch.mv(U_grad, c_gam) ** 2).sum().item())
        e_curl = float((torch.mv(U_curl, c_gam) ** 2).sum().item())
        grad_ratio = e_grad / (e_grad + e_curl + 1e-8)
        curl_ratio = e_curl / (e_grad + e_curl + 1e-8)
        print(
            f"2. [{label:26s}] "
            f"cos(W_beta, W_gamma)={core.wave_rel_cos_bg.item():+.3f} | "
            f"Hodge Grad={grad_ratio*100:5.1f}%  Curl/Loop={curl_ratio*100:5.1f}% | "
            f"Gamma Curl={core.wave_curl_6[4].item():+.4f}"
        )
    print("=" * 84)


if __name__ == "__main__":
    main()

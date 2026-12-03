#!/usr/bin/env python3
"""
===================================================================================
neuro_style_priors.py — 7-Octave Modal Matrices & 32-Step Rhythmic Style Priors
===================================================================================
Stable helper module: precomputes exact closed-form block-Toeplitz 7-octave modal
resonator matrices (50 Hz .. 6400 Hz) and 32-step (G=4 beats x L=8 substeps)
metric priors for style-assisted brain pattern synthesis.
===================================================================================
"""

from __future__ import annotations
import math
import torch

from neuro_wm_core_universal import NUM_PAIRS


def build_7octave_modal_matrices(audio_fs: int, block_size: int) -> dict[str, torch.Tensor]:
    """
    Precomputes exact closed-form block-Toeplitz IIR matrices for M=120 modes
    across 7 octaves (50 Hz .. 6400 Hz -> 17.143 bins/octave, 10 bins = 5th).
    """
    N = int(block_size)
    M = int(NUM_PAIRS)
    freqs = 50.0 * (2.0 ** (torch.arange(M, dtype=torch.float32) * (7.0 / float(M))))
    bw_hz = freqs * 0.038 + 4.5
    r_m = torch.exp(-math.pi * bw_hz / float(audio_fs)).clamp(0.50, 0.9993)
    w_m = 2.0 * math.pi * freqs / float(audio_fs)
    g_in = (1.0 - r_m) * 0.72

    n_idx = torch.arange(N, dtype=torch.float32)
    diff = n_idx[:, None] - n_idx[None, :]
    mask = (diff >= 0).to(torch.float32)
    d_pos = diff.clamp(min=0.0)

    pow_r = (r_m[:, None, None] ** d_pos[None, :, :]) * mask[None, :, :]
    ang = w_m[:, None, None] * d_pos[None, :, :]
    L_re = (pow_r * torch.cos(ang) * g_in[:, None, None]).reshape(M * N, N).contiguous()
    L_im = (pow_r * torch.sin(ang) * g_in[:, None, None]).reshape(M * N, N).contiguous()

    n_p1 = torch.arange(1, N + 1, dtype=torch.float32)
    a_pow = r_m[:, None] ** n_p1[None, :]
    a_ang = w_m[:, None] * n_p1[None, :]
    A_re = (a_pow * torch.cos(a_ang)).contiguous()
    A_im = (a_pow * torch.sin(a_ang)).contiguous()

    return {
        "freqs_120": freqs,
        "w_modes_120": w_m,
        "L_re": L_re,
        "L_im": L_im,
        "A_re": A_re,
        "A_im": A_im,
    }


def make_style_priors_flat32(style: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns flattened 32-step (G=4 beats x L=8 substeps) rhythmic priors:
    (prior_kick_32, prior_bass_32, prior_snare_32), 100% compatible with 1D index_select.
    """
    st = style.lower()
    k = torch.zeros(4, 8, dtype=torch.float32)
    b = torch.zeros(4, 8, dtype=torch.float32)
    s = torch.zeros(4, 8, dtype=torch.float32)

    if st in ("psytrance", "forest", "goa"):
        k[:, 0] = 1.0                                    # 4-on-the-floor kick anchor
        b[:, 2] = 0.95; b[:, 4] = 0.90; b[:, 6] = 1.00   # K - B - B - B 16th rolling bass
        if st == "forest":
            b[1, 7] = 0.65; b[3, 5] = 0.75; b[3, 7] = 0.80  # Forest 32nd-note organic gallops
        elif st == "goa":
            b[:, 3] = 0.60; b[:, 7] = 0.70                  # Goa 32nd-note arpeggio bounce
        s[1, 0] = 0.65; s[3, 0] = 0.80
    elif st == "techno":
        k[:, 0] = 1.0; k[3, 6] = 0.45
        b[:, 2] = 0.75; b[:, 4] = 1.00; b[:, 6] = 0.75
        s[1, 0] = 0.85; s[3, 0] = 0.90; s[:, 4] = 0.50
    elif st == "breakbeat":
        k[0, 0] = 1.0; k[1, 5] = 0.90; k[2, 2] = 0.85; k[3, 6] = 0.65
        b[0, 3] = 0.95; b[1, 2] = 0.85; b[2, 5] = 1.00; b[3, 3] = 0.90
        s[1, 0] = 1.00; s[3, 0] = 1.00; s[2, 7] = 0.65
    elif st == "idm":
        k[0, 0] = 1.0; k[1, 3] = 0.85; k[2, 6] = 0.90; k[3, 1] = 0.75
        b[0, 2] = 0.85; b[0, 5] = 0.90; b[1, 7] = 1.00; b[2, 3] = 0.85; b[3, 5] = 0.95
        s[1, 0] = 0.90; s[2, 4] = 0.80; s[3, 2] = 0.95
    else:  # "freeform" — minimal anchor, 100% brain-sculpted bar
        k[0, 0] = 0.45
        b[:, 4] = 0.35

    return k.reshape(32).contiguous(), b.reshape(32).contiguous(), s.reshape(32).contiguous()

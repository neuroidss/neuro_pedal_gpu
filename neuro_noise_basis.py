#!/usr/bin/env python3
"""32-Band Orthonormal Spectral Noise Basis & Spherical Stochasticity-to-WM Replacer (100% GPU)."""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_geometry import NUM_PAIRS, sblend_norm_preserving

NOISE_RING_LEN = 16384  # 341 ms seamless periodic FFT ring at 48 kHz (0 loop clicks!)
NUM_NOISE_BANDS = 32    # 32 disjoint log-spaced spectral noise strips (2.4..16.5 kHz)
RNG_TABLE_LEN = 4096


class SpectralStochasticBasisGPU(nn.Module):
    """
    Replaces 100% of PRNG stochasticity (hi-hat/riser broadband texture, Gumbel note
    improvisation, analog micro-drift & psy-zap grain) gradiently with whitened 120-D
    Working Memory embeddings via norm-preserving spherical blending!
    - stochastic = 1.0 -> 100% studio PRNG Gaussian/Gumbel stochasticity
    - stochastic = 0.0 -> 0% PRNG anywhere; 100% deterministic 120-D Working Memory!
    """

    def __init__(self, U_120x120: torch.Tensor, audio_fs: int = 48000, block_size: int = 64, device=None):
        super().__init__()
        self.device = device or U_120x120.device
        self.audio_fs = int(audio_fs)
        self.block_size = int(block_size)

        # 1. Build 32 strictly disjoint, mathematically orthogonal spectral noise strips (2.4..16.5 kHz)
        gen = torch.Generator().manual_seed(909303)
        raw = torch.randn(NUM_NOISE_BANDS, NOISE_RING_LEN, generator=gen, dtype=torch.float32)
        X = torch.fft.rfft(raw, dim=-1)
        freqs = torch.fft.rfftfreq(NOISE_RING_LEN, d=1.0 / float(self.audio_fs))
        f_hi = min(16500.0, float(self.audio_fs) * 0.45)
        edges = torch.logspace(math.log10(2400.0), math.log10(f_hi), NUM_NOISE_BANDS + 1)
        for b in range(NUM_NOISE_BANDS):
            mask = ((freqs >= edges[b]) & (freqs < edges[b + 1])).to(torch.float32)
            X[b] = X[b] * mask
        bands = torch.fft.irfft(X, n=NOISE_RING_LEN, dim=-1)
        bands = bands / (bands.std(dim=-1, keepdim=True) + 1e-6) * 0.38
        self.register_buffer("noise_bands_32xL", bands.to(self.device).contiguous())

        # 2. Orthonormal 120-D -> 32-D projection from Hodge Curl + Gamma/Ripple space
        # Rows 15..110 (32 evenly spaced orthogonal Hodge Curl/Ripple modes -> 32 spectral strips!)
        idx_32 = torch.linspace(15, 118, NUM_NOISE_BANDS).round().to(torch.long)
        P_32x120 = U_120x120.index_select(0, idx_32.to(U_120x120.device)).contiguous()
        self.register_buffer("P_32x120", P_32x120)

        # Orthonormal stereo L/R sign pattern across the 32 strips (wide studio hats & risers!)
        pan_32 = torch.linspace(-0.75, 0.75, NUM_NOISE_BANDS, device=self.device) * ((-1.0) ** torch.arange(NUM_NOISE_BANDS, device=self.device))
        self.register_buffer("strip_pan_32", pan_32)

        # 3. Deterministic CUDAGraph-safe PRNG tables (used ONLY when stochastic > 0.0!)
        gen_r = torch.Generator().manual_seed(138138)
        g32 = torch.randn(RNG_TABLE_LEN, NUM_NOISE_BANDS, generator=gen_r, dtype=torch.float32)
        g32 = g32 * torch.rsqrt((g32 * g32).sum(dim=-1, keepdim=True) + 1e-8)
        u8 = torch.empty(RNG_TABLE_LEN, 8, dtype=torch.float32).uniform_(1e-5, 1.0 - 1e-5, generator=gen_r)
        gumbel_8 = -torch.log(-torch.log(u8))
        gumbel_8 = (gumbel_8 - gumbel_8.mean(dim=-1, keepdim=True)) / (gumbel_8.std(dim=-1, keepdim=True) + 1e-6)
        drift_8 = torch.randn(RNG_TABLE_LEN, 8, generator=gen_r, dtype=torch.float32)

        self.register_buffer("prng_spec_32", g32.to(self.device).contiguous())
        self.register_buffer("prng_gumbel_8", gumbel_8.to(self.device).contiguous())
        self.register_buffer("prng_drift_8", drift_8.to(self.device).contiguous())

        self.register_buffer("noise_ptr", torch.zeros((), dtype=torch.long, device=self.device))
        self.register_buffer("rng_step_ptr", torch.zeros((), dtype=torch.long, device=self.device))
        self.register_buffer("t_idx_0_N", torch.arange(self.block_size, dtype=torch.long, device=self.device))
        self.register_buffer("smooth_prng_drift_8", torch.zeros(8, device=self.device))
        self.register_buffer("smooth_spec_w_32", torch.full((NUM_NOISE_BANDS,), 1.0 / math.sqrt(NUM_NOISE_BANDS), device=self.device))
        self.to(self.device)

    @torch.no_grad()
    def sample_step_and_synthesize_noise_gpu(
        self,
        wm_highfreq_120: torch.Tensor,
        wm_syll_g8: torch.Tensor,
        wm_curl_s8: torch.Tensor,
        is_new_step: torch.Tensor,
        stochastic_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          - noise_L_N, noise_R_N: [N] stereo silky 2.4..16.5 kHz broadband texture
            (100% PRNG noise at stochastic=1.0 <-> 100% deterministic 120-D WM at stochastic=0.0!)
          - note_drive_8: [8] blended Gumbel vs WM note-selection vector
          - micro_drift_8: [8] blended analog micro-drift vs WM Curl modulation
        """
        s = stochastic_t.clamp(0.0, 1.0)
        # Advance PRNG table index cleanly on 16th-note step boundaries
        self.rng_step_ptr.copy_((self.rng_step_ptr + is_new_step.to(torch.long)).remainder(RNG_TABLE_LEN))
        idx_1 = self.rng_step_ptr.view(1)

        # A. 32-Band Spectral Noise Weights: Whitened 120-D WM (s=0) <-> Unit Gaussian (s=1)
        wm_32 = torch.mv(self.P_32x120, wm_highfreq_120)
        wm_32 = wm_32 - wm_32.mean() * 0.5
        wm_32_u = wm_32 * torch.rsqrt((wm_32 * wm_32).sum() + 1e-8)
        prng_32_u = self.prng_spec_32.index_select(0, idx_1).squeeze(0)
        # Norm-preserving spherical blend -> ALWAYS exact unit energy across 32 bands!
        w_32_targ = sblend_norm_preserving(wm_32_u, prng_32_u, s)
        self.smooth_spec_w_32.lerp_(w_32_targ, 0.20)

        # Pull N samples from the 32 disjoint spectral strips & mix to Stereo L/R!
        n_idx = (self.noise_ptr + self.t_idx_0_N).remainder(NOISE_RING_LEN)
        self.noise_ptr.copy_((self.noise_ptr + self.block_size).remainder(NOISE_RING_LEN))
        slice_32xN = self.noise_bands_32xL.index_select(1, n_idx)  # [32, N]

        w_l = self.smooth_spec_w_32 * (0.5 * (1.0 - self.strip_pan_32))
        w_r = self.smooth_spec_w_32 * (0.5 * (1.0 + self.strip_pan_32))
        noise_L_N = torch.mv(slice_32xN.T, w_l) * 2.2
        noise_R_N = torch.mv(slice_32xN.T, w_r) * 2.2

        # B. 8-Degree Note Improvisation Carrier: Deterministic WM (s=0) <-> Gumbel PRNG (s=1)
        wm_g8_n = (wm_syll_g8 - wm_syll_g8.mean()) / (wm_syll_g8.std(unbiased=False) + 1e-5)
        gumb_8 = self.prng_gumbel_8.index_select(0, idx_1).squeeze(0)
        note_drive_8 = sblend_norm_preserving(wm_g8_n, gumb_8, s)

        # C. 8-Channel Smooth Analog Micro-Drift: WM Curl (s=0) <-> Smooth OU PRNG (s=1)
        self.smooth_prng_drift_8.lerp_(self.prng_drift_8.index_select(0, idx_1).squeeze(0), 0.015)
        wm_c8_n = wm_curl_s8 / (torch.sqrt((wm_curl_s8 * wm_curl_s8).mean() + 1e-6) + 1e-4)
        micro_drift_8 = sblend_norm_preserving(wm_c8_n, self.smooth_prng_drift_8, s)

        return noise_L_N, noise_R_N, note_drive_8, micro_drift_8

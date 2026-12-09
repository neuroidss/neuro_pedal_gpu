#!/usr/bin/env python3
"""Continuous 64-Slot Pure-Phase FIFO Working Memory Stream Navigator (100% Symmetric with Human EEG)."""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_geometry import NUM_PAIRS, NUM_SLOTS

FEIGEN_DELTA = 4.669201609
FEIGEN_ALPHA = 2.502907875
TWO_PI = 2.0 * math.pi


class PsytranceHeterarchyWorld(nn.Module):
    def __init__(self, U_120x120: torch.Tensor, audio_fs: int = 48000, block_size: int = 64, bpm: float = 138.0, device=None):
        super().__init__()
        self.device = device or U_120x120.device
        self.dt_block = float(block_size) / float(audio_fs)
        self.register_buffer("dl_hz", torch.tensor(float(bpm) / 60.0, device=self.device))
        self.register_buffer("bar_phase_4", torch.tensor(0.0, device=self.device))
        self.to(self.device)

    @torch.no_grad()
    def step_block_gpu(self, dl_hz_cur: torch.Tensor) -> torch.Tensor:
        self.bar_phase_4.add_(dl_hz_cur * self.dt_block).remainder_(4.0)
        return self.bar_phase_4


class BlindHeterarchySolver(nn.Module):
    """
    Single Continuous 64-Slot FIFO Working Memory Stream (32 slots/sec = 2.0s full-bar river).
    Combines multi-scale orthogonal Hodge modes (from 48s macro to 0.25s micro) into ONE pure-phase
    vector u_now_120 flowing continuously from slot 63 -> slot 0 — IDENTICAL geometry to CanonicalJEPAWMCore!
    """

    def __init__(self, U_120x120: torch.Tensor, sim_capacity: float = 0.70, audio_fs: int = 48000, block_size: int = 64, device=None):
        super().__init__()
        self.device = device or U_120x120.device
        self.dt_block = float(block_size) / float(audio_fs)
        self.register_buffer("U_120x120", U_120x120.to(device=self.device, dtype=torch.float32))
        self.register_buffer("sim_capacity_gpu", torch.tensor(float(max(0.05, min(1.0, sim_capacity))), device=self.device))

        # 12 Multiscale Frequencies (naturally separated by the 4 Haar temporal horizons h0..h3!):
        # Slow (48s..19s) -> h0 (Macro/Style/Breakdown/Bass)
        # Mid  (14s..4s)  -> h1 (Key/Scale/Density)
        # Fast (2.2s..0.7s) -> h2 (303 Acid Motif/Cutoff)
        # Micro (0.45s..0.18s) -> h3 (Forest Call-Response/Formant/Dub)
        self.register_buffer("freqs_12", torch.tensor([
            1.0 / 48.0, 1.0 / 28.0, 1.0 / 22.0,
            1.0 / 12.0, 1.0 / 7.50, 1.0 / 4.20,
            1.0 / 1.90, 1.0 / 1.15, 1.0 / 0.72,
            1.0 / 0.43, 1.0 / 0.29, 1.0 / 0.19,
        ], dtype=torch.float32, device=self.device))
        self.register_buffer("phases_12", torch.tensor([
            0.4, 1.8, 0.2, 0.0, 0.5, 1.2, 0.0, 1.1, 0.7, 2.0, 0.3, 1.5
        ], dtype=torch.float32, device=self.device))

        self.register_buffer("B_12x120", self.U_120x120[0:12].clone().contiguous())
        self.register_buffer("M_word_64x120", torch.zeros(NUM_SLOTS, NUM_PAIRS, device=self.device))
        self.register_buffer("fifo_acc", torch.tensor(0.0, device=self.device))
        self.register_buffer("prev_u_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("fast_burst_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("s_state_120", torch.ones(NUM_PAIRS, device=self.device) / math.sqrt(float(NUM_PAIRS)))
        self.register_buffer("r_wm_sim", torch.tensor(2.5, device=self.device))
        self.to(self.device)

    @torch.no_grad()
    def step_blind_gpu(self, _unused_s_in: torch.Tensor | None = None) -> torch.Tensor:
        cap = self.sim_capacity_gpu.clamp(0.05, 1.0)
        speed = 0.25 + 0.95 * cap
        self.phases_12.add_(self.freqs_12 * (TWO_PI * self.dt_block * speed)).remainder_(TWO_PI)

        w12 = torch.stack([
            torch.ones((), device=self.device),
            ((cap - 0.10) * 1.4).clamp(0.15, 1.0),
            ((cap - 0.25) * 1.5).clamp(0.10, 1.0),
            ((cap - 0.10) * 1.4).clamp(0.20, 1.0),
            ((cap - 0.20) * 1.5).clamp(0.15, 1.0),
            ((cap - 0.30) * 1.6).clamp(0.10, 1.0),
            torch.ones((), device=self.device),
            ((cap - 0.15) * 1.4).clamp(0.20, 1.0),
            ((cap - 0.30) * 1.6).clamp(0.10, 1.0),
            ((cap - 0.20) * 1.5).clamp(0.15, 1.0),
            ((cap - 0.35) * 1.6).clamp(0.10, 1.0),
            ((cap - 0.45) * 1.8).clamp(0.05, 1.0),
        ])
        vals_12 = torch.sin(self.phases_12 + 0.45 * cap * torch.sin(torch.roll(self.phases_12, 3, dims=0) * 1.618)) * w12
        u_raw = torch.mv(self.B_12x120.T, vals_12)
        u_now = u_raw * torch.rsqrt((u_raw * u_raw).sum() + 1e-6)

        self.fast_burst_120.copy_(u_now - self.prev_u_120)
        self.prev_u_120.copy_(u_now)

        # Exact same crisp 32-slots/sec continuous FIFO river as CanonicalJEPAWMCore!
        self.fifo_acc.add_(32.0 * self.dt_block)
        do_shift = (self.fifo_acc >= 1.0).to(torch.float32)
        self.fifo_acc.sub_(do_shift)
        rolled = torch.roll(self.M_word_64x120, shifts=-1, dims=0)
        self.M_word_64x120[:-1].copy_(torch.where(do_shift > 0.5, rolled[:-1], self.M_word_64x120[:-1]))
        self.M_word_64x120[-1].lerp_(u_now, 0.35 + 0.65 * do_shift)

        sn = self.s_state_120 + 0.25 * (self.M_word_64x120[-1] - self.M_word_64x120[0]) + 0.08 * (u_now - self.s_state_120)
        self.s_state_120.copy_(sn * torch.rsqrt((sn * sn).sum() + 1e-6))

        self.r_wm_sim.lerp_(0.8 + 7.5 * cap * cap, 0.06)
        return self.M_word_64x120

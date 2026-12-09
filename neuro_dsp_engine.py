#!/usr/bin/env python3
"""Cohesive Multi-Style Psytrance Pure-Phase WM Engine (Zero QR Freeze, 100% Human<->Sim Symmetry, CUDAGraph-Safe)."""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_core_universal import CanonicalJEPAWMCore
from neuro_wm_geometry import (
    G_DELTA_SLOTS,
    L_THETA_SLOTS,
    NUM_CHANNELS,
    NUM_PAIRS,
    NUM_SLOTS,
    build_1pole_lpf_matrix,
    build_hodge_26mm_basis,
    sblend_norm_preserving,
)
from neuro_style_priors import build_7octave_modal_matrices
from neuro_wm_emulator import PsytranceHeterarchyWorld, BlindHeterarchySolver
from neuro_noise_basis import SpectralStochasticBasisGPU

NUM_TELEMETRY = 64
TWO_PI = 2.0 * math.pi
DELAY_BUF_LEN = 65536
_build_hodge_26mm_basis = build_hodge_26mm_basis


class GPUCoherentNeuroPedal(nn.Module):
    """
    Holistic Multi-Style Psytrance Engine steered 100% by Pure-Phase [4x16x120] WM Embeddings:
    - ZERO artificial audio ugliness / detuning: cognitive narrowness = minimal repetitive groove;
      expansive WM = full-spectrum Psytrance morphing (Psybient <-> Prog <-> Goa <-> Forest <-> Hi-Tech).
    - ZERO cuSOLVER/QR calls inside CUDAGraph (Newton-Schulz matmul -> <1s instant startup!).
    - 100% Equal Authority: Brain & Simulator pass through the exact same 12-D Intrinsic Manifold decoder!
    """

    def __init__(
        self,
        audio_fs: int = 48000,
        block_size: int = 64,
        mode: str = "psytrance",
        eeg_mix: float = 0.0,
        sim_capacity: float = 0.70,
        auto_complexity: bool = True,
        c_floor: float = 1.5,
        stochastic: float = 0.25,
        emu_bpm: float = 138.0,
        wet_mix: float = 0.80,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.audio_fs = int(audio_fs)
        self.block_size = int(block_size)
        self.mode = str(mode).lower()

        N, M = self.block_size, NUM_PAIRS
        for k_name, t_val in build_7octave_modal_matrices(self.audio_fs, N).items():
            self.register_buffer(k_name, t_val)

        U_120, _ = build_hodge_26mm_basis()
        self.register_buffer("U_120x120", U_120)

        self.world = PsytranceHeterarchyWorld(U_120, audio_fs=self.audio_fs, block_size=N, bpm=emu_bpm, device=self.device)
        self.solver = BlindHeterarchySolver(U_120, sim_capacity=sim_capacity, audio_fs=self.audio_fs, block_size=N, device=self.device)
        self.stoch_basis = SpectralStochasticBasisGPU(U_120, audio_fs=self.audio_fs, block_size=N, device=self.device)

        # Live GPU control buffers (100% CUDAGraph-safe!)
        self.register_buffer("eeg_mix_gpu", torch.tensor(float(max(0.0, min(1.0, eeg_mix)))))
        self.register_buffer("stochastic_gpu", torch.tensor(float(max(0.0, min(1.0, stochastic)))))
        self.register_buffer("wet_mix_gpu", torch.tensor(float(max(0.0, min(1.0, wet_mix)))))
        self.register_buffer("auto_complexity_gpu", torch.tensor(1.0 if auto_complexity else 0.0))
        self.register_buffer("c_floor_gpu", torch.tensor(float(max(0.4, min(12.0, c_floor)))))

        # Cognitive Breadth & Complexity Telemetry (purely observational, NEVER handicaps the user!)
        self.register_buffer("complexity_c", torch.tensor(float(max(0.4, c_floor))))
        self.register_buffer("r_wm_active", torch.tensor(2.0))
        self.register_buffer("distortion_eps", torch.tensor(0.0))
        self.register_buffer("cka_fidelity", torch.tensor(0.8))
        self.register_buffer("burst_artic", torch.tensor(0.0))

        # Shared [4 x 16 x 120] Pure-Phase Agent Tensor + Fast Newton-Schulz Intrinsic Aligner (4 x 3 = 12 axes!)
        self.register_buffer("M_agent_64x120", torch.zeros(NUM_SLOTS, M))
        self.register_buffer("fast_burst_120", torch.zeros(M))
        self.register_buffer("wm_hf_120", torch.zeros(M))
        self.register_buffer("aud_s_state", torch.ones(M) / math.sqrt(float(M)))

        # 4 independent 3x120 orthonormal projectors (one per stream g=0..3) -> 12 intrinsic coordinates z_12!
        self.register_buffer("W_4x3x120", U_120[0:12].clone().view(4, 3, M).contiguous())
        self.register_buffer("z_12", torch.zeros(12))
        self.register_buffer("z_var_12", torch.full((12,), 0.15))

        # 5 Authentic Psytrance Scales (semitones -> frequency ratios, 8 degrees each)
        def _ratios(semis):
            return [2.0 ** (s / 12.0) for s in semis]
        scales_5x8 = torch.tensor([
            _ratios([0, 1, 4, 5, 7, 8, 10, 12]),   # 0: Phrygian Dominant / Hijaz (Classic Goa & Full-On!)
            _ratios([0, 1, 3, 5, 7, 8, 10, 12]),   # 1: Phrygian Dark (Forest & DarkPsy!)
            _ratios([0, 2, 3, 6, 7, 8, 11, 12]),   # 2: Hungarian Minor (Mystical Psychedelic!)
            _ratios([0, 2, 3, 7, 8, 10, 12, 14]),  # 3: Hirajoshi / Minor (Psybient & Progressive!)
            _ratios([0, 2, 3, 5, 7, 9, 10, 12]),   # 4: Dorian (Driving Hypnotic Groove!)
        ], dtype=torch.float32)
        self.register_buffer("scales_5x8", scales_5x8)
        self.register_buffer("roots_5", torch.tensor([46.249, 48.999, 51.913, 55.000, 61.735]))  # F#1, G1, G#1, A1, B1

        # 4 Authentic Psytrance 16-step Bass Accent Grids (4 beats x 4 sixteenths)
        self.register_buffer("bass_grids_4x16", torch.tensor([
            [0.0, 0.95, 0.90, 1.00,  0.0, 0.95, 0.90, 1.00,  0.0, 0.95, 0.90, 1.00,  0.0, 0.95, 0.90, 1.00],  # 0: Rolling 16th (Full-On/Goa)
            [0.0, 0.00, 1.00, 0.00,  0.0, 0.00, 1.00, 0.65,  0.0, 0.00, 1.00, 0.00,  0.0, 0.70, 1.00, 0.00],  # 1: Offbeat (Progressive)
            [0.0, 0.95, 0.85, 0.00,  0.0, 0.95, 0.85, 0.95,  0.0, 0.95, 0.85, 0.00,  0.0, 0.95, 0.85, 0.95],  # 2: Gallop / Tribal (Forest)
            [0.0, 0.95, 0.00, 0.95,  0.0, 0.00, 0.95, 0.95,  0.0, 0.95, 0.00, 0.95,  0.0, 0.95, 0.95, 0.00],  # 3: Syncopated Dark / Hi-Tech
        ], dtype=torch.float32))

        # Harmonics
        harm_12, harm_8 = torch.arange(1, 13, dtype=torch.float32), torch.arange(1, 9, dtype=torch.float32)
        self.register_buffer("harm_12", harm_12)
        self.register_buffer("saw_amp_12", ((-1.0) ** torch.arange(12, dtype=torch.float32)) / harm_12)
        self.register_buffer("harm_8", harm_8)
        self.register_buffer("saw_amp_8", ((-1.0) ** torch.arange(8, dtype=torch.float32)) / harm_8)

        # Unified Musical Clock & State (ALL steered by WM!)
        self.register_buffer("aud_dl_bar_4", torch.tensor(0.0))
        self.register_buffer("smooth_dl_hz", torch.tensor(float(emu_bpm) / 60.0))
        self.register_buffer("f_root_smooth", torch.tensor(55.0))
        self.register_buffer("scale_idx_gpu", torch.tensor(0, dtype=torch.long))
        self.register_buffer("bass_pat_gpu", torch.tensor(0, dtype=torch.long))
        self.register_buffer("breakdown_smooth", torch.tensor(0.0))
        self.register_buffer("prev_step_16", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("prev_bar_0", torch.tensor(-1, dtype=torch.long))

        # Latched Step-Quantized In-Key Voice Parameters (100% harmonic glue!)
        self.register_buffer("v1_latched_hz", torch.tensor(220.0))
        self.register_buffer("v1_freq", torch.tensor(220.0))
        self.register_buffer("v1_gate", torch.tensor(0.0))
        self.register_buffer("v1_phase", torch.tensor(0.0))
        self.register_buffer("v1_mod_ph", torch.tensor(0.0))
        self.register_buffer("v1_cutoff", torch.tensor(1200.0))
        self.register_buffer("v1_formant_f2", torch.tensor(1600.0))

        self.register_buffer("v2_latched_hz", torch.tensor(330.0))
        self.register_buffer("v2_freq", torch.tensor(330.0))
        self.register_buffer("v2_gate", torch.tensor(0.0))
        self.register_buffer("v2_phase", torch.tensor(0.0))
        self.register_buffer("v2_mod_ph", torch.tensor(0.0))
        self.register_buffer("v2_wake", torch.tensor(0.5))

        # Lush Sidechained Psy-Pad (3-voice chord locked to root + scale!)
        self.register_buffer("pad_phases_3", torch.zeros(3))
        self.register_buffer("pad_det_phases_3", torch.zeros(3))
        self.register_buffer("v3_wake", torch.tensor(0.5))

        # Tempo-Synced Dotted-8th Stereo Dub Delay (380 Hz HPF -> Studio Glue!)
        self.register_buffer("delay_buf_2xL", torch.zeros(2, DELAY_BUF_LEN))
        self.register_buffer("delay_ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("delay_hp_lp_2", torch.zeros(2))

        # Accompaniment + Master HPF
        self.register_buffer("state_re", torch.zeros(M))
        self.register_buffer("state_im", torch.zeros(M))
        self.register_buffer("g_energy_ema", torch.tensor(0.01))
        self.register_buffer("g_onset_env", torch.tensor(0.0))
        H_185, A_185 = build_1pole_lpf_matrix(185.0, float(self.audio_fs), N)
        self.register_buffer("H_lp185_NxN", H_185)
        self.register_buffer("A_lp185_N", A_185)
        self.register_buffer("high_hpf_lp_2", torch.zeros(2))
        self.register_buffer("high_rms_ema", torch.tensor(0.20))

        self.register_buffer("t_idx_0_N", torch.arange(N, dtype=torch.float32))
        self.register_buffer("t_idx_1_N", torch.arange(1, N + 1, dtype=torch.float32))
        self.register_buffer("t_idx_0_N_long", torch.arange(N, dtype=torch.long))
        self.register_buffer("pluck_counter_gpu", torch.zeros(1))
        self.register_buffer("static_x_aud", torch.zeros(N, dtype=torch.float32))
        self.register_buffer("static_out_stereo", torch.zeros((N, 2), dtype=torch.float32))
        self.register_buffer("static_stats_64", torch.zeros(NUM_TELEMETRY, dtype=torch.float32))
        self.register_buffer("static_ch_rms_16", torch.zeros(NUM_CHANNELS, dtype=torch.float32))

        use_pin = (self.device.type == "cuda")
        self.host_in_pin = torch.zeros(N, dtype=torch.float32, pin_memory=use_pin)
        self.host_out_pin = torch.zeros((N, 2), dtype=torch.float32, pin_memory=use_pin)
        self.host_stats_pin = torch.zeros(NUM_TELEMETRY, dtype=torch.float32, pin_memory=use_pin)
        self.host_ch_rms_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=use_pin)
        self.to(self.device)

    @torch.no_grad()
    def _update_intrinsic_manifold_fast_gpu(self, streams_4x120: torch.Tensor, quality: torch.Tensor):
        """Zero-cuSOLVER Oja + 1-step Newton-Schulz orthonormalization (instant startup, 5 us!)."""
        lr = 0.005 * quality.clamp(0.1, 1.0)
        # y: [4, 3] = bmm(W[4,3,120], s[4,120,1])
        y = torch.bmm(self.W_4x3x120, streams_4x120.unsqueeze(2)).squeeze(2)
        W = self.W_4x3x120 + lr * (y.unsqueeze(2) * (streams_4x120.unsqueeze(1) - y.unsqueeze(2) * self.W_4x3x120))
        # 1-step Newton-Schulz: W <- 1.5*W - 0.5*(W @ W^T) @ W (pure matmul, ZERO QR/cuSOLVER!)
        G = torch.bmm(W, W.transpose(1, 2))
        W = 1.5 * W - 0.5 * torch.bmm(G, W)
        W = W * torch.rsqrt((W * W).sum(dim=2, keepdim=True) + 1e-8)
        self.W_4x3x120.copy_(W)

    @torch.no_grad()
    def synth_test_guitar_pluck_gpu(self) -> torch.Tensor:
        N = self.block_size
        t = (self.pluck_counter_gpu + self.t_idx_0_N) / float(self.audio_fs)
        self.pluck_counter_gpu.add_(float(N)).remainder_(float(self.audio_fs * 600))
        step = (t / 1.2).floor()
        lt = t - step * 1.2
        idx = step.remainder(4.0)
        f0 = torch.where(idx < 0.5, 82.41, torch.where(idx < 1.5, 98.0, torch.where(idx < 2.5, 110.0, 123.47)))
        return (torch.sin(TWO_PI * f0 * lt) * 0.55 + torch.sin(4.0 * math.pi * f0 * lt) * 0.30 * torch.exp(-lt * 5.0)) * torch.exp(-lt * 3.8) * 0.65

    @torch.no_grad()
    def _step_and_render_cohesive_psytrance_gpu(self, core: CanonicalJEPAWMCore, with_kick_bass: bool = True):
        N, inv_fs = self.block_size, 1.0 / float(self.audio_fs)
        a = self.eeg_mix_gpu.clamp(0.0, 1.0)

        # 1. Step Simulator & Blend 1-to-1 with Human Brain (EXACT SAME [4x16x120] Currency!)
        self.solver.step_blind_gpu()
        self.M_agent_64x120.lerp_(sblend_norm_preserving(self.solver.M_word_64x120, core.M_word_64x120, a), 0.28)
        self.fast_burst_120.copy_((1.0 - a) * self.solver.fast_burst_120 + a * core.fast_burst_120)
        self.wm_hf_120.copy_(self.fast_burst_120 + 0.5 * self.M_agent_64x120[-1])
        self.aud_s_state.lerp_(sblend_norm_preserving(self.solver.s_state_120, core.s_state_120, a), 0.16)

        # 2. Extract 4 Orthogonal Multiscale Haar Horizons from ONE Continuous 64-Slot WM River!
        M = self.M_agent_64x120
        h0 = M.mean(dim=0)                                   # 2.0s Full-Bar Macro (Style/BPM, Breakdown, Bass)
        h1 = M[32:64].mean(dim=0) - M[0:32].mean(dim=0)      # 1.0s Half-Bar Velocity (Root, Scale, Density)
        h2 = M[48:64].mean(dim=0) - M[32:48].mean(dim=0)     # 0.5s Beat Motif (303 Melody, Cutoff)
        h3 = M[63] - M[56:63].mean(dim=0)                    # ~100ms Micro-Innovation (Forest FM, Formant, Dub)
        raw_h = torch.stack([h0, h1, h2, h3], dim=0)
        streams_now = raw_h * torch.rsqrt((raw_h * raw_h).sum(dim=1, keepdim=True) + 1e-6)
        phase_qual = (1.0 - a) * 1.0 + a * core.phase_consistency
        self._update_intrinsic_manifold_fast_gpu(streams_now, phase_qual)

        z_raw_12 = torch.bmm(self.W_4x3x120, streams_now.unsqueeze(2)).reshape(12)
        # Adaptive RMS normalization per axis -> guarantees Human Brain has 100% full expressive dynamic range!
        self.z_var_12.lerp_(z_raw_12 * z_raw_12 + 0.02, 0.008)
        z_norm = (z_raw_12 * torch.rsqrt(self.z_var_12 + 0.01)).clamp(-2.5, 2.5)
        self.z_12.lerp_(z_norm, 0.18)
        z = self.z_12

        # Cognitive metrics (observational — measures active WM breadth without breaking audio!)
        r_now = (1.0 - a) * self.solver.r_wm_sim + a * core.r_wm_brain
        self.r_wm_active.lerp_(r_now, 0.06)
        self.complexity_c.lerp_(torch.where(self.auto_complexity_gpu > 0.5, torch.maximum(self.c_floor_gpu, self.r_wm_active), self.c_floor_gpu), 0.03)
        self.distortion_eps.lerp_((torch.relu(self.complexity_c - self.r_wm_active) / self.complexity_c.clamp(min=1.0)).clamp(0.0, 1.0), 0.06)
        self.cka_fidelity.lerp_(phase_qual, 0.06)

        # 3. EVERYTHING IN THE PSYTRANCE STEERED BY PURE-PHASE WM (z[0..11])!
        # z[0]: Subgenre & Tempo (114 BPM Psybient <-> 132 Progressive <-> 142 Goa/Full-On <-> 154 Forest <-> 168 Hi-Tech!)
        target_bpm = (140.0 + 26.0 * torch.tanh(z[0] * 0.85)).clamp(112.0, 170.0)
        self.smooth_dl_hz.lerp_(target_bpm / 60.0, 0.003)  # Smooth DJ pitch-fader glide!

        # z[1]: Arrangement / Breakdown (when z[1] < -0.55 -> Kick & Bass smoothly drop out, Lush Pad swells!)
        is_break = torch.sigmoid((-z[1] - 0.55) * 4.5)
        self.breakdown_smooth.lerp_(is_break, 0.025)
        groove_drive = (1.0 - 0.94 * self.breakdown_smooth).clamp(0.0, 1.0)

        # Advance master 4-beat bar clock
        dl_step = self.smooth_dl_hz * inv_fs
        bar_p4 = (self.aud_dl_bar_4 + dl_step * self.t_idx_0_N).remainder(4.0)
        self.aud_dl_bar_4.copy_((self.aud_dl_bar_4 + dl_step * float(N)).remainder(4.0))
        dl_p = bar_p4.remainder(1.0)

        # Trigger boundary detectors (bar boundary for key/scale/pattern; 16th-step for in-tune melodic latching!)
        bar_0 = (bar_p4[0] < 0.08).to(torch.long)
        is_new_bar = ((bar_0 == 1) & (self.prev_bar_0 == 0)).to(torch.float32)
        self.prev_bar_0.copy_(bar_0)

        step_16 = (bar_p4[0] * 4.0).floor().to(torch.long).remainder(16)
        is_new_16 = (step_16 != self.prev_step_16).to(torch.float32)
        self.prev_step_16.copy_(step_16)

        # Update Shared Root Note, Exotic Scale & Bass Pattern CLEANLY on Bar Boundaries!
        cand_root_idx = ((0.5 + 0.49 * torch.tanh(z[3] * 0.9)) * 4.99).floor().to(torch.long).clamp(0, 4)
        cand_root_hz = self.roots_5.index_select(0, cand_root_idx.view(1)).squeeze(0)
        self.f_root_smooth.lerp_(cand_root_hz, is_new_bar * 0.65)

        cand_scale = ((0.5 + 0.49 * torch.tanh(z[4] * 0.9)) * 4.99).floor().to(torch.long).clamp(0, 4)
        self.scale_idx_gpu.copy_(torch.where(is_new_bar > 0.5, cand_scale, self.scale_idx_gpu))

        cand_bpat = ((0.5 + 0.49 * torch.tanh(z[2] * 0.9)) * 3.99).floor().to(torch.long).clamp(0, 3)
        self.bass_pat_gpu.copy_(torch.where(is_new_bar > 0.5, cand_bpat, self.bass_pat_gpu))

        cur_scale_8 = self.scales_5x8.index_select(0, self.scale_idx_gpu.view(1)).squeeze(0)  # [8]
        cur_bgrid_16 = self.bass_grids_4x16.index_select(0, self.bass_pat_gpu.view(1)).squeeze(0)  # [16]

        # Spectral Percussion (32-band WM noise basis)
        noise_L, noise_R, _, _ = self.stoch_basis.sample_step_and_synthesize_noise_gpu(
            wm_highfreq_120=self.wm_hf_120, wm_syll_g8=z[0:8], wm_curl_s8=z[4:12],
            is_new_step=is_new_16, stochastic_t=self.stochastic_gpu,
        )

        # 4. STEP-LATCHED IN-KEY 303 ACID & HOCKET FOREST CALL-AND-RESPONSE (100% HARMONICALLY GLUED!)
        # Density & musical rests steered by z[5] (ensures real breathing pauses!)
        step_activity = torch.sigmoid((z[6] * 1.4 + z[5] * 0.8) * 2.0)
        v1_fires = (step_activity > 0.42).to(torch.float32) * (1.0 - 0.25 * self.breakdown_smooth)
        deg1_idx = ((0.5 + 0.49 * torch.tanh(z[7] * 1.1 + 0.35 * z[6])) * 7.99).floor().to(torch.long).clamp(0, 7)
        oct1 = torch.where(z[8] > 0.45, 8.0, 4.0)
        cand_v1_hz = (self.f_root_smooth * oct1 * cur_scale_8.index_select(0, deg1_idx.view(1)).squeeze(0)).clamp(140.0, 1400.0)

        self.v1_latched_hz.lerp_(cand_v1_hz, is_new_16)
        self.v1_gate.lerp_(v1_fires * (0.45 + 0.55 * step_activity), is_new_16)
        # Smooth 303 portamento ONLY on legato accented jumps (stays rock-solid in tune!)
        slide_rate = torch.where(z[8] > 0.25, 0.14, 0.92)
        self.v1_freq.lerp_(self.v1_latched_hz, slide_rate)

        # Acid cutoff + warm organic formant peak (never shrill!)
        self.v1_cutoff.lerp_((420.0 + 3400.0 * torch.sigmoid(z[8] * 1.4 + 0.4 * self.breakdown_smooth)).clamp(320.0, 4600.0), 0.08)
        self.v1_formant_f2.lerp_((900.0 + 1800.0 * torch.sigmoid(z[9] * 1.5)).clamp(750.0, 3200.0), 0.08)

        # Forest Call-and-Response (Voice 2): Fires STRICTLY in the hocket rests of Voice 1, strictly IN-KEY!
        v2_fires = (1.0 - v1_fires) * torch.sigmoid((z[9] * 1.3 + z[10] * 0.9) * 2.2)
        deg2_idx = ((0.5 + 0.49 * torch.tanh(z[10] * 1.1 - 0.3 * z[7])) * 7.99).floor().to(torch.long).clamp(0, 7)
        oct2 = torch.where(z[10] > 0.2, 8.0, 4.0)
        cand_v2_hz = (self.f_root_smooth * oct2 * cur_scale_8.index_select(0, deg2_idx.view(1)).squeeze(0)).clamp(180.0, 1800.0)
        self.v2_latched_hz.lerp_(cand_v2_hz, is_new_16)
        self.v2_freq.lerp_(self.v2_latched_hz, 0.85)
        self.v2_gate.lerp_(v2_fires, is_new_16)
        self.v2_wake.copy_(self.v2_gate)

        burst_art = (torch.sqrt((self.fast_burst_120 ** 2).mean() + 1e-8) * 3.5).clamp(0.0, 1.0)
        self.burst_artic.copy_(burst_art)

        # 5. VECTORIZED AUDIO RENDERING (ZERO Python loops, 100% CUDAGraph-safe!)
        dl_per = 1.0 / self.smooth_dl_hz
        tk = dl_p * dl_per
        # 16th-note phase inside beat (0..1 four times per beat)
        s16_p = (dl_p * 4.0).remainder(1.0)
        t16 = s16_p * (dl_per * 0.25)
        # Sidechain pump from Kick (glues bass, pad, leads, and dub delay into ONE pulsing track!)
        sidechain_pump = (1.0 - groove_drive) + groove_drive * (torch.sigmoid((dl_p - 0.19) * 65.0) * torch.sigmoid((0.985 - dl_p) * 85.0))

        # A. KICK (Fundamental tuned strictly to f_root_smooth! Drops out in Breakdowns!)
        phi_k = TWO_PI * (self.f_root_smooth * tk + (340.0 / 82.0) * (1.0 - torch.exp(-82.0 * tk)))
        k_env = (1.0 - torch.exp(-800.0 * tk)) * torch.exp(-15.5 * tk) * torch.sigmoid((0.23 - dl_p) * 70.0)
        kick_N = (torch.sin(phi_k) + 0.16 * torch.sin(TWO_PI * 1950.0 * tk) * torch.exp(-580.0 * tk)) * k_env * (0.88 * groove_drive)

        # B. MULTI-STYLE BASSLINE (4 Patterns: Rolling 16th, Offbeat, Gallop, Syncopated!)
        bass_acc = cur_bgrid_16.index_select(0, step_16.view(1)).squeeze(0)
        ph_b = (self.f_root_smooth * t16 * TWO_PI).remainder(TWO_PI)
        bass_bite = 550.0 + 1350.0 * torch.sigmoid(z[2] * 1.2 + 0.3 * z[0])
        fc_b = (125.0 + bass_bite * torch.exp(-26.0 * t16)).clamp(110.0, 2200.0)
        rb = (self.harm_8[:, None] * self.f_root_smooth) / fc_b[None, :]
        b_saw = (torch.sin(self.harm_8[:, None] * ph_b[None, :]) * (self.saw_amp_8[:, None] / (1.0 + rb ** 4))).sum(dim=0)
        b_env = (1.0 - torch.exp(-950.0 * t16)) * torch.exp(-15.0 * t16) * sidechain_pump * bass_acc
        bass_N = torch.tanh((b_saw * 0.62 + torch.sin(ph_b) * 0.65) * 1.15) * b_env * (0.76 * groove_drive)
        low_raw = (kick_N + bass_N) if with_kick_bass else (torch.sin(ph_b) * 0.30)

        # C. LUSH SIDECHAINED PSY-PAD (Root + 5th + Scale Degree 2 -> Swells in Breakdowns, glues full track!)
        pad_freqs_3 = torch.stack([
            self.f_root_smooth * 2.0,
            self.f_root_smooth * 2.0 * cur_scale_8[2],
            self.f_root_smooth * 2.0 * cur_scale_8[4],
        ])
        pad_inc = pad_freqs_3 * (TWO_PI * inv_fs)
        p_ph_L = (self.pad_phases_3[:, None] + pad_inc[:, None] * self.t_idx_1_N[None, :]).remainder(TWO_PI)
        p_ph_R = (self.pad_det_phases_3[:, None] + (pad_inc * 1.0035)[:, None] * self.t_idx_1_N[None, :]).remainder(TWO_PI)
        self.pad_phases_3.copy_(p_ph_L[:, -1]); self.pad_det_phases_3.copy_(p_ph_R[:, -1])
        pad_bright = 0.25 + 0.75 * torch.sigmoid(z[1] * 0.8 + 1.2 * self.breakdown_smooth)
        pad_L = (torch.sin(p_ph_L) + 0.30 * pad_bright * torch.sin(2.0 * p_ph_L)).mean(dim=0)
        pad_R = (torch.sin(p_ph_R) + 0.30 * pad_bright * torch.sin(2.0 * p_ph_R)).mean(dim=0)
        pad_lvl = (0.14 + 0.28 * self.breakdown_smooth) * (0.35 + 0.65 * sidechain_pump)
        pad_L = pad_L * pad_lvl; pad_R = pad_R * pad_lvl
        self.v3_wake.copy_(pad_lvl.mean())

        # D. 303 ACID LEAD (In-Key, Musical Rests, Warm Resonant Filter + Subtle Vowel Character)
        v1_inc = self.v1_freq * (TWO_PI * inv_fs)
        ph1 = (self.v1_phase + v1_inc * self.t_idx_1_N).remainder(TWO_PI)
        ph1_m = (self.v1_mod_ph + (v1_inc * 2.0) * self.t_idx_1_N).remainder(TWO_PI)  # Pure octave harmonic FM!
        self.v1_phase.copy_(ph1[-1]); self.v1_mod_ph.copy_(ph1_m[-1])
        fc1 = (self.v1_cutoff * (0.45 + 1.15 * torch.exp(-18.0 * t16))).clamp(280.0, 5200.0)
        r1 = (self.harm_12[:, None] * self.v1_freq) / fc1[None, :]
        h1 = (1.0 / torch.sqrt((1.0 - r1 * r1) ** 2 + (r1 / 3.2) ** 2 + 0.08)) * (1.0 / (1.0 + 0.25 * r1 * r1))
        fm1 = (0.10 + 0.35 * torch.sigmoid(z[9]) + 0.25 * burst_art)
        env1 = (1.0 - torch.exp(-850.0 * t16)) * torch.exp(-15.0 * t16) * self.v1_gate * sidechain_pump
        sig1 = (torch.sin(self.harm_12[:, None] * ph1[None, :] + (fm1 * torch.sin(ph1_m))[None, :]) * (self.saw_amp_12[:, None] * h1)).sum(dim=0)
        sig1 = torch.tanh(sig1 * 0.72) * env1 * 0.52
        pan1 = torch.tanh(z[6] * 0.8) * 0.38

        # E. FOREST CALL-AND-RESPONSE LEAD (In-Key, Harmonic FM Ratio 1.5/2.0, Strictly in Hocket Gaps!)
        v2_inc = self.v2_freq * (TWO_PI * inv_fs)
        ph2 = (self.v2_phase + v2_inc * self.t_idx_1_N).remainder(TWO_PI)
        ph2_m = (self.v2_mod_ph + (v2_inc * 1.5) * self.t_idx_1_N).remainder(TWO_PI)  # Pure consonant 5th FM!
        self.v2_phase.copy_(ph2[-1]); self.v2_mod_ph.copy_(ph2_m[-1])
        r2 = (self.harm_8[:, None] * self.v2_freq) / self.v1_formant_f2
        h2 = 1.0 / torch.sqrt((1.0 - r2 * r2) ** 2 + (r2 / 3.6) ** 2 + 0.07)
        env2 = (1.0 - torch.exp(-900.0 * t16)) * torch.exp(-22.0 * t16) * self.v2_gate * sidechain_pump
        sig2 = (torch.sin(self.harm_8[:, None] * ph2[None, :] + ((0.4 + 0.7 * burst_art) * torch.sin(ph2_m))[None, :]) * (self.saw_amp_8[:, None] * h2)).sum(dim=0)
        sig2 = torch.tanh(sig2 * 0.78) * env2 * 0.44
        pan2 = -pan1 * 1.35

        # F. TEMPO-SYNCED DOTTED-8TH STEREO DUB DELAY (Glues Leads into One Cohesive Psytrance Space!)
        dry_lead_L = sig1 * 0.5 * (1.0 - pan1) + sig2 * 0.5 * (1.0 - pan2)
        dry_lead_R = sig1 * 0.5 * (1.0 + pan1) + sig2 * 0.5 * (1.0 + pan2)

        d_samps = (0.75 * float(self.audio_fs) / self.smooth_dl_hz).floor().to(torch.long).clamp(4096, DELAY_BUF_LEN - N - 4)
        w_idx = (self.delay_ptr + self.t_idx_0_N_long).remainder(DELAY_BUF_LEN)
        r_idx = (self.delay_ptr - d_samps + self.t_idx_0_N_long).remainder(DELAY_BUF_LEN)
        self.delay_ptr.copy_((self.delay_ptr + N).remainder(DELAY_BUF_LEN))

        del_L = self.delay_buf_2xL[0].index_select(0, r_idx)
        del_R = self.delay_buf_2xL[1].index_select(0, r_idx)
        dub_send = (0.25 + 0.40 * torch.sigmoid(z[11] * 1.2 + 0.8 * self.breakdown_smooth)).clamp(0.15, 0.65)
        dub_fb = (0.28 + 0.14 * self.breakdown_smooth).clamp(0.20, 0.42)
        # Ping-pong cross-feedback (L -> R, R -> L), strictly soft-clipped & safe!
        self.delay_buf_2xL[0].index_copy_(0, w_idx, torch.tanh(dry_lead_L * dub_send + del_R * dub_fb))
        self.delay_buf_2xL[1].index_copy_(0, w_idx, torch.tanh(dry_lead_R * dub_send + del_L * dub_fb))

        # G. 32-BAND SPECTRAL HATS & BREAKDOWN RISER
        t_off8 = (dl_p + 0.5).remainder(1.0) * dl_per
        riser = self.breakdown_smooth * 0.18 * (0.4 + 0.6 * torch.sigmoid(z[11]))
        h_env = (torch.exp(-t_off8 * 28.0) * (0.30 * groove_drive) + torch.exp(-70.0 * t16) * (0.14 * burst_art) + riser)
        hat_L, hat_R = noise_L * h_env, noise_R * h_env

        # Master High-Pass on Mids/Highs (>185 Hz so Kick & Bass stay ultra-clean in mono sub!)
        xh = torch.stack([
            dry_lead_L + del_L * (0.45 * sidechain_pump) + pad_L + hat_L * 0.80,
            dry_lead_R + del_R * (0.45 * sidechain_pump) + pad_R + hat_R * 0.80,
        ], dim=0)
        ylp = torch.mm(xh, self.H_lp185_NxN.T) + self.high_hpf_lp_2[:, None] * self.A_lp185_N[None, :]
        self.high_hpf_lp_2.copy_(ylp[:, -1])
        h_out = xh - ylp
        self.high_rms_ema.lerp_(torch.sqrt((h_out * h_out).sum() * (0.5 / float(N)) + 1e-8), 0.04)
        return h_out[0], h_out[1], low_raw

    @torch.no_grad()
    def process_psytrance_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        hl, hr, lr = self._step_and_render_cohesive_psytrance_gpu(core, with_kick_bass=True)
        low_m = torch.tanh(lr * 1.06) * 0.76
        hg = (self.wet_mix_gpu * 1.15) * torch.rsqrt(1.0 + 1.1 * self.high_rms_ema * self.high_rms_ema)
        m = torch.stack([low_m + hl * hg, low_m + hr * hg], dim=1)
        self.static_out_stereo.copy_(m * torch.rsqrt(1.0 + 0.14 * m * m) * 0.94)
        return self.static_out_stereo

    @torch.no_grad()
    def process_generator_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        hl, hr, lr = self._step_and_render_cohesive_psytrance_gpu(core, with_kick_bass=False)
        low_m = torch.tanh(lr * 1.05) * 0.56
        hg = (self.wet_mix_gpu * 1.30) * torch.rsqrt(1.0 + 1.1 * self.high_rms_ema * self.high_rms_ema)
        m = torch.stack([low_m + hl * hg, low_m + hr * hg], dim=1)
        self.static_out_stereo.copy_(m * torch.rsqrt(1.0 + 0.14 * m * m) * 0.94)
        return self.static_out_stereo

    @torch.no_grad()
    def process_accompaniment_gpu(self, x_mono_N: torch.Tensor, core: CanonicalJEPAWMCore) -> torch.Tensor:
        N = self.block_size
        yr = torch.mv(self.L_re, x_mono_N).view(NUM_PAIRS, N) + self.state_re[:, None] * self.A_re - self.state_im[:, None] * self.A_im
        yi = torch.mv(self.L_im, x_mono_N).view(NUM_PAIRS, N) + self.state_re[:, None] * self.A_im + self.state_im[:, None] * self.A_re
        self.state_re.copy_(yr[:, -1]); self.state_im.copy_(yi[:, -1])
        gm = torch.sqrt((yr * yr + yi * yi).sum(dim=1) * (1.0 / float(N)) + 1e-8)
        ge = torch.sqrt((gm * gm).sum() * (1.0 / float(NUM_PAIRS)) + 1e-8)
        self.g_onset_env.copy_(torch.maximum(self.g_onset_env * 0.90, torch.relu((ge - self.g_energy_ema) / (self.g_energy_ema + 5e-4)).clamp(0.0, 3.0)))
        self.g_energy_ema.lerp_(ge, 0.04)

        hl, hr, lr = self._step_and_render_cohesive_psytrance_gpu(core, with_kick_bass=False)
        s120 = (0.25 + 2.0 * self.aud_s_state.abs()) * (2.2 / math.sqrt(float(NUM_PAIRS)))
        ps = (self.aud_s_state * 2.5).clamp(-0.9, 0.9)
        slr = torch.mm(torch.stack([s120 * 0.5 * (1.0 - ps), s120 * 0.5 * (1.0 + ps)], dim=0), yr)
        dw = 1.0 - self.wet_mix_gpu * 0.45
        m = torch.stack([
            x_mono_N * dw + (slr[0] * 0.45 + (hl + lr * 0.4) * (0.75 + 0.50 * self.g_onset_env)) * self.wet_mix_gpu,
            x_mono_N * dw + (slr[1] * 0.45 + (hr + lr * 0.4) * (0.75 + 0.50 * self.g_onset_env)) * self.wet_mix_gpu,
        ], dim=1)
        self.static_out_stereo.copy_(m * torch.rsqrt(1.0 + 0.16 * m * m) * 0.92)
        return self.static_out_stereo

    @torch.no_grad()
    def process_block_gpu(self, x_mono_N: torch.Tensor, core: CanonicalJEPAWMCore) -> torch.Tensor:
        if self.mode == "psytrance":
            return self.process_psytrance_gpu(core)
        if self.mode == "accompaniment":
            return self.process_accompaniment_gpu(x_mono_N, core)
        return self.process_generator_gpu(core)

    @torch.no_grad()
    def pack_telemetry_gpu(self, core: CanonicalJEPAWMCore):
        # Exact 64 floats: 32 + 6 + 8 + 6 + 8 + 4 = 64
        vec64 = torch.cat([
            torch.stack([
                core.R_delta, core.R_theta, core.dl_freq_hz, core.th_freq_hz,
                core.coherence_gate, core.rms_uv, self.r_wm_active, self.complexity_c,
                self.distortion_eps, self.f_root_smooth, core.aperiodic_slope, self.cka_fidelity,
                core.phase_consistency, core.hg_theta_coh, core.wm_lga_deg, core.wm_lgs,
                core.rdm_fit_r, core.wm_hrs, core.high_gamma_active_gpu, core.sign_matrix_gpu,
                self.v1_cutoff, self.v1_formant_f2, self.v1_freq, core.sat_count,
                self.solver.sim_capacity_gpu, self.auto_complexity_gpu, self.c_floor_gpu, self.wet_mix_gpu,
                self.v2_wake, self.v3_wake, self.eeg_mix_gpu, self.stochastic_gpu,
            ]),
            core.region_probs_6,
            self.z_12[:8],
            torch.stack([
                self.smooth_dl_hz, core.hum50_ratio, core.rms_raw_uv,
                core.eeg_fs_gpu, core.th_dl_ratio, self.burst_artic,
            ]),
            self.z_12[4:12],
            torch.stack([
                self.smooth_dl_hz * 60.0, self.breakdown_smooth,
                self.bass_pat_gpu.to(torch.float32), self.scale_idx_gpu.to(torch.float32),
            ]),
        ])
        self.static_stats_64.copy_(vec64)
        self.static_ch_rms_16.copy_(core.ch_rms_16)

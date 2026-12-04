#!/usr/bin/env python3
"""
===================================================================================
neuro_dsp_engine.py — Direct 23,040-D (6 x 4 x 8 x 120) Multi-Dimensional Audio Engine
===================================================================================
- NO fixed "4 Thetas per Delta": Delta (dl_p) and Theta (th_p) run at their true
  independent cortical frequencies (theta/delta ratio breathes freely from ~1.5x to ~7.5x!).
- NO linear Chord / Sagitta / Temporality reductions in audio synthesis!
- DIRECT FULL-RANK 6x120-D WORKING MEMORY SONIFICATION:
  Reads the live 6x120 cortical slice W_6x120(dl_p, th_p) directly from M_bar[6, 4, 8, 120]:
  * Band 0 (Delta 120-D) & Band 1 (Theta 120-D): 2D toroidal rhythmic & modal weights.
  * Band 2 (Alpha/Beta 120-D): 120-D harmonic lattice coupling (+10 fifth / +-17 octave
    cross-resonance) -> turns meaningful top-down/bottom-up alignment into talking formants.
  * Band 3 (SlowG 120-D) & Band 4 (FastG 120-D): 120-D direct phase/FM cross-modulation
    between internal memory (SlowG) and active cortical flow (FastG).
  * Band 5 (Ripples 89.5 Hz 120-D): 120-D crystalline binding transients across modes.
===================================================================================
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_core_universal import (
    CanonicalJEPAWMCore,
    G_DELTA_SLOTS,
    L_THETA_SLOTS,
    NUM_BANDS,
    NUM_PAIRS,
    quantize_q15,
)
from neuro_style_priors import build_7octave_modal_matrices, make_style_priors_flat32

NUM_TELEMETRY = 38


class GPUCoherentNeuroPedal(nn.Module):
    """100% GPU Direct 23,040-D (6x120-D) Toroidal Working Memory Synthesizer."""

    def __init__(
        self,
        audio_fs: int = 48000,
        block_size: int = 64,
        mode: str = "psytrance",
        style: str = "forest",
        style_assist: float = 0.55,
        wet_mix: float = 0.74,
        min_gate: float = 0.15,
        fpga_sim_q15: bool = False,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.audio_fs = int(audio_fs)
        self.block_size = int(block_size)
        self.mode = str(mode).lower()
        self.style = str(style).lower()
        self.style_assist = float(style_assist)
        self.wet_mix = float(wet_mix)
        self.min_gate = float(min_gate)
        self.fpga_sim_q15 = bool(fpga_sim_q15)

        N = self.block_size
        M = NUM_PAIRS

        mats = build_7octave_modal_matrices(self.audio_fs, N)
        for k_name, tensor_val in mats.items():
            self.register_buffer(k_name, tensor_val)

        self.register_buffer("state_re", torch.zeros(M))
        self.register_buffer("state_im", torch.zeros(M))
        self.register_buffer("osc_phases_120", torch.zeros(M))
        self.register_buffer("mod_phases_120", torch.zeros(M))
        self.register_buffer("osc_env_120", torch.zeros(M))

        # Audio-rate (750 Hz) smoothed full-rank 23,040-D / 6x120-D mirrors (ZERO dimensionality reduction!)
        init_s = torch.ones(M) / math.sqrt(float(M))
        self.register_buffer("aud_s_state", init_s.clone())
        self.register_buffer("aud_W_6x120", torch.zeros(NUM_BANDS, M))
        self.register_buffer("aud_ThetaSlice_8x120", torch.zeros(L_THETA_SLOTS, M))
        self.register_buffer("aud_DeltaSlice_4x120", torch.zeros(G_DELTA_SLOTS, M))
        self.register_buffer("aud_burst_z", torch.zeros(M))
        self.register_buffer("aud_gate_120", torch.full((M,), 0.5))
        self.register_buffer("aud_clear_120", torch.zeros(M))

        idx_m = torch.arange(M)
        self.register_buffer("mask_up_10", (idx_m >= 10).to(torch.float32))
        self.register_buffer("mask_dn_10", (idx_m < (M - 10)).to(torch.float32))
        self.register_buffer("mask_up_17", (idx_m >= 17).to(torch.float32))
        self.register_buffer("mask_dn_17", (idx_m < (M - 17)).to(torch.float32))
        self.register_buffer("zone_low_120", (idx_m < 26).to(torch.float32))

        g_centers_4 = (torch.arange(G_DELTA_SLOTS, dtype=torch.float32) + 0.5) / float(G_DELTA_SLOTS)
        l_centers_8 = (torch.arange(L_THETA_SLOTS, dtype=torch.float32) + 0.5) / float(L_THETA_SLOTS)
        self.register_buffer("g_centers_4", g_centers_4)
        self.register_buffer("l_centers_8", l_centers_8)

        k_32, b_32, s_32 = make_style_priors_flat32(self.style)
        self.register_buffer("prior_kick_32", k_32)
        self.register_buffer("prior_bass_32", b_32)
        self.register_buffer("prior_snare_32", s_32)
        self.register_buffer("bass_intervals_6", torch.tensor([1.0, 1.0, 1.05946, 1.33484, 1.49831, 2.0]))

        self.register_buffer("smooth_k_main", torch.tensor(1.0))
        self.register_buffer("smooth_k_decay", torch.tensor(52.0))
        self.register_buffer("smooth_k_sweep", torch.tensor(210.0))
        self.register_buffer("smooth_b_vel", torch.tensor(0.95))
        self.register_buffer("smooth_b_mult", torch.tensor(1.0))
        self.register_buffer("smooth_acid_cut", torch.tensor(0.85))

        # Independent continuous Delta and Theta audio phase clocks (NO 4:1 lock!)
        self.register_buffer("aud_dl_bar_4", torch.tensor(0.0))
        self.register_buffer("aud_th_cycle_1", torch.tensor(0.0))
        self.register_buffer("smooth_dl_hz", torch.tensor(2.00))
        self.register_buffer("smooth_th_hz", torch.tensor(5.20))
        self.register_buffer("bass_phase", torch.tensor(0.0))
        self.register_buffer("f_root_smooth", torch.tensor(52.0))
        self.register_buffer("ping_pulse_gpu", torch.tensor(0.0))

        self.register_buffer("aud_fast_env", torch.tensor(0.02))
        self.register_buffer("aud_slow_env", torch.tensor(0.02))
        self.register_buffer("audio_onset_gpu", torch.tensor(0.0))

        self.register_buffer("g_spec_ema_120", torch.zeros(M))
        self.register_buffer("g_energy_ema", torch.tensor(0.01))
        self.register_buffer("g_onset_env", torch.tensor(0.0))

        self.register_buffer("t_block", torch.arange(N, dtype=torch.long))
        self.register_buffer("t_idx_0_N", torch.arange(N, dtype=torch.float32))
        self.register_buffer("t_idx_1_N", torch.arange(1, N + 1, dtype=torch.float32))

        self.delay_len = self.audio_fs * 2
        self.tap_1_const = int(self.audio_fs * 0.3375)
        self.tap_2_const = int(self.audio_fs * 0.2250)
        self.register_buffer("delay_buf", torch.zeros(2, self.delay_len))
        self.register_buffer("delay_ptr_gpu", torch.zeros(1, dtype=torch.long))
        self.register_buffer("pluck_counter_gpu", torch.zeros(1))

        self.register_buffer("static_x_aud", torch.zeros(N, dtype=torch.float32))
        self.register_buffer("static_out_stereo", torch.zeros((N, 2), dtype=torch.float32))
        self.register_buffer("static_stats_38", torch.zeros(NUM_TELEMETRY, dtype=torch.float32))

        use_pin = (self.device.type == "cuda")
        self.host_in_pin = torch.zeros(N, dtype=torch.float32, pin_memory=use_pin)
        self.host_out_pin = torch.zeros((N, 2), dtype=torch.float32, pin_memory=use_pin)
        self.host_stats_pin = torch.zeros(NUM_TELEMETRY, dtype=torch.float32, pin_memory=use_pin)

        self.to(self.device)

    @torch.no_grad()
    def synth_test_guitar_pluck_gpu(self) -> torch.Tensor:
        N = self.block_size
        t = (self.pluck_counter_gpu + self.t_idx_0_N) / float(self.audio_fs)
        self.pluck_counter_gpu.add_(float(N)).remainder_(float(self.audio_fs * 600))
        step = (t / 1.2).floor()
        local_t = t - step * 1.2
        env = torch.exp(-local_t * 3.8)
        idx = step.remainder(4.0)
        f0 = torch.where(idx < 0.5, 82.41, torch.where(idx < 1.5, 98.0, torch.where(idx < 2.5, 110.0, 123.47)))
        sig = (
            torch.sin(2.0 * math.pi * f0 * local_t) * 0.55
            + torch.sin(2.0 * math.pi * 2.0 * f0 * local_t) * 0.30 * torch.exp(-local_t * 5.0)
            + torch.sin(2.0 * math.pi * 3.0 * f0 * local_t) * 0.18 * torch.exp(-local_t * 7.5)
        )
        return sig * env * 0.65

    @torch.no_grad()
    def _advance_independent_delta_theta_clocks_gpu(self, core: CanonicalJEPAWMCore):
        """
        Advances Delta and Theta at their TRUE independent cortical frequencies (no 4:1 lock!)
        and extracts the full-rank 6x120-D Working Memory embeddings directly from M_bar[6, 4, 8, 120].
        """
        N = self.block_size
        inv_fs = 1.0 / float(self.audio_fs)

        # Read full-rank 23,040-D M_bar projected along current Delta and Theta coordinates
        W_now_6x120 = torch.einsum("g,l,bgld->bd", core.w_delta_G, core.w_theta_L, core.M_bar_6xGxLx120)
        Th_slice_8x120 = torch.einsum("g,gld->ld", core.w_delta_G, core.M_word_GxLx120)
        Dl_slice_4x120 = torch.einsum("l,gld->gd", core.w_theta_L, core.M_word_GxLx120)

        self.aud_s_state.lerp_(core.s_state_120, 0.10)
        self.aud_W_6x120.lerp_(W_now_6x120, 0.12)
        self.aud_ThetaSlice_8x120.lerp_(Th_slice_8x120, 0.12)
        self.aud_DeltaSlice_4x120.lerp_(Dl_slice_4x120, 0.12)
        self.aud_burst_z.lerp_(core.burst_z_120, 0.15)
        self.aud_gate_120.lerp_(core.gate_in_120, 0.12)
        self.aud_clear_120.lerp_(core.clear_out_120, 0.12)

        # True independent Delta (1.1..3.2 Hz) & Theta (3.5..8.8 Hz) frequencies
        self.smooth_dl_hz.lerp_(core.dl_freq_hz.clamp(1.15, 3.10), 0.004 * core.R_delta)
        self.smooth_th_hz.lerp_(core.th_freq_hz.clamp(3.50, 8.80), 0.006 * core.R_theta)

        cur_dl_01 = self.aud_dl_bar_4.remainder(1.0)
        err_dl = (core.dl_phase_01 - cur_dl_01 + 0.5).remainder(1.0) - 0.5
        err_th = (core.th_phase_01 - self.aud_th_cycle_1 + 0.5).remainder(1.0) - 0.5

        base_dl_step = self.smooth_dl_hz * inv_fs
        base_th_step = self.smooth_th_hz * inv_fs

        eff_dl_step = (base_dl_step * (1.0 + 0.08 * core.R_delta * err_dl)).clamp(base_dl_step * 0.85, base_dl_step * 1.18)
        eff_th_step = (base_th_step * (1.0 + 0.10 * core.R_theta * err_th)).clamp(base_th_step * 0.85, base_th_step * 1.18)

        bar_p4 = (self.aud_dl_bar_4 + eff_dl_step * self.t_idx_0_N).remainder(float(G_DELTA_SLOTS))
        dl_p = bar_p4.remainder(1.0)
        th_p = (self.aud_th_cycle_1 + eff_th_step * self.t_idx_0_N).remainder(1.0)

        self.aud_dl_bar_4.copy_((self.aud_dl_bar_4 + eff_dl_step * float(N)).remainder(float(G_DELTA_SLOTS)))
        self.aud_th_cycle_1.copy_((self.aud_th_cycle_1 + eff_th_step * float(N)).remainder(1.0))

        self.ping_pulse_gpu.copy_((dl_p[0] < 0.035).to(torch.float32))
        return bar_p4, dl_p, th_p

    @torch.no_grad()
    def _render_direct_6x120d_wm_field(
        self,
        bar_p4: torch.Tensor,
        th_p: torch.Tensor,
        sidechain: torch.Tensor,
        gate: torch.Tensor,
        core: CanonicalJEPAWMCore,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Direct Full-Rank 6x120-D Working Memory Sonification (ZERO Chord/Sagitta/Temporality!):
        - Interpolates simultaneously across the 4 Delta slots (bar_p4) AND 8 independent Theta slots (th_p).
        - All 6 bands of W_6x120 [6, 120] directly sculpt the 120 modal oscillators:
          W[0] (Delta 120-D), W[1] (Theta 120-D), W[2] (Alpha/Beta 120-D harmonic lattice),
          W[3] (SlowG 120-D memory FM), W[4] (FastG 120-D sensory carrier), W[5] (Ripples 120-D crystals).
        """
        W = self.aud_W_6x120  # [6, 120]
        w_dl_120   = W[0]     # Delta [120]
        w_th_120   = W[1]     # Theta [120]
        w_ab_120   = W[2]     # Alpha/Beta top-down model [120]
        w_sg_120   = W[3]     # Slow Gamma memory [120]
        w_fg_120   = W[4]     # Fast Gamma cortical flow [120]
        w_rip_120  = W[5]     # 89.5 Hz Ripples [120]

        # 1. 2D Toroidal phase kernels: independent Delta bar position (4) x independent Theta phase (8)
        d_g = ((bar_p4[None, :] / float(G_DELTA_SLOTS)) - self.g_centers_4[:, None] + 0.5).remainder(1.0) - 0.5
        d_l = (th_p[None, :] - self.l_centers_8[:, None] + 0.5).remainder(1.0) - 0.5
        w_g_4xN = torch.softmax(-28.0 * (d_g * d_g), dim=0)
        w_l_8xN = torch.softmax(-44.0 * (d_l * d_l), dim=0)

        # 120-D trajectories read directly from the 8 Theta sub-embeddings & 4 Delta macro-embeddings
        theta_field_120xN = torch.mm(self.aud_ThetaSlice_8x120.T, w_l_8xN)   # [120, N]
        delta_field_120xN = torch.mm(self.aud_DeltaSlice_4x120.T, w_g_4xN)   # [120, N]

        # 2. Meaningful Harmonic Lattice in 120-D (Alpha/Beta top-down model cross-resonates 5ths & octaves!)
        gamma_120 = 0.55 * w_fg_120 + 0.45 * w_sg_120
        g_up10 = torch.roll(gamma_120, shifts=10, dims=0) * self.mask_up_10   # +Perfect 5th in 120-mode log grid
        g_dn10 = torch.roll(gamma_120, shifts=-10, dims=0) * self.mask_dn_10  # -Perfect 5th
        g_up17 = torch.roll(gamma_120, shifts=17, dims=0) * self.mask_up_17   # +Octave
        g_dn17 = torch.roll(gamma_120, shifts=-17, dims=0) * self.mask_dn_17  # -Octave

        # When top-down Alpha/Beta aligns with Gamma & Ripples, harmonic overtones lock into coherent chords
        meaning_resonance_120 = (
            w_ab_120.abs() * (0.45 * (g_up10 + g_dn10).abs() + 0.35 * (g_up17 + g_dn17).abs())
            + (w_fg_120 * w_sg_120).abs() * 0.60
        )

        # 3. 120-D Modal Activation Envelope (gated per-dipole by gate_120 & clear_120)
        raw_120 = (
            theta_field_120xN.abs().mean(dim=1) * 0.45
            + delta_field_120xN.abs().mean(dim=1) * 0.25
            + meaning_resonance_120 * 0.55
            + self.aud_s_state.abs() * 0.25
            + (self.aud_burst_z + w_rip_120.abs()) * 0.40
        ) * (0.30 + 0.70 * self.aud_gate_120) * (1.0 - 0.40 * self.aud_clear_120)

        if self.mode == "psytrance":
            raw_120 = raw_120 * (1.0 - self.zone_low_120)
        rel_120 = raw_120 / (raw_120.mean() + 1e-4)
        sparse_120 = torch.pow(torch.relu(rel_120 - 1.25), 2.5).clamp(0.0, 5.0)
        self.osc_env_120.lerp_(sparse_120, 0.18)

        # 4. Direct 120-D Micro-Detuning & Cross-Band FM Synthesis (FastG carrier x SlowG memory modulator!)
        # Pitch micro-bend comes directly from the signed 120-D Delta & Alpha/Beta embeddings
        detune_120 = ((w_dl_120 * 0.5 + w_ab_120 * 0.5) * 0.035).clamp(-0.06, 0.06)
        inc_car_120 = self.w_modes_120 * (1.0 + detune_120)
        # Modulator ratio: 1.0 (fundamental) or 1.5 (fifth) selected continuously per dipole by w_th_120
        inc_mod_120 = self.w_modes_120 * (1.0 + 0.5 * (w_th_120 > 0.15).to(torch.float32))

        ph_car = (self.osc_phases_120[:, None] + inc_car_120[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        ph_mod = (self.mod_phases_120[:, None] + inc_mod_120[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        self.osc_phases_120.copy_(ph_car[:, -1])
        self.mod_phases_120.copy_(ph_mod[:, -1])

        # Time-varying 120-D envelope directly from the 2D Torus (theta_field * delta_field)
        torus_articulation_120xN = (0.35 + 1.35 * theta_field_120xN.abs() + 0.65 * delta_field_120xN.abs()).clamp(0.2, 2.6)

        # FM index per dipole driven directly by SlowG (memory) + FastG (flow) + Ripples (89.5 Hz binding)
        fm_index_120xN = (
            (0.30 + 1.40 * w_sg_120.abs() + 0.90 * meaning_resonance_120)[:, None]
            * (0.5 + 0.5 * theta_field_120xN)
        ).clamp(0.1, 2.8)
        rip_crystal_120 = (0.15 + 0.95 * (w_rip_120.abs() + self.aud_burst_z * 0.5)).clamp(0.1, 1.8)[:, None]

        # Multi-dimensional modal waveform: Carrier phase-modulated by SlowG memory + Ripple 3rd/4th harmonics
        mod_sig_120xN = torch.sin(ph_mod + theta_field_120xN * 1.5) * fm_index_120xN
        waves_120xN = (
            torch.sin(ph_car + mod_sig_120xN) * 0.64
            + torch.sin(2.0 * ph_car + w_fg_120[:, None] * 2.0) * (0.34 * rip_crystal_120)
            + torch.sin(3.0 * ph_car - mod_sig_120xN * 0.7) * (0.22 * rip_crystal_120 * rip_crystal_120)
        )

        voiced_120xN = waves_120xN * torus_articulation_120xN * sidechain[None, :]

        # 5. Pure 120-D Spatial Stereo Field: orthogonal FastG vs SlowG + physical 26-mm dipole orientation
        pan_120 = (
            self.aud_s_state * 2.8
            + (w_fg_120 - w_sg_120) * 1.8
            + core.ux_120 * float(NUM_PAIRS) * 0.45
        ).clamp(-1.0, 1.0)
        pan_r, pan_l = 0.5 * (1.0 + pan_120), 0.5 * (1.0 - pan_120)

        norm_g = (0.30 * gate) / (self.osc_env_120.sum().sqrt() + 0.75)
        W_2x120 = torch.stack([self.osc_env_120 * pan_l * norm_g, self.osc_env_120 * pan_r * norm_g], dim=0)
        lr = torch.mm(W_2x120, voiced_120xN)

        # Endogenous non-periodic acoustic flux for passive 16-ch TRF observer
        lead_e = torch.sqrt((lr * lr).mean() + 1e-8)
        self.aud_fast_env.lerp_(lead_e, 0.45)
        self.aud_slow_env.lerp_(lead_e, 0.04)
        self.audio_onset_gpu.copy_((self.aud_fast_env - self.aud_slow_env) / (self.aud_slow_env + 1e-3))

        return lr[0], lr[1]

    @torch.no_grad()
    def _apply_brain_synced_word_delay(
        self,
        wet_l: torch.Tensor,
        wet_r: torch.Tensor,
        core: CanonicalJEPAWMCore,
        gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = self.block_size
        r_1 = (self.delay_ptr_gpu - self.tap_1_const + self.t_block).remainder(self.delay_len)
        r_2 = (self.delay_ptr_gpu - self.tap_2_const + self.t_block).remainder(self.delay_len)
        w_idx = (self.delay_ptr_gpu + self.t_block).remainder(self.delay_len)

        e1_2xN = self.delay_buf.index_select(1, r_1)
        e2_2xN = self.delay_buf.index_select(1, r_2)

        align_120 = (self.aud_s_state * core.p_beta_120).sum().clamp(0.0, 1.0)
        fb = ((0.22 + 0.38 * align_120) * gate).clamp(0.10, 0.65)

        new_l = torch.tanh(wet_l + e1_2xN[1] * fb * 0.65 + e2_2xN[0] * fb * 0.35)
        new_r = torch.tanh(wet_r + e1_2xN[0] * fb * 0.65 + e2_2xN[1] * fb * 0.35)
        self.delay_buf.index_copy_(1, w_idx, torch.stack([new_l, new_r], dim=0))
        self.delay_ptr_gpu.add_(N).remainder_(self.delay_len)
        return e1_2xN[0] * 0.36 + e2_2xN[0] * 0.20, e1_2xN[1] * 0.36 + e2_2xN[1] * 0.20

    @torch.no_grad()
    def process_psytrance_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        inv_fs = 1.0 / float(self.audio_fs)
        bar_p4, dl_p, th_p = self._advance_independent_delta_theta_clocks_gpu(core)
        gate = torch.maximum(core.coherence_gate, torch.tensor(self.min_gate, device=self.device))
        assist = self.style_assist

        # True 2D Torus indexing: g_vec from Delta bar (0..3), l_vec from INDEPENDENT Theta phase (0..7)!
        g_vec = bar_p4.floor().to(torch.long).clamp(0, G_DELTA_SLOTS - 1)
        l_vec = (th_p * float(L_THETA_SLOTS)).floor().to(torch.long).clamp(0, L_THETA_SLOTS - 1)
        step_32 = (g_vec * L_THETA_SLOTS + l_vec).clamp(0, 31)
        step0_1d = step_32[0:1]
        g_main_1d = (g_vec[0:1] * L_THETA_SLOTS).clamp(0, 31)

        M_flat32 = core.M_bar_6xGxLx120.reshape(NUM_BANDS, 32, NUM_PAIRS)

        bk_raw = M_flat32[0, :, :24].abs().mean(dim=-1) * 0.55 + M_flat32[1, :, :24].abs().mean(dim=-1) * 0.45
        bk_norm = (bk_raw / (bk_raw.mean() + 1e-4) - 0.55).clamp(0.0, 1.35)
        eff_kick_32 = assist * self.prior_kick_32 + (1.0 - assist) * bk_norm

        bb_raw = (M_flat32[1, :, :48].abs().mean(dim=-1) * 0.45
                  + M_flat32[2, :, :48].abs().mean(dim=-1) * 0.30
                  + M_flat32[3, :, :48].abs().mean(dim=-1) * 0.25)
        bb_norm = (bb_raw / (bb_raw.mean() + 1e-4) - 0.45).clamp(0.0, 1.35)
        eff_bass_32 = assist * self.prior_bass_32 + (1.0 - assist) * bb_norm

        cur_6x120 = M_flat32.index_select(1, step0_1d).squeeze(1)

        low_b_w = torch.softmax(core.p_beta_120[:10].abs() * 6.0, dim=0)
        f_root_target = (low_b_w * self.freqs_120[:10]).sum().clamp(48.0, 68.0)
        self.f_root_smooth.lerp_(f_root_target, 0.012)

        dl_period_sec = 1.0 / self.smooth_dl_hz.clamp(1.15, 3.10)
        th_period_sec = 1.0 / self.smooth_th_hz.clamp(3.50, 8.80)

        # A. Delta-Clocked Kick (anchored to true Delta cycle dl_p)
        k_main_target = eff_kick_32.index_select(0, g_main_1d).squeeze(0).clamp(0.35, 1.25)
        self.smooth_k_main.lerp_(k_main_target, 0.10)

        k_dip_24 = cur_6x120[0, :24].abs()
        self.smooth_k_decay.lerp_(48.0 + 16.0 * k_dip_24[8:16].mean(), 0.08)
        self.smooth_k_sweep.lerp_(195.0 + 45.0 * k_dip_24[16:24].mean(), 0.08)

        t_k = dl_p * dl_period_sec
        phi_k = 2.0 * math.pi * (
            self.f_root_smooth * t_k
            + (self.smooth_k_sweep / self.smooth_k_decay) * (1.0 - torch.exp(-self.smooth_k_decay * t_k))
        )
        k_env = torch.exp(-t_k * 16.5) * (dl_p < 0.24).to(torch.float32) * self.smooth_k_main
        kick_sig = torch.tanh(torch.sin(phi_k) * k_env * 2.4) * (0.86 * gate)

        # B. TRUE THETA-CLOCKED Rolling Acid Bass (runs on independent Theta phase th_p, sidechained to Delta kick!)
        # 2 bass sub-pulses per true Theta cycle (or 1 per Theta cycle when Theta > 6.5 Hz)
        th_sub_p = (th_p * 2.0).remainder(1.0)
        t_th_sub = th_sub_p * (th_period_sec * 0.5)
        is_offbeat = (dl_p >= 0.22).to(torch.float32)
        sidechain = 0.16 + 0.84 * is_offbeat

        b_step_target = eff_bass_32.index_select(0, step0_1d).squeeze(0).clamp(0.25, 1.25)
        self.smooth_b_vel.lerp_(b_step_target, 0.12)

        b_soft_att = 1.0 - torch.exp(-th_sub_p * 52.0)
        b_env = b_soft_att * torch.exp(-t_th_sub * 28.0) * (th_sub_p < 0.86).to(torch.float32) * is_offbeat * self.smooth_b_vel

        b_dip_6 = cur_6x120[2, :36].abs().view(6, 6).mean(dim=1)
        b_dip_6_biased = b_dip_6.clone()
        b_dip_6_biased[0] = b_dip_6_biased[0] + 0.55 * assist
        best_idx_1d = torch.argmax(b_dip_6_biased, dim=0, keepdim=True)
        raw_mult = self.bass_intervals_6.index_select(0, best_idx_1d).squeeze(0)
        target_mult = torch.where(th_p[0] > 0.65, raw_mult, torch.tensor(1.0, device=self.device))
        self.smooth_b_mult.lerp_(target_mult, 0.08)

        b_inc = self.f_root_smooth * self.smooth_b_mult * 2.0 * math.pi * inv_fs
        b_ph = (self.bass_phase + b_inc * self.t_idx_1_N).remainder(2.0 * math.pi)
        self.bass_phase.copy_(b_ph[-1])

        cut_target = (0.50 + 0.65 * cur_6x120[3, 12:48].abs().mean() + 0.55 * cur_6x120[4, 12:48].abs().mean()).clamp(0.25, 1.65)
        self.smooth_acid_cut.lerp_(cut_target, 0.12)

        f_env = torch.exp(-t_th_sub * 36.0) * self.smooth_acid_cut
        bass_wave = (
            torch.sin(b_ph) * 0.58
            + torch.sin(2.0 * b_ph) * (0.42 * (0.35 + f_env))
            + torch.sin(3.0 * b_ph) * (0.30 * f_env)
            + torch.sin(4.0 * b_ph) * (0.22 * f_env * f_env)
            + torch.sin(5.0 * b_ph) * (0.14 * f_env * f_env * f_env)
        )
        bass_sig = torch.tanh(bass_wave * b_env * 2.3) * (0.76 * gate)

        # C. Direct 6x120-D Working Memory Field + Brain-Synced Word Delay
        wm_l, wm_r = self._render_direct_6x120d_wm_field(bar_p4, th_p, sidechain, gate, core)
        echo_l, echo_r = self._apply_brain_synced_word_delay(wm_l, wm_r, core, gate)

        mono_foundation = kick_sig + bass_sig
        out_l = mono_foundation * 0.78 + (wm_l + echo_l) * self.wet_mix
        out_r = mono_foundation * 0.78 + (wm_r + echo_r) * self.wet_mix
        self.static_out_stereo.copy_(torch.tanh(torch.stack([out_l, out_r], dim=1) * 1.05) * 0.92)
        return self.static_out_stereo

    @torch.no_grad()
    def process_generator_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        bar_p4, _, th_p = self._advance_independent_delta_theta_clocks_gpu(core)
        gate = torch.maximum(core.coherence_gate, torch.tensor(self.min_gate, device=self.device))
        ones_sc = torch.ones_like(th_p)
        wm_l, wm_r = self._render_direct_6x120d_wm_field(bar_p4, th_p, ones_sc, gate, core)
        echo_l, echo_r = self._apply_brain_synced_word_delay(wm_l, wm_r, core, gate)
        out_l, out_r = wm_l * 0.82 + echo_l, wm_r * 0.82 + echo_r
        self.static_out_stereo.copy_(torch.tanh(torch.stack([out_l, out_r], dim=1) * 1.05) * 0.92)
        return self.static_out_stereo

    @torch.no_grad()
    def process_accompaniment_gpu(self, x_mono_N: torch.Tensor, core: CanonicalJEPAWMCore) -> torch.Tensor:
        N = self.block_size
        bar_p4, _, th_p = self._advance_independent_delta_theta_clocks_gpu(core)
        gate = torch.maximum(core.coherence_gate, torch.tensor(self.min_gate, device=self.device))

        resp_re = torch.mv(self.L_re, x_mono_N).view(NUM_PAIRS, N)
        resp_im = torch.mv(self.L_im, x_mono_N).view(NUM_PAIRS, N)
        y_re = resp_re + self.state_re[:, None] * self.A_re - self.state_im[:, None] * self.A_im
        y_im = resp_im + self.state_re[:, None] * self.A_im + self.state_im[:, None] * self.A_re
        if self.fpga_sim_q15:
            y_re, y_im = quantize_q15(y_re), quantize_q15(y_im)
        self.state_re.copy_(y_re[:, -1])
        self.state_im.copy_(y_im[:, -1])

        g_mag = torch.sqrt((y_re * y_re + y_im * y_im).mean(dim=1) + 1e-8)
        g_energy = g_mag.mean()
        g_onset_now = torch.relu((g_energy - self.g_energy_ema) / (self.g_energy_ema + 5e-4)).clamp(0.0, 3.0)
        self.g_energy_ema.lerp_(g_energy, 0.04)
        self.g_onset_env.copy_(torch.maximum(self.g_onset_env * 0.90, g_onset_now))
        self.g_spec_ema_120.lerp_(g_mag, 0.25)
        g_unit = self.g_spec_ema_120 * torch.rsqrt((self.g_spec_ema_120 * self.g_spec_ema_120).sum() + 1e-6)

        W = self.aud_W_6x120
        phi_120 = (W[1] * 1.6 + W[3] * 1.4) * math.pi
        y_rot = y_re * torch.cos(phi_120)[:, None] - y_im * torch.sin(phi_120)[:, None]

        symp_120 = 0.25 + 2.2 * (self.aud_s_state.abs() + W[2].abs())
        pan_sig = (self.aud_s_state * 3.0 + (W[4] - W[3]) * 2.0).clamp(-1.0, 1.0)
        pan_r, pan_l = 0.5 * (1.0 + pan_sig), 0.5 * (1.0 - pan_sig)
        symp_scale = (2.4 * gate) / math.sqrt(float(NUM_PAIRS))
        symp_lr = torch.mm(torch.stack([symp_120 * pan_l * symp_scale, symp_120 * pan_r * symp_scale], dim=0), y_rot)

        wm_l, wm_r = self._render_direct_6x120d_wm_field(bar_p4, th_p, torch.ones_like(th_p), gate, core)

        wet_l = symp_lr[0] * 0.55 + wm_l * (0.65 + 0.55 * self.g_onset_env)
        wet_r = symp_lr[1] * 0.55 + wm_r * (0.65 + 0.55 * self.g_onset_env)
        echo_l, echo_r = self._apply_brain_synced_word_delay(wet_l, wet_r, core, gate)

        dry_w = 1.0 - self.wet_mix * 0.45
        out_l = x_mono_N * dry_w + (wet_l + echo_l) * self.wet_mix
        out_r = x_mono_N * dry_w + (wet_r + echo_r) * self.wet_mix
        self.static_out_stereo.copy_(torch.tanh(torch.stack([out_l, out_r], dim=1) * 1.05) * 0.90)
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
        vec38 = torch.cat([
            torch.stack([
                core.R_delta,                   # 0
                core.R_theta,                   # 1
                self.smooth_dl_hz,              # 2
                self.smooth_th_hz,              # 3
                core.coherence_gate,            # 4
                core.rms_uv,                    # 5
                torch.norm(core.v_chord_120),   # 6
                torch.norm(core.v_sagitta_120), # 7
                core.v_temp_120.mean(),         # 8
                self.f_root_smooth,             # 9
                core.aperiodic_slope,           # 10
                core.wm_gate_in,                # 11
                core.wm_clear_out,              # 12
                core.prosp_mode,                # 13
                core.wm_lga_deg,                # 14
                core.wm_lgs,                    # 15
                core.rdm_fit_r,                 # 16
                core.wm_hrs,                    # 17
                core.wm_gate_transfer,          # 18
                core.corip_frac,                # 19
                core.wave_rel_cos_bg,           # 20
                core.ping_reactivation,         # 21
                core.ref_gnd_asym,              # 22
                core.sat_count,                 # 23
                core.int_tau_ms,                # 24
                core.nat_freq_hz,               # 25
                core.eog_index,                 # 26
                core.prob_listening,            # 27
                core.aud_track_z,               # 28
                core.aud_lag_ms,                # 29
                core.prob_watching,             # 30
                core.vis_track_z,               # 31
            ]),
            core.region_probs_6,                # 32..37: Oz, Pz, Cz, FCz, F3/F4, Fpz/AFz
        ])
        self.static_stats_38.copy_(vec38)

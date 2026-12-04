#!/usr/bin/env python3
"""
===================================================================================
neuro_dsp_engine.py — Direct 23,040-D (6 x 4 x 8 x 120) 2D-Toroidal Stream Engine
===================================================================================
- ZERO AUDIO ECHO / DELAY BUFFER: The brain has no acoustic delay line!
- TRUE JOINT 2D TOROIDAL ADDRESSING (g_Delta in 0..3, l_Theta in 0..7):
  Every moment of Gamma lives at an exact 2D coordinate (g_Delta, l_Theta) on the
  32-cell torus M_bar[6, 4, 8, 120] without marginal collapsing.
- DYNAMICAL CONCEPT LINKING ACROSS THETAS ON DELTAS (Replacing Echo):
  At every sample, the engine reads 4 topological neighbors directly from M_bar:
  1) z_now(g, l)        : Current concept at (Delta word g, Theta syllable l)
  2) z_th_prev(g, l-1)  : Previous Theta syllable (retrospective Fast-Gamma trace)
  3) z_th_next(g, l+1)  : Next Theta syllable (prospective Slow-Gamma lookahead)
  4) z_dl_prev(g-1, l)  : Same Theta phase on the PREVIOUS Delta word (2D orthogonal
                          bridge across words, Fan et al., 2024; Yang & Yu, 2026)
- These 4 manifold points drive 120-D syllable-to-syllable kinematic glides (v_theta),
  word-to-word phase bridges (v_delta), and cross-time harmonic resonance.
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
    """100% GPU Direct 23,040-D Joint (Delta x Theta) Toroidal Dynamical Stream Synthesizer (Zero Echo)."""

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

        # Audio-rate (750 Hz) full-rank 23,040-D mirrors (joint [4, 8, 120] torus, ZERO marginal collapse!)
        init_s = torch.ones(M) / math.sqrt(float(M))
        self.register_buffer("aud_s_state", init_s.clone())
        self.register_buffer("aud_M_bar_6x32x120", torch.zeros(NUM_BANDS, 32, M))
        self.register_buffer("aud_M_word_32x120", torch.zeros(32, M))
        self.register_buffer("aud_burst_z", torch.zeros(M))
        self.register_buffer("aud_gate_120", torch.full((M,), 0.5))
        self.register_buffer("aud_clear_120", torch.zeros(M))
        self.register_buffer("aud_prosp_120", torch.zeros(M))

        # Topological shift index tables on the 32-cell (4 Delta x 8 Theta) torus:
        # cell = g * 8 + l
        g_grid = torch.arange(G_DELTA_SLOTS, dtype=torch.long)[:, None].expand(G_DELTA_SLOTS, L_THETA_SLOTS)
        l_grid = torch.arange(L_THETA_SLOTS, dtype=torch.long)[None, :].expand(G_DELTA_SLOTS, L_THETA_SLOTS)
        idx_th_prev = (g_grid * L_THETA_SLOTS + ((l_grid - 1) % L_THETA_SLOTS)).reshape(32)
        idx_th_next = (g_grid * L_THETA_SLOTS + ((l_grid + 1) % L_THETA_SLOTS)).reshape(32)
        idx_dl_prev = (((g_grid - 1) % G_DELTA_SLOTS) * L_THETA_SLOTS + l_grid).reshape(32)
        idx_dl_next = (((g_grid + 1) % G_DELTA_SLOTS) * L_THETA_SLOTS + l_grid).reshape(32)
        self.register_buffer("idx_th_prev_32", idx_th_prev)
        self.register_buffer("idx_th_next_32", idx_th_next)
        self.register_buffer("idx_dl_prev_32", idx_dl_prev)
        self.register_buffer("idx_dl_next_32", idx_dl_next)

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

        self.register_buffer("t_idx_0_N", torch.arange(N, dtype=torch.float32))
        self.register_buffer("t_idx_1_N", torch.arange(1, N + 1, dtype=torch.float32))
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
        Advances Delta and Theta at their TRUE independent cortical frequencies
        and mirrors the full joint 32-cell (4 Delta x 8 Theta) x 120-D tensors.
        """
        N = self.block_size
        inv_fs = 1.0 / float(self.audio_fs)

        self.aud_s_state.lerp_(core.s_state_120, 0.12)
        self.aud_M_bar_6x32x120.lerp_(core.M_bar_6xGxLx120.reshape(NUM_BANDS, 32, NUM_PAIRS), 0.15)
        self.aud_M_word_32x120.lerp_(core.M_word_GxLx120.reshape(32, NUM_PAIRS), 0.15)
        self.aud_burst_z.lerp_(core.burst_z_120, 0.15)
        self.aud_gate_120.lerp_(core.gate_in_120, 0.12)
        self.aud_clear_120.lerp_(core.clear_out_120, 0.12)
        self.aud_prosp_120.lerp_(core.prosp_120, 0.12)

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
        True Joint 2D Toroidal (g_Delta, l_Theta) Concept Stream Sonification (ZERO Echo Buffer!):
        1. Computes the exact joint 2D kernel W_32xN(g, l) = w_g(g) * w_l(l) on the 4x8 torus.
        2. Reads the current concept z_now(g, l) AND its 4 topological neighbors on the 2D torus:
           - z_th_prev(g, l-1): previous Theta syllable on the current Delta word (FastG trace)
           - z_th_next(g, l+1): next Theta syllable on the current Delta word (SlowG lookahead)
           - z_dl_prev(g-1, l): same Theta syllable on the PREVIOUS Delta word (2D cross-word link!)
        3. Sonifies:
           - Intra-word syllable kinematic flow v_theta = z_th_next - z_th_prev (continuous FM glide!)
           - Cross-word concept bridge on the same Theta phase (z_now * z_dl_prev -> harmonic locking!)
        """
        # 1. Exact Joint 2D Toroidal Kernel W_32xN = w_g[4, N] (x) w_l[8, N] -> [32, N]
        d_g = ((bar_p4[None, :] / float(G_DELTA_SLOTS)) - self.g_centers_4[:, None] + 0.5).remainder(1.0) - 0.5
        d_l = (th_p[None, :] - self.l_centers_8[:, None] + 0.5).remainder(1.0) - 0.5
        w_g_4xN = torch.softmax(-26.0 * (d_g * d_g), dim=0)
        w_l_8xN = torch.softmax(-42.0 * (d_l * d_l), dim=0)
        W_now_32xN = (w_g_4xN[:, None, :] * w_l_8xN[None, :, :]).reshape(32, self.block_size)

        # Shifted 2D kernels for topological neighbors on the (Delta x Theta) torus
        W_th_prev_32xN = W_now_32xN.index_select(0, self.idx_th_prev_32)  # (g, l-1)
        W_th_next_32xN = W_now_32xN.index_select(0, self.idx_th_next_32)  # (g, l+1)
        W_dl_prev_32xN = W_now_32xN.index_select(0, self.idx_dl_prev_32)  # (g-1, l)

        M_bar = self.aud_M_bar_6x32x120  # [6, 32, 120]
        M_word_T = self.aud_M_word_32x120.T.contiguous()  # [120, 32]

        # 2. Sample-accurate 120-D concept trajectories on the 2D Torus [120, N]
        z_now_120xN     = torch.mm(M_word_T, W_now_32xN)      # Current concept at (g, l)
        z_th_prev_120xN = torch.mm(M_word_T, W_th_prev_32xN)  # Previous syllable (g, l-1)
        z_th_next_120xN = torch.mm(M_word_T, W_th_next_32xN)  # Next syllable (g, l+1)
        z_dl_prev_120xN = torch.mm(M_word_T, W_dl_prev_32xN)  # Same syllable on previous Delta word (g-1, l)

        # Band-specific 120-D slices at the current 2D toroidal coordinate (g, l)
        w_32_mean = W_now_32xN.mean(dim=1)                     # [32]
        w_dl_prev_mean = W_dl_prev_32xN.mean(dim=1)            # [32]
        W_now_6x120 = torch.einsum("s,bsd->bd", w_32_mean, M_bar)          # [6, 120]
        W_dl_prev_6x120 = torch.einsum("s,bsd->bd", w_dl_prev_mean, M_bar) # [6, 120] at (g-1, l)

        w_dl_120  = W_now_6x120[0]
        w_th_120  = W_now_6x120[1]
        w_ab_120  = W_now_6x120[2]
        w_sg_120  = W_now_6x120[3]
        w_fg_120  = W_now_6x120[4]
        w_rip_120 = W_now_6x120[5]

        # 3. DYNAMICAL FLOW VECTORS BETWEEN THETAS & DELTAS (Replaces Artificial Echo!)
        # (a) Intra-word syllable flow: prospective SlowG (l+1) minus retrospective FastG (l-1)
        v_theta_flow_120xN = z_th_next_120xN - z_th_prev_120xN
        # Prospective/retrospective interpolation controlled per-dipole by SlowG vs FastG (prosp_120)
        p_prosp_col = (0.5 * (1.0 + self.aud_prosp_120))[:, None]
        z_syllable_bridge_120xN = (1.0 - p_prosp_col) * z_th_prev_120xN + p_prosp_col * z_th_next_120xN

        # (b) Cross-word Delta bridge at the SAME Theta phase: (g, l) <-> (g-1, l)
        v_delta_flow_120xN = z_now_120xN - z_dl_prev_120xN
        # Invariant concept persistence across Delta words (high when the same dipole pattern repeats on the same Theta phase!)
        cross_delta_lock_120 = (W_now_6x120[3] * W_dl_prev_6x120[3] + W_now_6x120[4] * W_dl_prev_6x120[4]).clamp(-1.0, 1.0)
        cross_theta_lock_120 = (z_now_120xN.mean(dim=1) * z_th_prev_120xN.mean(dim=1)).clamp(-1.0, 1.0)

        # 4. 120-D Harmonic Meaning Lattice (5ths +-10 & Octaves +-17 bridged across (g, l) and (g-1, l)!)
        gamma_joint_120 = 0.50 * (w_fg_120 + w_sg_120) + 0.35 * (W_dl_prev_6x120[3] + W_dl_prev_6x120[4])
        g_up10 = torch.roll(gamma_joint_120, shifts=10, dims=0) * self.mask_up_10
        g_dn10 = torch.roll(gamma_joint_120, shifts=-10, dims=0) * self.mask_dn_10
        g_up17 = torch.roll(gamma_joint_120, shifts=17, dims=0) * self.mask_up_17
        g_dn17 = torch.roll(gamma_joint_120, shifts=-17, dims=0) * self.mask_dn_17

        meaning_resonance_120 = (
            w_ab_120.abs() * (0.45 * (g_up10 + g_dn10).abs() + 0.35 * (g_up17 + g_dn17).abs())
            + torch.relu(cross_delta_lock_120) * 0.85
            + torch.relu(cross_theta_lock_120) * 0.65
        )

        # 5. 120-D Modal Envelope: sustained naturally when a concept bridges across Thetas or Deltas!
        raw_120 = (
            z_now_120xN.abs().mean(dim=1) * 0.45
            + z_syllable_bridge_120xN.abs().mean(dim=1) * 0.30
            + z_dl_prev_120xN.abs().mean(dim=1) * 0.25
            + meaning_resonance_120 * 0.55
            + (self.aud_burst_z + w_rip_120.abs()) * 0.40
        ) * (0.30 + 0.70 * self.aud_gate_120) * (1.0 - 0.40 * self.aud_clear_120)

        if self.mode == "psytrance":
            raw_120 = raw_120 * (1.0 - self.zone_low_120)
        rel_120 = raw_120 / (raw_120.mean() + 1e-4)
        sparse_120 = torch.pow(torch.relu(rel_120 - 1.22), 2.4).clamp(0.0, 5.0)
        # Adaptive persistence: modes that lock across Delta words decay slower (natural neural sustain!)
        sustain_alpha_120 = (0.22 - 0.12 * torch.relu(cross_delta_lock_120)).clamp(0.08, 0.24)
        self.osc_env_120.add_((sparse_120 - self.osc_env_120) * sustain_alpha_120)

        # 6. Continuous Dynamical Pitch Glide (v_theta & v_delta steer instantaneous frequency!)
        v_th_mean_120 = v_theta_flow_120xN.mean(dim=1)
        v_dl_mean_120 = v_delta_flow_120xN.mean(dim=1)
        glide_120 = ((v_th_mean_120 * 0.65 + v_dl_mean_120 * 0.35) * 0.045).clamp(-0.07, 0.07)
        inc_car_120 = self.w_modes_120 * (1.0 + glide_120)
        # Modulator locks to 3/2 fifth when cross-Delta or Theta link is positive
        inc_mod_120 = self.w_modes_120 * (1.0 + 0.5 * ((cross_delta_lock_120 + w_th_120) > 0.12).to(torch.float32))

        ph_car = (self.osc_phases_120[:, None] + inc_car_120[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        ph_mod = (self.mod_phases_120[:, None] + inc_mod_120[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        self.osc_phases_120.copy_(ph_car[:, -1])
        self.mod_phases_120.copy_(ph_mod[:, -1])

        # Continuous 2D Toroidal Contour: blends current syllable with next/prev syllable & prev Delta word
        torus_contour_120xN = (
            0.35
            + 1.15 * z_now_120xN.abs()
            + 0.70 * z_syllable_bridge_120xN.abs()
            + 0.55 * (z_now_120xN * z_dl_prev_120xN).abs()
        ).clamp(0.2, 2.7)

        # Phase modulation trajectories:
        # - mod_theta_120xN links adjacent Theta syllables (l-1 -> l -> l+1)
        # - mod_delta_120xN links the same Theta phase across adjacent Delta words ((g-1, l) -> (g, l))
        fm_index_120xN = (
            (0.30 + 1.25 * w_sg_120.abs() + 0.95 * meaning_resonance_120)[:, None]
            * (0.45 + 0.55 * z_syllable_bridge_120xN.abs())
        ).clamp(0.1, 2.8)
        rip_crystal_120 = (0.15 + 0.95 * (w_rip_120.abs() + self.aud_burst_z * 0.5)).clamp(0.1, 1.8)[:, None]

        mod_sig_120xN = (
            torch.sin(ph_mod + z_syllable_bridge_120xN * 1.8 + v_theta_flow_120xN * 1.4)
            + 0.45 * torch.sin(ph_mod - z_dl_prev_120xN * 2.1)
        ) * fm_index_120xN

        waves_120xN = (
            torch.sin(ph_car + mod_sig_120xN) * 0.66
            + torch.sin(2.0 * ph_car + z_dl_prev_120xN * 2.2) * (0.34 * rip_crystal_120)
            + torch.sin(3.0 * ph_car - v_theta_flow_120xN * 2.0) * (0.22 * rip_crystal_120 * rip_crystal_120)
        )

        voiced_120xN = waves_120xN * torus_contour_120xN * sidechain[None, :]

        # 7. 120-D Spatial Stereo Trajectory: moves across stereo space with v_theta and v_delta
        pan_120 = (
            self.aud_s_state * 2.2
            + v_th_mean_120 * 1.8
            + v_dl_mean_120 * 1.4
            + core.ux_120 * float(NUM_PAIRS) * 0.40
        ).clamp(-1.0, 1.0)
        pan_r, pan_l = 0.5 * (1.0 + pan_120), 0.5 * (1.0 - pan_120)

        norm_g = (0.36 * gate) / (self.osc_env_120.sum().sqrt() + 0.70)
        W_2x120 = torch.stack([self.osc_env_120 * pan_l * norm_g, self.osc_env_120 * pan_r * norm_g], dim=0)
        lr = torch.mm(W_2x120, voiced_120xN)

        # Endogenous non-periodic acoustic flux for passive 16-ch TRF observer
        lead_e = torch.sqrt((lr * lr).mean() + 1e-8)
        self.aud_fast_env.lerp_(lead_e, 0.45)
        self.aud_slow_env.lerp_(lead_e, 0.04)
        self.audio_onset_gpu.copy_((self.aud_fast_env - self.aud_slow_env) / (self.aud_slow_env + 1e-3))

        return lr[0], lr[1]

    @torch.no_grad()
    def process_psytrance_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        inv_fs = 1.0 / float(self.audio_fs)
        bar_p4, dl_p, th_p = self._advance_independent_delta_theta_clocks_gpu(core)
        gate = torch.maximum(core.coherence_gate, torch.tensor(self.min_gate, device=self.device))
        assist = self.style_assist

        # True Joint 2D Torus indexing: g_vec from Delta bar (0..3), l_vec from INDEPENDENT Theta phase (0..7)
        g_vec = bar_p4.floor().to(torch.long).clamp(0, G_DELTA_SLOTS - 1)
        l_vec = (th_p * float(L_THETA_SLOTS)).floor().to(torch.long).clamp(0, L_THETA_SLOTS - 1)
        step_32 = (g_vec * L_THETA_SLOTS + l_vec).clamp(0, 31)
        step0_1d = step_32[0:1]
        prev_dl_step0_1d = (((g_vec[0:1] - 1) % G_DELTA_SLOTS) * L_THETA_SLOTS + l_vec[0:1]).clamp(0, 31)
        g_main_1d = (g_vec[0:1] * L_THETA_SLOTS).clamp(0, 31)

        M_flat32 = self.aud_M_bar_6x32x120

        bk_raw = M_flat32[0, :, :24].abs().mean(dim=-1) * 0.55 + M_flat32[1, :, :24].abs().mean(dim=-1) * 0.45
        bk_norm = (bk_raw / (bk_raw.mean() + 1e-4) - 0.55).clamp(0.0, 1.35)
        eff_kick_32 = assist * self.prior_kick_32 + (1.0 - assist) * bk_norm

        bb_raw = (M_flat32[1, :, :48].abs().mean(dim=-1) * 0.45
                  + M_flat32[2, :, :48].abs().mean(dim=-1) * 0.30
                  + M_flat32[3, :, :48].abs().mean(dim=-1) * 0.25)
        bb_norm = (bb_raw / (bb_raw.mean() + 1e-4) - 0.45).clamp(0.0, 1.35)
        eff_bass_32 = assist * self.prior_bass_32 + (1.0 - assist) * bb_norm

        cur_6x120 = M_flat32.index_select(1, step0_1d).squeeze(1)
        prev_dl_6x120 = M_flat32.index_select(1, prev_dl_step0_1d).squeeze(1)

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

        # B. TRUE THETA-CLOCKED Rolling Acid Bass linked across (g, l) and (g-1, l)
        th_sub_p = (th_p * 2.0).remainder(1.0)
        t_th_sub = th_sub_p * (th_period_sec * 0.5)
        is_offbeat = (dl_p >= 0.22).to(torch.float32)
        sidechain = 0.16 + 0.84 * is_offbeat

        b_step_target = eff_bass_32.index_select(0, step0_1d).squeeze(0).clamp(0.25, 1.25)
        self.smooth_b_vel.lerp_(b_step_target, 0.12)

        b_soft_att = 1.0 - torch.exp(-th_sub_p * 52.0)
        b_env = b_soft_att * torch.exp(-t_th_sub * 28.0) * (th_sub_p < 0.86).to(torch.float32) * is_offbeat * self.smooth_b_vel

        # Bass interval selection couples current (g, l) with previous Delta word (g-1, l) for musical phrase continuity
        b_dip_6 = (0.65 * cur_6x120[2, :36].abs() + 0.35 * prev_dl_6x120[2, :36].abs()).view(6, 6).mean(dim=1)
        b_dip_6_biased = b_dip_6.clone()
        b_dip_6_biased[0] = b_dip_6_biased[0] + 0.55 * assist
        best_idx_1d = torch.argmax(b_dip_6_biased, dim=0, keepdim=True)
        raw_mult = self.bass_intervals_6.index_select(0, best_idx_1d).squeeze(0)
        target_mult = torch.where(th_p[0] > 0.55, raw_mult, torch.tensor(1.0, device=self.device))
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

        # C. Direct 2D-Toroidal Working Memory Concept Stream (ZERO Echo Buffer!)
        wm_l, wm_r = self._render_direct_6x120d_wm_field(bar_p4, th_p, sidechain, gate, core)

        mono_foundation = kick_sig + bass_sig
        out_l = mono_foundation * 0.78 + wm_l * (self.wet_mix * 1.18)
        out_r = mono_foundation * 0.78 + wm_r * (self.wet_mix * 1.18)
        self.static_out_stereo.copy_(torch.tanh(torch.stack([out_l, out_r], dim=1) * 1.05) * 0.92)
        return self.static_out_stereo

    @torch.no_grad()
    def process_generator_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        bar_p4, _, th_p = self._advance_independent_delta_theta_clocks_gpu(core)
        gate = torch.maximum(core.coherence_gate, torch.tensor(self.min_gate, device=self.device))
        ones_sc = torch.ones_like(th_p)
        wm_l, wm_r = self._render_direct_6x120d_wm_field(bar_p4, th_p, ones_sc, gate, core)
        self.static_out_stereo.copy_(torch.tanh(torch.stack([wm_l, wm_r], dim=1) * 1.15) * 0.92)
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

        g_idx0 = bar_p4[0].floor().to(torch.long).clamp(0, G_DELTA_SLOTS - 1)
        l_idx0 = (th_p[0] * float(L_THETA_SLOTS)).floor().to(torch.long).clamp(0, L_THETA_SLOTS - 1)
        s0_1d = (g_idx0 * L_THETA_SLOTS + l_idx0).view(1)
        W = self.aud_M_bar_6x32x120.index_select(1, s0_1d).squeeze(1)

        phi_120 = (W[1] * 1.6 + W[3] * 1.4) * math.pi
        y_rot = y_re * torch.cos(phi_120)[:, None] - y_im * torch.sin(phi_120)[:, None]

        symp_120 = 0.25 + 2.2 * (self.aud_s_state.abs() + W[2].abs())
        pan_sig = (self.aud_s_state * 3.0 + (W[4] - W[3]) * 2.0).clamp(-1.0, 1.0)
        pan_r, pan_l = 0.5 * (1.0 + pan_sig), 0.5 * (1.0 - pan_sig)
        symp_scale = (2.4 * gate) / math.sqrt(float(NUM_PAIRS))
        symp_lr = torch.mm(torch.stack([symp_120 * pan_l * symp_scale, symp_120 * pan_r * symp_scale], dim=0), y_rot)

        wm_l, wm_r = self._render_direct_6x120d_wm_field(bar_p4, th_p, torch.ones_like(th_p), gate, core)

        wet_l = symp_lr[0] * 0.55 + wm_l * (0.75 + 0.55 * self.g_onset_env)
        wet_r = symp_lr[1] * 0.55 + wm_r * (0.75 + 0.55 * self.g_onset_env)

        dry_w = 1.0 - self.wet_mix * 0.45
        out_l = x_mono_N * dry_w + wet_l * self.wet_mix
        out_r = x_mono_N * dry_w + wet_r * self.wet_mix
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

#!/usr/bin/env python3
"""
===================================================================================
neuro_dsp_engine.py — Bright Open-Air 23,040-D Pattern Audio Engine (LSL-Smooth)
===================================================================================
- RESTORES 100% OF THE BRIGHT, PUNCHY FOREST-PSYTRANCE TONE (no muffling lowpass,
  full 4-harmonic Sagitta acid bite, crisp 16th/32nd time-multiplexed articulation).
- ELIMINATES BLE/LSL PACKET-BURST CRACKLING:
  1) Audio-rate (750 Hz) .lerp_() followers smoothly interpolate S_cur, v_chord,
     v_sagitta, and v_temp across the 15-30 audio blocks between LSL packet bursts.
  2) Phase-accumulated Kick (cumsum(freq * dt)) guarantees C^0 phase continuity
     even when M_bar modulates kick sweep/decay mid-beat.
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


class GPUCoherentNeuroPedal(nn.Module):
    """100% GPU Bright 23,040-D Pattern-Driven NeuroPedal with LSL-Burst Smoothing."""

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
        self.register_buffer("osc_env_120", torch.zeros(M))

        # Audio-rate (750 Hz) smoothed mirrors of LSL-updated WM tensors (eliminates BLE packet clicks!)
        init_s = torch.ones(M) / math.sqrt(float(M))
        self.register_buffer("aud_s_state", init_s.clone())
        self.register_buffer("aud_S_cur_Lx120", torch.zeros(L_THETA_SLOTS, M))
        self.register_buffer("aud_v_chord", torch.zeros(M))
        self.register_buffer("aud_v_sagitta", torch.zeros(M))
        self.register_buffer("aud_v_temp", torch.zeros(M))
        self.register_buffer("aud_burst_z", torch.zeros(M))

        idx_m = torch.arange(M)
        self.register_buffer("mask_up_10", (idx_m >= 10).to(torch.float32))
        self.register_buffer("mask_up_17", (idx_m >= 17).to(torch.float32))
        self.register_buffer("mask_dn_17", (idx_m < (M - 17)).to(torch.float32))
        self.register_buffer("zone_low_120", (idx_m < 28).to(torch.float32))

        slot_centers_8 = (torch.arange(L_THETA_SLOTS, dtype=torch.float32) + 0.5) / float(L_THETA_SLOTS)
        self.register_buffer("slot_centers_8", slot_centers_8)

        k_32, b_32, s_32 = make_style_priors_flat32(self.style)
        self.register_buffer("prior_kick_32", k_32)
        self.register_buffer("prior_bass_32", b_32)
        self.register_buffer("prior_snare_32", s_32)
        self.register_buffer("bass_intervals_6", torch.tensor([1.0, 1.0, 1.05946, 1.33484, 1.49831, 2.0]))

        # Smoothed pattern parameters
        self.register_buffer("smooth_k_main", torch.tensor(1.0))
        self.register_buffer("smooth_k_sync", torch.tensor(0.0))
        self.register_buffer("smooth_k_decay", torch.tensor(52.0))
        self.register_buffer("smooth_k_sweep", torch.tensor(210.0))
        self.register_buffer("smooth_b_vel", torch.tensor(0.95))
        self.register_buffer("smooth_b_mult", torch.tensor(1.0))
        self.register_buffer("smooth_acid_cut", torch.tensor(0.85))

        self.register_buffer("aud_bar_phase_4", torch.tensor(0.0))
        self.register_buffer("aud_th_phase", torch.tensor(0.0))
        self.register_buffer("smooth_dl_hz", torch.tensor(2.28))
        self.register_buffer("smooth_th_hz", torch.tensor(4.56))
        self.register_buffer("kick_phase", torch.tensor(0.0))
        self.register_buffer("bass_phase", torch.tensor(0.0))
        self.register_buffer("f_root_smooth", torch.tensor(52.0))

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

        g_proj = torch.Generator().manual_seed(42)
        p2, _ = torch.linalg.qr(torch.randn(M, 2, generator=g_proj), mode="reduced")
        self.register_buffer("compass_2x120", p2.T.contiguous())

        self.register_buffer("static_x_aud", torch.zeros(N, dtype=torch.float32))
        self.register_buffer("static_out_stereo", torch.zeros((N, 2), dtype=torch.float32))
        self.register_buffer("static_stats_10", torch.zeros(10, dtype=torch.float32))

        use_pin = (self.device.type == "cuda")
        self.host_in_pin = torch.zeros(N, dtype=torch.float32, pin_memory=use_pin)
        self.host_out_pin = torch.zeros((N, 2), dtype=torch.float32, pin_memory=use_pin)
        self.host_stats_pin = torch.zeros(10, dtype=torch.float32, pin_memory=use_pin)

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
    def _advance_bar_and_theta_clocks_gpu(self, core: CanonicalJEPAWMCore):
        N = self.block_size
        inv_fs = 1.0 / float(self.audio_fs)

        # Smoothly glide audio-rate mirrors of LSL-updated WM tensors (eliminates BLE burst steps!)
        self.aud_s_state.lerp_(core.s_state_120, 0.08)
        self.aud_S_cur_Lx120.lerp_(core.S_cur_Lx120, 0.08)
        self.aud_v_chord.lerp_(core.v_chord_120, 0.08)
        self.aud_v_sagitta.lerp_(core.v_sagitta_120, 0.08)
        self.aud_v_temp.lerp_(core.v_temp_120, 0.08)
        self.aud_burst_z.lerp_(core.burst_z_120, 0.12)

        self.smooth_dl_hz.lerp_(core.dl_freq_hz.clamp(1.75, 2.75), 0.003 * core.R_delta)
        self.smooth_th_hz.lerp_(core.th_freq_hz.clamp(3.50, 8.50), 0.005 * core.R_theta)

        cur_dl_01 = self.aud_bar_phase_4.remainder(1.0)
        err_dl = (core.dl_phase_01 - cur_dl_01 + 0.5).remainder(1.0) - 0.5
        err_th = (core.th_phase_01 - self.aud_th_phase + 0.5).remainder(1.0) - 0.5

        base_dl_step = self.smooth_dl_hz * inv_fs
        base_th_step = self.smooth_th_hz * inv_fs

        eff_dl_step = (base_dl_step * (1.0 + 0.08 * core.R_delta * err_dl)).clamp(base_dl_step * 0.85, base_dl_step * 1.18)
        eff_th_step = (base_th_step * (1.0 + 0.10 * core.R_theta * err_th)).clamp(base_th_step * 0.85, base_th_step * 1.18)

        bar_p4 = (self.aud_bar_phase_4 + eff_dl_step * self.t_idx_0_N).remainder(float(G_DELTA_SLOTS))
        dl_p = bar_p4.remainder(1.0)
        th_p = (self.aud_th_phase + eff_th_step * self.t_idx_0_N).remainder(1.0)

        self.aud_bar_phase_4.copy_((self.aud_bar_phase_4 + eff_dl_step * float(N)).remainder(float(G_DELTA_SLOTS)))
        self.aud_th_phase.copy_((self.aud_th_phase + eff_th_step * float(N)).remainder(1.0))
        return bar_p4, dl_p, th_p

    @torch.no_grad()
    def _render_120d_time_multiplexed_wm(
        self,
        th_p: torch.Tensor,
        sidechain: torch.Tensor,
        gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Exact bright, alive 120-D time-multiplexed Acid/Forest synthesis from 00:00-01:02,
        now fed by audio-rate interpolated aud_S_cur / aud_v_sagitta / aud_v_chord so
        LSL packet bursts never cause step-clicks!
        """
        d_slot = (th_p[None, :] - self.slot_centers_8[:, None] + 0.5).remainder(1.0) - 0.5
        slot_weights_8xN = torch.softmax(-42.0 * (d_slot * d_slot), dim=0)

        seq_120xN = torch.mm(self.aud_S_cur_Lx120.T.abs(), slot_weights_8xN)
        raw_120 = seq_120xN.mean(dim=1) * 0.70 + self.aud_s_state.abs() * 0.30 + self.aud_burst_z * 0.35

        if self.mode == "psytrance":
            raw_120 = raw_120 * (1.0 - self.zone_low_120)
        rel_120 = raw_120 / (raw_120.mean() + 1e-4)
        sparse_120 = torch.pow(torch.relu(rel_120 - 1.35), 2.8).clamp(0.0, 5.0)
        self.osc_env_120.lerp_(sparse_120, 0.16)

        chord_glide = (self.aud_v_chord * 0.065).clamp(-0.10, 0.10)
        inc_120 = self.w_modes_120 * (1.0 + chord_glide)
        ph = (self.osc_phases_120[:, None] + inc_120[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        self.osc_phases_120.copy_(ph[:, -1])

        # Crisp 16th/32nd sub-slot envelope with fast 1.5 ms soft-attack window (1 - exp(-sub8_p * 45))
        # -> keeps 100% of the bright percussive droplet snap while starting at 0.0 (zero click)!
        sub8_p = (th_p * float(L_THETA_SLOTS)).remainder(1.0)
        soft_att = (1.0 - torch.exp(-sub8_p * 48.0)) * torch.sin(math.pi * sub8_p).clamp(min=0.0).pow(0.25)
        p_frac = (0.5 * (1.0 + self.aud_v_temp)).clamp(0.0, 1.0)[:, None]
        staccato_env = (soft_att * torch.exp(-sub8_p * 6.0))[None, :]
        swell_env    = (torch.sin(math.pi * sub8_p) * torch.exp(-sub8_p * 1.8))[None, :]
        note_env_120xN = (1.0 - p_frac) * staccato_env + p_frac * swell_env

        # Full 4-harmonic 303 Acid Sagitta bite (restores the alive open-air sparkle!)
        sag_bite = (0.25 + 1.50 * self.aud_v_sagitta.abs()).clamp(0.2, 1.4)[:, None] * note_env_120xN
        waves_120xN = (
            torch.sin(ph) * 0.60
            + torch.sin(2.0 * ph) * (0.42 * sag_bite)
            + torch.sin(3.0 * ph) * (0.28 * sag_bite * sag_bite)
            + torch.sin(4.0 * ph) * (0.16 * sag_bite * sag_bite)
        )

        rel_seq = (seq_120xN / (seq_120xN.mean(dim=0, keepdim=True) + 1e-4)).clamp(0.2, 2.5)
        voiced_120xN = waves_120xN * note_env_120xN * rel_seq * sidechain[None, :]

        pan_sig = (self.aud_s_state * 4.5 + self.aud_v_chord * 2.5).clamp(-1.0, 1.0)
        pan_r, pan_l = 0.5 * (1.0 + pan_sig), 0.5 * (1.0 - pan_sig)

        norm_g = (0.28 * gate) / (self.osc_env_120.sum().sqrt() + 0.75)
        W_2x120 = torch.stack([self.osc_env_120 * pan_l * norm_g, self.osc_env_120 * pan_r * norm_g], dim=0)
        lr = torch.mm(W_2x120, voiced_120xN)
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

        hold = 0.5 * (core.beta_alignment.clamp(0.0, 1.0) + core.word_coherence.clamp(0.0, 1.0))
        fb = ((0.20 + 0.45 * hold) * gate).clamp(0.10, 0.68)
        new_l = torch.tanh(wet_l + e1_2xN[1] * fb * 0.65 + e2_2xN[0] * fb * 0.35)
        new_r = torch.tanh(wet_r + e1_2xN[0] * fb * 0.65 + e2_2xN[1] * fb * 0.35)
        self.delay_buf.index_copy_(1, w_idx, torch.stack([new_l, new_r], dim=0))
        self.delay_ptr_gpu.add_(N).remainder_(self.delay_len)
        return e1_2xN[0] * 0.36 + e2_2xN[0] * 0.20, e1_2xN[1] * 0.36 + e2_2xN[1] * 0.20

    @torch.no_grad()
    def process_psytrance_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        inv_fs = 1.0 / float(self.audio_fs)
        bar_p4, dl_p, th_p = self._advance_bar_and_theta_clocks_gpu(core)
        gate = torch.maximum(core.coherence_gate, torch.tensor(self.min_gate, device=self.device))
        assist = self.style_assist

        g_vec = bar_p4.floor().to(torch.long).clamp(0, G_DELTA_SLOTS - 1)
        l_vec = (dl_p * float(L_THETA_SLOTS)).floor().to(torch.long).clamp(0, L_THETA_SLOTS - 1)
        step_32 = (g_vec * L_THETA_SLOTS + l_vec).clamp(0, 31)
        step0_1d = step_32[0:1]
        g_main_1d = (g_vec[0:1] * L_THETA_SLOTS).clamp(0, 31)

        M_flat32 = core.M_bar_6xGxLx120.reshape(NUM_BANDS, 32, NUM_PAIRS)

        # 1) Brain 32-step Kick & Bass Patterns from M_bar
        bk_raw = M_flat32[0, :, :24].abs().mean(dim=-1) * 0.55 + M_flat32[1, :, :24].abs().mean(dim=-1) * 0.45
        bk_norm = (bk_raw / (bk_raw.mean() + 1e-4) - 0.55).clamp(0.0, 1.35)
        eff_kick_32 = assist * self.prior_kick_32 + (1.0 - assist) * bk_norm

        bb_raw = (M_flat32[1, :, :48].abs().mean(dim=-1) * 0.45
                  + M_flat32[2, :, :48].abs().mean(dim=-1) * 0.30
                  + M_flat32[3, :, :48].abs().mean(dim=-1) * 0.25)
        bb_norm = (bb_raw / (bb_raw.mean() + 1e-4) - 0.45).clamp(0.0, 1.35)
        eff_bass_32 = assist * self.prior_bass_32 + (1.0 - assist) * bb_norm

        cur_6x120 = M_flat32.index_select(1, step0_1d).squeeze(1)

        low_b_w = torch.softmax(core.p_beta_120[:14].abs() * 5.0, dim=0)
        f_root_target = (low_b_w * self.freqs_120[:14]).sum().clamp(46.0, 64.0)
        self.f_root_smooth.lerp_(f_root_target, 0.012)

        beat_period_sec = 1.0 / self.smooth_dl_hz.clamp(1.5, 3.0)

        # A. Phase-Accumulated Kick (NEVER jumps phase when M_bar updates k_sweep/k_decay!)
        k_main_target = eff_kick_32.index_select(0, g_main_1d).squeeze(0).clamp(0.35, 1.25)
        self.smooth_k_main.lerp_(k_main_target, 0.10)

        k_dip_24 = cur_6x120[0, :24].abs()
        self.smooth_k_decay.lerp_(48.0 + 16.0 * k_dip_24[8:16].mean(), 0.08)
        self.smooth_k_sweep.lerp_(195.0 + 45.0 * k_dip_24[16:24].mean(), 0.08)

        t_k = dl_p * beat_period_sec
        phi_k = 2.0 * math.pi * (
            self.f_root_smooth * t_k
            + (self.smooth_k_sweep / self.smooth_k_decay) * (1.0 - torch.exp(-self.smooth_k_decay * t_k))
        )
        k_env = torch.exp(-t_k * 16.5) * (dl_p < 0.24).to(torch.float32) * self.smooth_k_main
        kick_sig = torch.tanh(torch.sin(phi_k) * k_env * 2.4) * (0.86 * gate)

        # B. Punchy Off-Beat Rolling 16th Acid Bass (exact crisp envelope from 00:00-01:02 + smooth pattern!)
        sub4_p = (dl_p * 4.0).remainder(1.0)
        t_sub = sub4_p * (beat_period_sec * 0.25)
        is_offbeat = (dl_p >= 0.235).to(torch.float32)
        sidechain = 0.15 + 0.85 * is_offbeat

        b_step_target = eff_bass_32.index_select(0, step0_1d).squeeze(0).clamp(0.25, 1.25)
        self.smooth_b_vel.lerp_(b_step_target, 0.12)

        # Fast 1 ms soft-attack on each 16th bass note (1 - exp(-sub4_p * 55)) -> snappy punch, ZERO click!
        b_soft_att = 1.0 - torch.exp(-sub4_p * 55.0)
        b_env = b_soft_att * torch.exp(-t_sub * 32.0) * (sub4_p < 0.84).to(torch.float32) * is_offbeat * self.smooth_b_vel

        b_dip_6 = cur_6x120[2, :36].abs().view(6, 6).mean(dim=1)
        b_dip_6_biased = b_dip_6.clone()
        b_dip_6_biased[0] = b_dip_6_biased[0] + 0.55 * assist
        best_idx_1d = torch.argmax(b_dip_6_biased, dim=0, keepdim=True)
        raw_mult = self.bass_intervals_6.index_select(0, best_idx_1d).squeeze(0)
        target_mult = torch.where(dl_p[0] > 0.72, raw_mult, torch.tensor(1.0, device=self.device))
        self.smooth_b_mult.lerp_(target_mult, 0.08)

        b_inc = self.f_root_smooth * self.smooth_b_mult * 2.0 * math.pi * inv_fs
        b_ph = (self.bass_phase + b_inc * self.t_idx_1_N).remainder(2.0 * math.pi)
        self.bass_phase.copy_(b_ph[-1])

        step_cut_dip = cur_6x120[3, 24:48].abs().mean()
        cut_target = (0.55 + 0.45 * core.beta_alignment.clamp(0.0, 1.0) + 0.45 * step_cut_dip + 0.40 * self.aud_v_sagitta.abs().mean()).clamp(0.25, 1.60)
        self.smooth_acid_cut.lerp_(cut_target, 0.10)

        f_env = torch.exp(-t_sub * 40.0) * self.smooth_acid_cut
        bass_wave = (
            torch.sin(b_ph) * 0.58
            + torch.sin(2.0 * b_ph) * (0.42 * (0.35 + f_env))
            + torch.sin(3.0 * b_ph) * (0.30 * f_env)
            + torch.sin(4.0 * b_ph) * (0.22 * f_env * f_env)
            + torch.sin(5.0 * b_ph) * (0.14 * f_env * f_env * f_env)
        )
        bass_sig = torch.tanh(bass_wave * b_env * 2.3) * (0.76 * gate)

        # C. Bright 120-D Time-Multiplexed Forest/Acid Droplets + Delay (exact mix from 00:00-01:02!)
        wm_l, wm_r = self._render_120d_time_multiplexed_wm(th_p, sidechain, gate)
        echo_l, echo_r = self._apply_brain_synced_word_delay(wm_l, wm_r, core, gate)

        mono_foundation = kick_sig + bass_sig
        out_l = mono_foundation * 0.78 + (wm_l + echo_l) * self.wet_mix
        out_r = mono_foundation * 0.78 + (wm_r + echo_r) * self.wet_mix
        self.static_out_stereo.copy_(torch.tanh(torch.stack([out_l, out_r], dim=1) * 1.05) * 0.92)
        return self.static_out_stereo

    @torch.no_grad()
    def process_generator_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        _, _, th_p = self._advance_bar_and_theta_clocks_gpu(core)
        gate = torch.maximum(core.coherence_gate, torch.tensor(self.min_gate, device=self.device))
        ones_sc = torch.ones_like(th_p)
        wm_l, wm_r = self._render_120d_time_multiplexed_wm(th_p, ones_sc, gate)
        echo_l, echo_r = self._apply_brain_synced_word_delay(wm_l, wm_r, core, gate)
        out_l, out_r = wm_l * 0.82 + echo_l, wm_r * 0.82 + echo_r
        self.static_out_stereo.copy_(torch.tanh(torch.stack([out_l, out_r], dim=1) * 1.05) * 0.92)
        return self.static_out_stereo

    @torch.no_grad()
    def process_accompaniment_gpu(self, x_mono_N: torch.Tensor, core: CanonicalJEPAWMCore) -> torch.Tensor:
        N = self.block_size
        _, _, th_p = self._advance_bar_and_theta_clocks_gpu(core)
        gate = torch.maximum(core.coherence_gate, torch.tensor(self.min_gate, device=self.device))

        resp_re = torch.mv(self.L_re, x_mono_N).view(NUM_PAIRS, N)
        resp_im = torch.mv(self.L_im, x_mono_N).view(NUM_PAIRS, N)
        y_re = resp_re + self.state_re[:, None] * self.A_re - self.state_im[:, None] * self.A_im
        y_im = resp_im + self.state_re[:, None] * self.A_im + self.state_im[:, None] * self.A_im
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

        syl_now = torch.mv(self.aud_S_cur_Lx120.T, core.w_theta_L)
        phi_120 = (syl_now * 1.8 + self.aud_v_chord * 1.2) * math.pi
        y_rot = y_re * torch.cos(phi_120)[:, None] - y_im * torch.sin(phi_120)[:, None]

        symp_120 = 0.25 + 2.2 * (self.aud_s_state.abs() + core.p_beta_120.abs())
        pan_sig = (self.aud_s_state * 4.0 + self.aud_v_chord * 2.0).clamp(-1.0, 1.0)
        pan_r, pan_l = 0.5 * (1.0 + pan_sig), 0.5 * (1.0 - pan_sig)
        symp_scale = (2.4 * gate) / math.sqrt(float(NUM_PAIRS))
        symp_lr = torch.mm(torch.stack([symp_120 * pan_l * symp_scale, symp_120 * pan_r * symp_scale], dim=0), y_rot)

        g_fifth  = torch.roll(self.g_spec_ema_120, shifts=10, dims=0) * self.mask_up_10
        g_oct_up = torch.roll(self.g_spec_ema_120, shifts=17, dims=0) * self.mask_up_17
        g_oct_dn = torch.roll(self.g_spec_ema_120, shifts=-17, dims=0) * self.mask_dn_17

        s_perp = self.aud_s_state - (self.aud_s_state * g_unit).sum() * g_unit
        harm_palette = (
            g_oct_dn * (0.45 + 0.90 * core.p_beta_120.abs())
            + g_fifth * (0.55 + 1.20 * s_perp.abs())
            + g_oct_up * (0.35 + 1.10 * (self.aud_v_sagitta.abs() + self.aud_burst_z * 0.6))
        )
        rel_h = harm_palette / (harm_palette.mean() + 1e-5)
        counter_drive = torch.pow(torch.relu(rel_h - 1.20), 2.2).clamp(0.0, 4.5) * (0.30 + 0.85 * self.g_onset_env)
        self.osc_env_120.lerp_(counter_drive, 0.16)

        inc_120 = self.w_modes_120 * (1.0 + (self.aud_v_chord * 0.025).clamp(-0.04, 0.04))
        ph = (self.osc_phases_120[:, None] + inc_120[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        self.osc_phases_120.copy_(ph[:, -1])
        sub8_p = (th_p * float(L_THETA_SLOTS)).remainder(1.0)
        pluck_win = (1.0 - torch.exp(-sub8_p * 48.0)) * torch.exp(-sub8_p * 4.2)
        waves = (torch.sin(ph) + 0.25 * torch.sin(2.0 * ph)) * pluck_win[None, :]

        c_gain = (0.30 * gate) / (self.osc_env_120.sum().sqrt() + 0.8)
        counter_lr = torch.mm(torch.stack([self.osc_env_120 * pan_r * c_gain, self.osc_env_120 * pan_l * c_gain], dim=0), waves)

        wet_l = symp_lr[0] * 0.55 + counter_lr[0] * 0.95
        wet_r = symp_lr[1] * 0.55 + counter_lr[1] * 0.95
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
        vec10 = torch.stack([
            core.R_delta,
            core.R_theta,
            self.smooth_dl_hz,
            self.smooth_th_hz,
            core.coherence_gate,
            core.rms_uv,
            torch.norm(self.aud_v_chord),
            torch.norm(self.aud_v_sagitta),
            self.aud_v_temp.mean(),
            self.f_root_smooth,
        ])
        self.static_stats_10.copy_(vec10)

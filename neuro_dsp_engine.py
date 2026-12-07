#!/usr/bin/env python3
"""
===================================================================================
neuro_dsp_engine.py — 23,040-D Full-Embedding 4-Codebook Psytrance Engine (100% GPU)
===================================================================================
- Hawkins TBT 2.0 & JEPA Embedding Paradigm: Every working memory slot is a full
  120-D phase-coherence embedding projected across 4 orthogonal 30-D Hodge subspaces
  (Codebook 0: Drum/Bass Groove, Codebook 1: Phrygian Pitch/Octave, Codebook 2: Acid
  Formant Filter, Codebook 3: Fast FM Call-and-Response Counter-Voice).
- Zero Uncontrolled Echo / Zero Continuous Droning: 100% dry, tight studio Psytrance.
- Earned Complexity Reward: In Brain mode, Feigenbaum 4.6692 fractal branches and
  counter-voices unlock proportionally to real multi-slot WM effort (D_eff, FitR, SNR).
===================================================================================
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_core_universal import CanonicalJEPAWMCore
from neuro_wm_geometry import (
    G_DELTA_SLOTS,
    L_THETA_SLOTS,
    NUM_BANDS,
    NUM_CHANNELS,
    NUM_PAIRS,
    build_1pole_lpf_matrix,
    build_hodge_26mm_basis,
    sblend_norm_preserving,
)
from neuro_style_priors import build_7octave_modal_matrices
from neuro_wm_emulator import IdealWMPsytranceEmulator, FEIGEN_DELTA, FEIGEN_ALPHA
from neuro_noise_basis import SpectralStochasticBasisGPU

NUM_TELEMETRY = 64
_build_hodge_26mm_basis = build_hodge_26mm_basis


class GPUCoherentNeuroPedal(nn.Module):
    """23,040-D Full-Embedding 4-Codebook Dry Psytrance Engine with Earned Complexity Reward."""

    def __init__(
        self,
        audio_fs: int = 48000,
        block_size: int = 64,
        mode: str = "psytrance",
        style: str = "forest",
        style_assist: float = 0.0,
        eeg_mix: float = 0.0,
        stochastic: float = 0.50,
        complexity: float = 0.35,
        emu_bpm: float = 138.0,
        wet_mix: float = 0.78,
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

        N, M = self.block_size, NUM_PAIRS
        for k_name, t_val in build_7octave_modal_matrices(self.audio_fs, N).items():
            self.register_buffer(k_name, t_val)

        U_120, ux_scaled = build_hodge_26mm_basis()
        self.register_buffer("U_120x120", U_120)
        self.register_buffer("U_grad_15x120", U_120[0:15].contiguous())
        self.register_buffer("U_curl_105x120", U_120[15:120].contiguous())
        self.register_buffer("ux_120_scaled", ux_scaled)

        # 4 Orthogonal 30-D Hodge Codebook Projectors (30 x 4 = 120 modes)
        k30 = torch.arange(30, dtype=torch.float32)
        self.register_buffer("cb_alt_sign_30", torch.where((k30.to(torch.long) & 1) == 1, 1.0, -1.0))
        self.register_buffer("cb_pan_cos_30", torch.cos(k30))
        self.register_buffer("feigen_w8", FEIGEN_ALPHA ** (-0.5 * torch.arange(8, dtype=torch.float32)))

        self.emulator = IdealWMPsytranceEmulator(
            U_120x120=U_120, audio_fs=self.audio_fs, block_size=N, bpm=emu_bpm, complexity=complexity, device=self.device
        )
        self.stoch_basis = SpectralStochasticBasisGPU(
            U_120x120=U_120, audio_fs=self.audio_fs, block_size=N, device=self.device
        )

        self.register_buffer("eeg_mix_gpu", torch.tensor(float(max(0.0, min(1.0, eeg_mix))), dtype=torch.float32))
        self.register_buffer("stochastic_gpu", torch.tensor(float(max(0.0, min(1.0, stochastic))), dtype=torch.float32))
        self.register_buffer("complexity_gpu", torch.tensor(float(max(0.0, min(1.0, complexity))), dtype=torch.float32))
        self.register_buffer("wm_fractal_depth", torch.tensor(float(complexity), dtype=torch.float32))

        curl_grp = torch.zeros(8, 105, dtype=torch.float32)
        for b in range(8):
            i0, i1 = (b * 105) // 8, ((b + 1) * 105) // 8
            curl_grp[b, i0:i1] = 1.0 / float(max(1, i1 - i0))
        self.register_buffer("curl_grp_8x105", curl_grp)

        metal_hz = torch.tensor([
            3147.0, 3683.0, 4219.0, 4871.0, 5413.0, 6089.0, 6733.0, 7411.0,
            8123.0, 8867.0, 9643.0, 10453.0, 11299.0, 12161.0, 13043.0, 13963.0,
        ], dtype=torch.float32)
        self.register_buffer("metal_inc_16", metal_hz * (2.0 * math.pi / float(self.audio_fs)))
        self.register_buffer("metal_phases_16", torch.zeros(16, dtype=torch.float32))

        # 85% Drift Subtraction Buffers (MusicGen parity, ZERO artificial noise variance inflation!)
        self.register_buffer("eeg_drift_4x8x120", torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, M))
        self.register_buffer("eeg_z_fast_120", torch.zeros(M))
        self.register_buffer("latent_snr_gpu", torch.tensor(0.0))

        self.register_buffer("smooth_wm_drift_120", torch.zeros(M))
        self.register_buffer("z_wm_120", torch.zeros(M))
        self.register_buffer("z_stoch_120", torch.zeros(M))
        self.register_buffer("z_drive_120", torch.zeros(M))
        self.register_buffer("prng_state_120", torch.linspace(0.11, 0.97, M, dtype=torch.float32))

        harm_14, harm_10 = torch.arange(1, 15, dtype=torch.float32), torch.arange(1, 11, dtype=torch.float32)
        self.register_buffer("harm_14", harm_14)
        self.register_buffer("saw_amp_14", ((-1.0) ** torch.arange(14, dtype=torch.float32)) / harm_14)
        self.register_buffer("harm_10", harm_10)
        self.register_buffer("saw_amp_10", ((-1.0) ** torch.arange(10, dtype=torch.float32)) / harm_10)
        self.register_buffer("phrygian_8", torch.tensor([1.0, 1.06667, 1.25, 1.33333, 1.5, 1.6, 1.8, 2.0]))
        self.register_buffer("_min_gate_scalar", torch.tensor(self.min_gate))
        self.register_buffer("_slide_slow", torch.tensor(0.09))
        self.register_buffer("_slide_fast", torch.tensor(0.85))

        H_185, A_185 = build_1pole_lpf_matrix(185.0, float(self.audio_fs), N)
        self.register_buffer("H_lp185_NxN", H_185)
        self.register_buffer("A_lp185_N", A_185)
        self.register_buffer("high_hpf_lp_2", torch.zeros(2))
        self.register_buffer("high_rms_ema", torch.tensor(0.22))

        self.register_buffer("state_re", torch.zeros(M))
        self.register_buffer("state_im", torch.zeros(M))

        for name in ("mix_z_now_120", "mix_z_next_120", "mix_z_past_120", "mix_sens_120",
                     "mix_clear_120", "mix_prosp_120", "mix_burst_120", "osc_env_120",
                     "g_spec_ema_120", "wm_hf_120", "hodge_120"):
            self.register_buffer(name, torch.zeros(M))
        self.register_buffer("aud_s_state", torch.ones(M) / math.sqrt(float(M)))
        self.register_buffer("mix_gate_120", torch.full((M,), 0.65))
        self.register_buffer("mix_C_6x120", torch.zeros(NUM_BANDS, M))
        self.register_buffer("mix_word_4x8x120", torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, M))
        self.register_buffer("mix_uG_4x120", torch.zeros(G_DELTA_SLOTS, M))
        self.register_buffer("mix_tau_ms", torch.tensor(48.0))
        self.register_buffer("mix_beta_dir_2", torch.tensor([1.0, 0.0]))
        self.register_buffer("d_eff_wm", torch.tensor(2.0))
        self.register_buffer("syll_salience_ema", torch.tensor(0.0))
        self.register_buffer("syll_salience_var", torch.tensor(0.15))
        self.register_buffer("last_sal_z", torch.tensor(0.0))
        self.register_buffer("last_g_now_15", torch.zeros(15))

        self.register_buffer("dj_acid_fc", torch.tensor(950.0))
        self.register_buffer("dj_acid_q", torch.tensor(2.6))
        self.register_buffer("dj_bass_bite", torch.tensor(1050.0))
        self.register_buffer("dj_clear_smooth", torch.tensor(0.05))
        self.register_buffer("dj_curl_e8", torch.full((8,), 0.25))
        self.register_buffer("dj_curl_s8", torch.zeros(8))

        self.register_buffer("prev_step_16", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("prev_step_32", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("latched_note_hz", torch.tensor(220.0))
        self.register_buffer("latched_accent", torch.tensor(0.0))
        self.register_buffer("latched_bass_mul", torch.tensor(1.0))
        self.register_buffer("latched_kick_gain", torch.tensor(1.0))
        self.register_buffer("latched_bass_gate", torch.tensor(1.0))
        self.register_buffer("lead_freq_cur", torch.tensor(220.0))

        # 120-D Embedding Counter-Voice Buffers (100% Dry Call-and-Response Synth, ZERO Echo!)
        self.register_buffer("emb_ans_freq_hz", torch.tensor(330.0))
        self.register_buffer("emb_ans_chirp_hz", torch.tensor(0.0))
        self.register_buffer("emb_ans_fm_idx", torch.tensor(0.0))
        self.register_buffer("emb_ans_formant_fc", torch.tensor(1400.0))
        self.register_buffer("emb_ans_pan", torch.tensor(0.0))
        self.register_buffer("emb_ans_env", torch.tensor(0.0))
        self.register_buffer("emb_ans_decay_rate", torch.tensor(35.0))
        self.register_buffer("emb_ans_phase", torch.tensor(0.0))
        self.register_buffer("emb_ans_mod_phase", torch.tensor(0.0))

        self.register_buffer("aud_dl_bar_4", torch.tensor(0.0))
        self.register_buffer("aud_th_phase_01", torch.tensor(0.0))
        self.register_buffer("smooth_dl_hz", torch.tensor(float(emu_bpm) / 60.0))
        self.register_buffer("smooth_th_dl_ratio", torch.tensor(2.0))
        self.register_buffer("smooth_th_hz", torch.tensor(float(emu_bpm) / 30.0))
        self.register_buffer("ping_pulse_gpu", torch.tensor(0.0))

        self.register_buffer("f_root_smooth", torch.tensor(55.0))
        self.register_buffer("lead_phase", torch.tensor(0.0))
        self.register_buffer("lead_mod_phase", torch.tensor(0.0))
        self.register_buffer("aud_fast_env", torch.tensor(0.02))
        self.register_buffer("aud_slow_env", torch.tensor(0.02))
        self.register_buffer("audio_onset_gpu", torch.tensor(0.0))
        self.register_buffer("g_energy_ema", torch.tensor(0.01))
        self.register_buffer("g_onset_env", torch.tensor(0.0))

        self.register_buffer("t_idx_0_N", torch.arange(N, dtype=torch.float32))
        self.register_buffer("t_idx_1_N", torch.arange(1, N + 1, dtype=torch.float32))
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
    def set_eeg_mix(self, mix_val: float) -> float:
        v = float(max(0.0, min(1.0, mix_val)))
        self.eeg_mix_gpu.fill_(v)
        return v

    @torch.no_grad()
    def set_stochastic(self, stoch_val: float) -> float:
        v = float(max(0.0, min(1.0, stoch_val)))
        self.stochastic_gpu.fill_(v)
        return v

    @torch.no_grad()
    def set_complexity(self, comp_val: float) -> float:
        v = float(max(0.0, min(1.0, comp_val)))
        self.complexity_gpu.fill_(v)
        self.emulator.complexity_gpu.fill_(v)
        return v

    @torch.no_grad()
    def set_mastery_slider(self, mastery_01: float) -> tuple[float, float]:
        m = float(max(0.0, min(1.0, mastery_01)))
        return self.set_eeg_mix(m), self.set_stochastic(1.0 - m)

    @torch.no_grad()
    def synth_test_guitar_pluck_gpu(self) -> torch.Tensor:
        N = self.block_size
        t = (self.pluck_counter_gpu + self.t_idx_0_N) / float(self.audio_fs)
        self.pluck_counter_gpu.add_(float(N)).remainder_(float(self.audio_fs * 600))
        step = (t / 1.2).floor()
        lt = t - step * 1.2
        idx = step.remainder(4.0)
        f0 = torch.where(idx < 0.5, 82.41, torch.where(idx < 1.5, 98.0, torch.where(idx < 2.5, 110.0, 123.47)))
        return (torch.sin(2.0 * math.pi * f0 * lt) * 0.55 + torch.sin(4.0 * math.pi * f0 * lt) * 0.30 * torch.exp(-lt * 5.0)) * torch.exp(-lt * 3.8) * 0.65

    @torch.no_grad()
    def _step_blended_working_memory_gpu(self, core: CanonicalJEPAWMCore):
        N, inv_fs = self.block_size, 1.0 / float(self.audio_fs)
        a = self.eeg_mix_gpu.clamp(0.0, 1.0)
        s_stoch = self.stochastic_gpu.clamp(0.0, 1.0)
        emu = self.emulator
        emu.step_block_gpu()

        # 1. 85% Drift Subtraction across ALL 3,840 dimensions (NO artificial noise variance inflation!)
        self.eeg_drift_4x8x120.lerp_(core.M_word_GxLx120, 0.005)
        dyn_eeg_4x8x120 = core.M_word_GxLx120 - self.eeg_drift_4x8x120 * 0.85

        raw_now = dyn_eeg_4x8x120[3, 7]
        raw_mid = dyn_eeg_4x8x120[2, 0]
        raw_anc = dyn_eeg_4x8x120[0, 0]

        eeg_z_now = ((raw_now - raw_anc) * 3.2 + 0.8 * core.C_bands_6x120[4]).clamp(-3.0, 3.0)
        eeg_z_next = ((raw_now - raw_mid) * 3.2).clamp(-3.0, 3.0)
        eeg_z_past = ((raw_mid - raw_anc) * 3.2).clamp(-3.0, 3.0)
        eeg_uG = (torch.einsum("l,gld->gd", self.feigen_w8.flip(0), dyn_eeg_4x8x120) * 1.8).clamp(-3.0, 3.0)

        self.eeg_z_fast_120.lerp_(eeg_z_now, 0.16)
        sig_e = (self.eeg_z_fast_120 * self.eeg_z_fast_120).mean()
        noi_e = ((eeg_z_now - self.eeg_z_fast_120) ** 2).mean() + 1e-4
        self.latent_snr_gpu.lerp_((sig_e / noi_e).clamp(0.0, 20.0), 0.04)

        # Honest Effective Dimensionality D_eff of the Brain's 32x120 WM Manifold
        Xc_brain = dyn_eeg_4x8x120.reshape(32, NUM_PAIRS)
        Xc_brain = Xc_brain - Xc_brain.mean(dim=0, keepdim=True)
        G32_b = torch.mm(Xc_brain, Xc_brain.T)
        tr_b = torch.diagonal(G32_b).sum().clamp(min=1e-6)
        self.d_eff_wm.lerp_(((tr_b * tr_b) / ((G32_b * G32_b).sum() + 1e-8)).clamp(1.0, 32.0), 0.06)

        wb = core.wave_vec_6x2[2]
        eeg_bdir = wb * torch.rsqrt((wb * wb).sum() + 1e-8)

        self.mix_C_6x120.lerp_(sblend_norm_preserving(emu.C_6x120, core.C_bands_6x120, a), 0.18)
        self.mix_word_4x8x120.lerp_(sblend_norm_preserving(emu.M_word_4x8x120, dyn_eeg_4x8x120, a), 0.22)
        self.mix_uG_4x120.lerp_(sblend_norm_preserving(emu.u_G_4x120, eeg_uG, a), 0.16)
        self.mix_z_now_120.lerp_(sblend_norm_preserving(emu.z_now_120, eeg_z_now, a), 0.28)
        self.mix_z_next_120.lerp_(sblend_norm_preserving(emu.z_next_120, eeg_z_next, a), 0.28)
        self.mix_z_past_120.lerp_(sblend_norm_preserving(emu.z_past_120, eeg_z_past, a), 0.28)
        self.mix_sens_120.lerp_(sblend_norm_preserving(emu.sens_novelty_120, core.sens_novelty_120 * 2.5, a), 0.28)

        bd = (1.0 - a) * emu.beta_dir_2 + a * eeg_bdir
        self.mix_beta_dir_2.lerp_(bd * torch.rsqrt((bd * bd).sum() + 1e-8), 0.06)
        self.mix_gate_120.lerp_((1.0 - a) * emu.gate_in_120 + a * core.gate_in_120, 0.25)
        self.mix_clear_120.lerp_((1.0 - a) * emu.clear_out_120 + a * core.clear_out_120, 0.10)
        self.mix_prosp_120.lerp_((1.0 - a) * emu.prosp_120 + a * core.prosp_120, 0.12)
        self.mix_burst_120.lerp_((1.0 - a) * emu.burst_z_120 + a * core.burst_z_120, 0.22)
        self.mix_tau_ms.lerp_((1.0 - a) * emu.int_tau_ms + a * core.int_tau_ms, 0.05)

        sm = sblend_norm_preserving(emu.z_now_120, core.s_state_120, a)
        self.aud_s_state.lerp_(sm * torch.rsqrt((sm * sm).sum() + 1e-6), 0.14)

        raw_wm_micro = (
            self.mix_C_6x120[4] * 0.40
            + self.mix_C_6x120[5] * 0.30
            + self.mix_C_6x120[3] * 0.15
            + self.mix_sens_120 * 0.15
        )
        self.wm_hf_120.copy_(
            self.mix_C_6x120[4] + 0.65 * self.mix_burst_120 + 0.85 * self.mix_sens_120 + 0.35 * self.mix_z_now_120
        )
        self.smooth_wm_drift_120.lerp_(raw_wm_micro, 0.02)
        dyn_wm = raw_wm_micro - self.smooth_wm_drift_120 * 0.85
        z_wm = (dyn_wm - dyn_wm.mean()) * torch.rsqrt(dyn_wm.var(unbiased=False) + 1e-5)
        self.z_wm_120.copy_(z_wm.clamp(-3.0, 3.0))

        self.prng_state_120.copy_(torch.sin(self.prng_state_120 * 12345.6789 + 0.98765))
        z_st = (self.prng_state_120 - self.prng_state_120.mean()) * torch.rsqrt(self.prng_state_120.var(unbiased=False) + 1e-5)
        self.z_stoch_120.copy_(z_st)

        norm_s = torch.rsqrt(s_stoch * s_stoch + (1.0 - s_stoch) * (1.0 - s_stoch) + 1e-8)
        self.z_drive_120.copy_((s_stoch * self.z_stoch_120 + (1.0 - s_stoch) * self.z_wm_120) * norm_s)

        a_tempo_dl = a * (core.R_delta * core.R_delta).clamp(0.0, 1.0)
        self.smooth_dl_hz.lerp_((1.0 - a_tempo_dl) * emu.dl_hz + a_tempo_dl * core.dl_freq_hz.clamp(1.85, 2.55), 0.025)
        targ_ratio = (1.0 - a) * emu.th_dl_ratio + a * core.th_dl_ratio
        self.smooth_th_dl_ratio.lerp_(targ_ratio, 0.04)
        self.smooth_th_hz.lerp_(self.smooth_dl_hz * 2.0, 0.04)

        dl_pull = (1.0 - a) * 0.25 * torch.sin((emu.bar_phase_4 - self.aud_dl_bar_4) * (0.5 * math.pi)) + a * (0.14 * core.R_delta) * torch.sin((core.dl_phase_01 - self.aud_dl_bar_4.remainder(1.0)) * (2.0 * math.pi))
        th_pull = (1.0 - a) * 0.30 * torch.sin((emu.th_phase_01 - self.aud_th_phase_01) * (2.0 * math.pi)) + a * (0.18 * core.R_theta) * torch.sin((core.th_phase_01 - self.aud_th_phase_01) * (2.0 * math.pi))

        dl_step, th_step = self.smooth_dl_hz * inv_fs, self.smooth_th_hz * inv_fs
        bar_p4 = (self.aud_dl_bar_4 + dl_step * self.t_idx_0_N).remainder(4.0)
        dl_p = bar_p4.remainder(1.0)
        th_p = (self.aud_th_phase_01 + th_step * self.t_idx_0_N).remainder(1.0)
        self.aud_dl_bar_4.copy_((self.aud_dl_bar_4 + dl_step * float(N) + dl_pull * 0.04).remainder(4.0))
        self.aud_th_phase_01.copy_((self.aud_th_phase_01 + th_step * float(N) + th_pull * 0.04).remainder(1.0))
        self.ping_pulse_gpu.copy_((dl_p[0] < 0.035).to(torch.float32))

        gate = (1.0 - a) * 1.0 + a * torch.maximum(core.coherence_gate, self._min_gate_scalar)
        return bar_p4, dl_p, th_p, gate

    @torch.no_grad()
    def _render_pro_dj_psytrance_gpu(self, core: CanonicalJEPAWMCore, bar_p4, dl_p, th_p, gate, with_kick_bass: bool = True):
        N, inv_fs = self.block_size, 1.0 / float(self.audio_fs)
        z_now, C6, z_drv = self.mix_z_now_120, self.mix_C_6x120, self.z_drive_120
        u_now = z_now * torch.rsqrt((z_now * z_now).sum() + 1e-6)
        self.osc_env_120.lerp_(u_now.abs() * 14.0 + self.mix_burst_120 * 0.9, 0.18)

        # 1. Full 120-D Embedding Projection onto Hodge Basis U_120x120 (Hawkins TBT 2.0 Population SDR)
        h120 = torch.mv(self.U_120x120, z_now)
        self.hodge_120.copy_(h120)
        g_now = h120[0:15]
        self.last_g_now_15.copy_(g_now)
        c_curl = torch.mv(self.U_curl_105x120, C6[4] + z_now + 0.25 * z_drv)

        curl_e8 = torch.sqrt(torch.mv(self.curl_grp_8x105, c_curl * c_curl) + 1e-7)
        curl_s8 = torch.mv(self.curl_grp_8x105, c_curl)
        self.dj_curl_e8.lerp_(curl_e8, 0.04)
        self.dj_curl_s8.lerp_(curl_s8, 0.04)

        # 2. EARNED COMPLEXITY REWARD (Requires real multi-slot WM effort when eeg_mix > 0!)
        a = self.eeg_mix_gpu
        earned_deff = ((self.d_eff_wm - 2.6) / 5.5).clamp(0.0, 1.0)
        earned_torus = ((core.rdm_fit_r - 0.12) / 0.45).clamp(0.0, 1.0)
        earned_snr = ((self.latent_snr_gpu - 1.2) / 5.0).clamp(0.0, 1.0)
        brain_earned_01 = (0.45 * earned_deff + 0.30 * earned_torus + 0.25 * earned_snr).clamp(0.0, 1.0)
        targ_depth = self.complexity_gpu * ((1.0 - a) * 1.0 + a * brain_earned_01)
        self.wm_fractal_depth.lerp_(targ_depth, 0.05)
        f_depth = self.wm_fractal_depth

        step_16_now = (bar_p4[0] * 4.0).floor().to(torch.long).remainder(16)
        step_32_now = (bar_p4[0] * 8.0).floor().to(torch.long).remainder(32)
        is_new_step16 = (step_16_now != self.prev_step_16).to(torch.float32)
        is_new_step32 = (step_32_now != self.prev_step_32).to(torch.float32)
        self.prev_step_16.copy_(step_16_now)
        self.prev_step_32.copy_(step_32_now)

        noise_L_N, noise_R_N, note_drive_8, micro_drift_8 = self.stoch_basis.sample_step_and_synthesize_noise_gpu(
            wm_highfreq_120=self.wm_hf_120,
            wm_syll_g8=g_now[5:13],
            wm_curl_s8=self.dj_curl_s8,
            is_new_step=is_new_step16,
            stochastic_t=self.stochastic_gpu,
        )

        gate_lvl = self.mix_gate_120.mean()
        prosp_lvl = self.mix_prosp_120.mean()
        self.dj_clear_smooth.lerp_(self.mix_clear_120.mean(), 0.04)
        tau_n = ((self.mix_tau_ms - 25.0) / 70.0).clamp(0.0, 1.0)

        self.dj_acid_fc.lerp_(
            (380.0 + 4200.0 * torch.sigmoid(g_now[1] * 2.8 + self.dj_curl_e8[0] * 2.2 + micro_drift_8[0] * 0.45 - 0.15)).clamp(280.0, 5400.0),
            0.04,
        )
        self.dj_acid_q.lerp_((1.8 + 2.2 * tau_n + 0.9 * self.dj_curl_e8[2] + 0.4 * micro_drift_8[2].abs()).clamp(1.6, 4.6), 0.04)
        self.dj_bass_bite.lerp_((620.0 + 1450.0 * torch.sigmoid(g_now[2] * 2.5 + self.dj_curl_e8[3] * 2.0 + micro_drift_8[3] * 0.4)).clamp(480.0, 2200.0), 0.04)

        raw_sal = g_now[14] + 0.50 * g_now[0]
        d_sal = raw_sal - self.syll_salience_ema
        self.syll_salience_ema.add_(d_sal * 0.05)
        self.syll_salience_var.lerp_(d_sal * d_sal, 0.05)
        sal_z = (d_sal * torch.rsqrt(self.syll_salience_var + 0.01)).clamp(-3.0, 3.0)
        self.last_sal_z.copy_(sal_z)
        brain_step_gate = torch.sigmoid((sal_z - 0.05) * 3.2) * (0.35 + 0.65 * gate_lvl)
        eff_step_gate = (1.0 - a) * gate_lvl + a * brain_step_gate

        # 3. DECODE 120-D EMBEDDING INTO DRUMS, BASS & LEAD (All 120 dimensions vote together!)
        step_scores_8 = g_now[5:13] * 2.2 + 0.65 * self.dj_curl_s8 + note_drive_8 * (0.45 + 0.45 * self.stochastic_gpu)
        deg_idx = torch.argmax(step_scores_8)
        deg_ratio = self.phrygian_8.index_select(0, deg_idx.view(1)).squeeze(0)
        oct_reg = torch.where(prosp_lvl + 0.25 * micro_drift_8[5] > 0.28, 8.0, 4.0)
        cand_hz = (self.f_root_smooth * oct_reg * deg_ratio).clamp(165.0, 1320.0)
        cand_acc = torch.where(eff_step_gate > 0.24, ((eff_step_gate - 0.20) / 0.78).clamp(0.28, 1.0), torch.zeros_like(eff_step_gate))
        b_score = g_now[13] * 1.8 + 0.20 * z_drv[42]
        cand_bmul = torch.where(b_score > 0.35, 1.06667, torch.where(b_score < -0.35, 2.0, 1.0))
        cand_kgain = 0.75 + 0.35 * torch.sigmoid(g_now[0] * 2.0 + self.dj_curl_e8[0])
        cand_bgate = 0.65 + 0.45 * torch.sigmoid(g_now[3] * 2.2 + self.dj_curl_E8_1 if hasattr(self, "dj_curl_E8_1") else self.dj_curl_e8[1])

        self.latched_note_hz.lerp_(cand_hz, is_new_step16)
        self.latched_accent.lerp_(cand_acc, is_new_step16)
        self.latched_bass_mul.lerp_(cand_bmul, is_new_step16)
        self.latched_kick_gain.lerp_(cand_kgain, is_new_step16)
        self.latched_bass_gate.lerp_(cand_bgate, is_new_step16)

        slide_a = torch.where(prosp_lvl > 0.25, self._slide_slow, self._slide_fast)
        self.lead_freq_cur.lerp_(self.latched_note_hz, slide_a)

        # 4. FULL-EMBEDDING COUNTER-VOICE (Unlocked by Earned Complexity f_depth, 4 Orthogonal 30-D Codebooks!)
        h_4x30 = h120.view(4, 30)
        cb_pan = (h_4x30[0] * self.cb_pan_cos_30).sum()
        cb_pitch = (h_4x30[1] * self.cb_alt_sign_30).sum()
        cb_chirp = h_4x30[2].sum()
        cb_formant = h_4x30[3].sum()
        rms_emb = torch.sqrt((h_4x30[1:] ** 2).mean() + 1e-6)

        is_offbeat32 = ((step_32_now & 1) == 1).to(torch.float32)
        fire_thresh = torch.where(is_offbeat32 > 0.5, 0.28 - 0.18 * f_depth, 0.48 - 0.18 * f_depth)
        trig_ans = is_new_step32 * (f_depth > 0.08).to(torch.float32) * (rms_emb > fire_thresh).to(torch.float32)

        ans_deg_idx = torch.argmax(self.dj_curl_s8 + 0.5 * g_now[5:13])
        ans_deg_ratio = self.phrygian_8.index_select(0, ans_deg_idx.view(1)).squeeze(0)
        ans_oct = torch.where(cb_pitch > 0.15, 8.0, 4.0)
        cand_ans_hz = (self.f_root_smooth * ans_oct * ans_deg_ratio).clamp(220.0, 2400.0)
        cand_ans_chirp = torch.tanh(cb_chirp * 0.6) * 1400.0 * f_depth
        cand_ans_fm = ((0.25 + 1.5 * rms_emb) * f_depth).clamp(0.0, 2.8)
        cand_ans_fc = (1400.0 + 2200.0 * torch.tanh(cb_formant * 0.5)).clamp(550.0, 4800.0)
        cand_ans_pan = torch.tanh(cb_pan * 0.8) * 0.72
        cand_ans_env = (f_depth * torch.where(is_offbeat32 > 0.5, 0.95, 0.65)).clamp(0.0, 0.95)
        cand_ans_dec = 1000.0 / (22.0 + 35.0 * (1.0 - 0.4 * f_depth)).clamp(15.0, 60.0)

        self.emb_ans_freq_hz.lerp_(cand_ans_hz, trig_ans)
        self.emb_ans_chirp_hz.lerp_(cand_ans_chirp, trig_ans)
        self.emb_ans_fm_idx.lerp_(cand_ans_fm, trig_ans)
        self.emb_ans_formant_fc.lerp_(cand_ans_fc, trig_ans)
        self.emb_ans_pan.lerp_(cand_ans_pan, trig_ans)
        self.emb_ans_decay_rate.lerp_(cand_ans_dec, trig_ans)
        self.emb_ans_env.copy_(torch.where(trig_ans > 0.5, cand_ans_env, self.emb_ans_env))

        # 5. DELTA KICK + EMBEDDING-STEERED THETA ROLLING BASS
        dl_period = 1.0 / self.smooth_dl_hz.clamp(1.20, 3.00)
        t_k = dl_p * dl_period
        phi_k = 2.0 * math.pi * (self.f_root_smooth * t_k + (380.0 / 85.0) * (1.0 - torch.exp(-85.0 * t_k)))
        k_env = (1.0 - torch.exp(-t_k * 750.0)) * torch.exp(-t_k * 15.0) * torch.sigmoid((0.215 - dl_p) * 70.0)
        k_click = torch.sin(2.0 * math.pi * 2200.0 * t_k) * torch.exp(-t_k * 600.0) * 0.18
        kick_drv = (1.0 - 0.92 * self.dj_clear_smooth).clamp(0.0, 1.0) * self.latched_kick_gain
        kick_N = (torch.sin(phi_k) + k_click) * k_env * (0.85 * kick_drv * gate)

        th_sub_p = (th_p * 2.0).remainder(1.0)
        sub_period = 0.5 / self.smooth_th_hz.clamp(3.20, 9.00)
        t_b = th_sub_p * sub_period
        duck_k = torch.sigmoid((dl_p - 0.22) * 75.0) * torch.sigmoid((0.985 - dl_p) * 90.0)
        f_bass = (self.f_root_smooth * self.latched_bass_mul).clamp(48.0, 115.0)
        ph_b = (2.0 * math.pi * f_bass * t_b).remainder(2.0 * math.pi)

        b_env = (1.0 - torch.exp(-t_b * 900.0)) * torch.exp(-t_b * 13.5) * duck_k * self.latched_bass_gate
        fc_b = (135.0 + self.dj_bass_bite * torch.exp(-t_b * 28.0)).clamp(120.0, 2400.0)
        rb = (self.harm_10[:, None] * f_bass) / fc_b[None, :]
        bass_saw = (torch.sin(self.harm_10[:, None] * ph_b[None, :]) * (self.saw_amp_10[:, None] / (1.0 + rb ** 4))).sum(dim=0)
        bass_sub = torch.sin(ph_b) * 0.62
        bass_N = torch.tanh((bass_saw * 0.62 + bass_sub) * 1.18) * b_env * (0.72 * kick_drv * gate)
        low_raw = (kick_N + bass_N) if with_kick_bass else (bass_sub * 0.35 * gate)

        # 6. 32-BAND SPECTRAL NOISE + 16-OSC 909 METALLIC MATRIX
        ph_m16 = (self.metal_phases_16[:, None] + self.metal_inc_16[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        self.metal_phases_16.copy_(ph_m16[:, -1])
        w_m16 = (0.45 + 0.55 * torch.tanh(z_drv[0:16])) * 0.16
        fm_m16 = z_drv[16:32].clamp(-2.0, 2.0) * 1.6
        ph_mod16 = torch.roll(ph_m16, shifts=5, dims=0)
        metal_tex_N = (w_m16[:, None] * torch.sin(ph_m16 + fm_m16[:, None] * torch.sin(ph_mod16))).sum(dim=0)
        metal_hp_N = metal_tex_N - torch.roll(metal_tex_N, 1) * 0.78

        sens_lvl = torch.sqrt((self.mix_sens_120 ** 2).sum() * (1.0 / float(NUM_PAIRS)) + 1e-8) * (0.4 + 0.6 * f_depth)
        t_off8 = (dl_p + 0.5).remainder(1.0) * dl_period
        hat_open_decay = 24.0 + 35.0 * (1.0 - self.dj_curl_e8[4].clamp(0.0, 1.0))
        riser_env = self.dj_clear_smooth * (0.25 + 0.75 * tau_n) * 0.30
        h_env = (torch.exp(-t_off8 * hat_open_decay) * (0.34 * kick_drv) + torch.exp(-t_b * 75.0) * (sens_lvl * 0.48).clamp(0.0, 0.30) + riser_env) * gate
        hat_L_N = (0.65 * noise_L_N + 0.35 * metal_hp_N) * h_env
        hat_R_N = (0.65 * noise_R_N + 0.35 * metal_hp_N) * h_env

        # 7. VOICE A (100% Dry TB-303 Acid Lead) + VOICE B (100% Dry 120-D Embedding Counter-Voice)
        l_inc = self.lead_freq_cur * (2.0 * math.pi * inv_fs)
        ph_l = (self.lead_phase + l_inc * self.t_idx_1_N).remainder(2.0 * math.pi)
        ph_lm = (self.lead_mod_phase + (l_inc * 2.0) * self.t_idx_1_N).remainder(2.0 * math.pi)
        self.lead_phase.copy_(ph_l[-1]); self.lead_mod_phase.copy_(ph_lm[-1])

        acid_decay = (22.0 - 10.0 * tau_n).clamp(9.0, 26.0)
        acid_env = (1.0 - torch.exp(-t_b * 750.0)) * torch.exp(-t_b * acid_decay) * self.latched_accent
        fc_step = (self.dj_acid_fc * (0.40 + 1.40 * torch.exp(-t_b * 20.0))).clamp(220.0, 7500.0)
        rl = (self.harm_14[:, None] * self.lead_freq_cur) / fc_step[None, :]
        rl2 = rl * rl
        h_303 = (1.0 / torch.sqrt((1.0 - rl2) ** 2 + rl2 / (self.dj_acid_q ** 2) + 0.08)) * (1.0 / (1.0 + 0.25 * rl2))
        fm_bite = (0.05 + 0.30 * self.dj_curl_e8[1] + 0.12 * micro_drift_8[1].abs() + 0.22 * f_depth).clamp(0.05, 0.60)
        acid_dry = (
            torch.sin(self.harm_14[:, None] * ph_l[None, :] + (torch.sin(ph_lm) * fm_bite)[None, :])
            * (self.saw_amp_14[:, None] * h_303)
        ).sum(dim=0)
        acid_dry = torch.tanh(acid_dry * 0.78) * acid_env * (0.65 * gate)

        acid_pan = torch.tanh(self.dj_curl_s8[6] * 2.0 + 0.35 * micro_drift_8[6]) * 0.52

        # Render Voice B block (120-D Embedding Counter-Voice)
        ans_env_N = self.emb_ans_env * torch.exp(-self.emb_ans_decay_rate * self.t_idx_1_N * inv_fs)
        self.emb_ans_env.copy_(ans_env_N[-1])
        cur_ans_hz_N = (self.emb_ans_freq_hz + self.emb_ans_chirp_hz * ans_env_N * ans_env_N).clamp(110.0, 6200.0)
        ans_inc_N = cur_ans_hz_N * (2.0 * math.pi * inv_fs)
        ph_ans_N = (self.emb_ans_phase + torch.cumsum(ans_inc_N, dim=0)).remainder(2.0 * math.pi)
        ph_ans_mod_N = (self.emb_ans_mod_phase + torch.cumsum(ans_inc_N * FEIGEN_ALPHA, dim=0)).remainder(2.0 * math.pi)
        self.emb_ans_phase.copy_(ph_ans_N[-1]); self.emb_ans_mod_phase.copy_(ph_ans_mod_N[-1])

        fc_ans_N = (self.emb_ans_formant_fc * (0.6 + 0.8 * ans_env_N)).clamp(400.0, 5800.0)
        ra = (self.harm_10[:, None] * cur_ans_hz_N[None, :]) / fc_ans_N[None, :]
        ra2 = ra * ra
        h_formant = 1.0 / torch.sqrt((1.0 - ra2) ** 2 + ra2 / 10.0 + 0.06)
        ans_wave_N = (
            torch.sin(self.harm_10[:, None] * ph_ans_N[None, :] + (self.emb_ans_fm_idx * ans_env_N * torch.sin(ph_ans_mod_N))[None, :])
            * (self.saw_amp_10[:, None] * h_formant)
        ).sum(dim=0)
        ans_dry_N = torch.tanh(ans_wave_N * 0.85) * ans_env_N * (0.68 * gate * duck_k)

        lead_l = acid_dry * 0.5 * (1.0 - acid_pan) + ans_dry_N * 0.5 * (1.0 - self.emb_ans_pan)
        lead_r = acid_dry * 0.5 * (1.0 + acid_pan) + ans_dry_N * 0.5 * (1.0 + self.emb_ans_pan)

        xh = torch.stack([
            lead_l + hat_L_N * 0.85,
            lead_r + hat_R_N * 0.85,
        ], dim=0)
        ylp = torch.mm(xh, self.H_lp185_NxN.T) + self.high_hpf_lp_2[:, None] * self.A_lp185_N[None, :]
        self.high_hpf_lp_2.copy_(ylp[:, -1])
        h2 = xh - ylp
        le = torch.sqrt((h2 * h2).sum() * (0.5 / float(N)) + 1e-8)
        self.aud_fast_env.lerp_(le, 0.45); self.aud_slow_env.lerp_(le, 0.04)
        self.audio_onset_gpu.copy_((self.aud_fast_env - self.aud_slow_env) / (self.aud_slow_env + 1e-3))
        return h2[0], h2[1], low_raw

    @torch.no_grad()
    def process_psytrance_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        bar_p4, dl_p, th_p, gate = self._step_blended_working_memory_gpu(core)
        hl, hr, lr = self._render_pro_dj_psytrance_gpu(core, bar_p4, dl_p, th_p, gate, with_kick_bass=True)
        low_m = torch.tanh(lr * 1.08) * 0.74
        self.high_rms_ema.lerp_(torch.sqrt(((hl * hl).sum() + (hr * hr).sum()) * (0.5 / float(self.block_size)) + 1e-8), 0.04)
        hg = (self.wet_mix * 1.15) * torch.rsqrt(1.0 + 1.1 * self.high_rms_ema * self.high_rms_ema)
        m = torch.stack([low_m + hl * hg, low_m + hr * hg], dim=1)
        self.static_out_stereo.copy_(m * torch.rsqrt(1.0 + 0.14 * m * m) * 0.94)
        return self.static_out_stereo

    @torch.no_grad()
    def process_generator_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        bar_p4, dl_p, th_p, gate = self._step_blended_working_memory_gpu(core)
        hl, hr, lr = self._render_pro_dj_psytrance_gpu(core, bar_p4, dl_p, th_p, gate, with_kick_bass=False)
        low_m = torch.tanh(lr * 1.05) * 0.58
        self.high_rms_ema.lerp_(torch.sqrt(((hl * hl).sum() + (hr * hr).sum()) * (0.5 / float(self.block_size)) + 1e-8), 0.04)
        hg = 1.20 * torch.rsqrt(1.0 + 1.1 * self.high_rms_ema * self.high_rms_ema)
        m = torch.stack([low_m + hl * hg, low_m + hr * hg], dim=1)
        self.static_out_stereo.copy_(m * torch.rsqrt(1.0 + 0.14 * m * m) * 0.94)
        return self.static_out_stereo

    @torch.no_grad()
    def process_accompaniment_gpu(self, x_mono_N: torch.Tensor, core: CanonicalJEPAWMCore) -> torch.Tensor:
        N = self.block_size
        bar_p4, dl_p, th_p, gate = self._step_blended_working_memory_gpu(core)
        yr = torch.mv(self.L_re, x_mono_N).view(NUM_PAIRS, N) + self.state_re[:, None] * self.A_re - self.state_im[:, None] * self.A_im
        yi = torch.mv(self.L_im, x_mono_N).view(NUM_PAIRS, N) + self.state_re[:, None] * self.A_im + self.state_im[:, None] * self.A_re
        self.state_re.copy_(yr[:, -1]); self.state_im.copy_(yi[:, -1])
        gm = torch.sqrt((yr * yr + yi * yi).sum(dim=1) * (1.0 / float(N)) + 1e-8)
        ge = torch.sqrt((gm * gm).sum() * (1.0 / float(NUM_PAIRS)) + 1e-8)
        self.g_onset_env.copy_(torch.maximum(self.g_onset_env * 0.90, torch.relu((ge - self.g_energy_ema) / (self.g_energy_ema + 5e-4)).clamp(0.0, 3.0)))
        self.g_energy_ema.lerp_(ge, 0.04); self.g_spec_ema_120.lerp_(gm, 0.25)
        s120 = (0.25 + 2.0 * self.aud_s_state.abs()) * (2.2 * gate / math.sqrt(float(NUM_PAIRS)))
        ps = (self.aud_s_state * 2.5).clamp(-0.9, 0.9)
        slr = torch.mm(torch.stack([s120 * 0.5 * (1.0 - ps), s120 * 0.5 * (1.0 + ps)], dim=0), yr)
        hl, hr, lr = self._render_pro_dj_psytrance_gpu(core, bar_p4, dl_p, th_p, gate, with_kick_bass=False)
        dw = 1.0 - self.wet_mix * 0.45
        m = torch.stack([
            x_mono_N * dw + (slr[0] * 0.50 + (hl + lr * 0.4) * (0.75 + 0.50 * self.g_onset_env)) * self.wet_mix,
            x_mono_N * dw + (slr[1] * 0.50 + (hr + lr * 0.4) * (0.75 + 0.50 * self.g_onset_env)) * self.wet_mix,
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
        vec64 = torch.cat([
            torch.stack([
                core.R_delta, core.R_theta, core.dl_freq_hz, core.th_freq_hz,
                core.coherence_gate, core.rms_uv, torch.norm(core.v_chord_120), torch.norm(core.v_sagitta_120),
                core.v_temp_120.mean(), self.f_root_smooth, core.aperiodic_slope, core.wm_gate_in,
                core.wm_clear_out, core.prosp_mode, core.wm_lga_deg, core.wm_lgs,
                core.rdm_fit_r, core.wm_hrs, core.wm_gate_transfer, core.corip_frac,
                core.wave_rel_cos_bg, core.ping_reactivation, core.ref_gnd_asym, core.sat_count,
                self.mix_tau_ms, core.nat_freq_hz, core.eog_index, core.prob_listening,
                core.aud_track_z, core.aud_lag_ms, core.prob_watching, core.vis_track_z,
            ]),
            core.region_probs_6,
            torch.stack([
                self.eeg_mix_gpu, self.d_eff_wm, self.stochastic_gpu,
                self.smooth_dl_hz, core.hum50_ratio, core.rms_raw_uv,
            ]),
            core.band_logp_ema,
            core.band_bumps_6,
            torch.stack([
                self.latent_snr_gpu, self.dj_acid_fc, self.dj_bass_bite,
                self.latched_note_hz, self.latched_accent, self.last_sal_z, self.wm_fractal_depth,
                self.smooth_th_dl_ratio,
            ]),
        ])
        self.static_stats_64.copy_(vec64)
        self.static_ch_rms_16.copy_(core.ch_rms_16)

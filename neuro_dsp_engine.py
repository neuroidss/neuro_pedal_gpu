#!/usr/bin/env python3
"""
===================================================================================
neuro_dsp_engine.py — Dual-Gradient Pro-DJ Embedding-Psytrance Engine (100% GPU)
===================================================================================
- Online SIGReg-style Isotropic Whitening on S^119 (D'Agostino et al., NeurIPS 2026)
  so real EEG Working Memory has exact 1:1 equal authority against the Emulator with
  zero static electrode-impedance bias and full 120-dipole controllability!
- Live Latent SNR & 6-Band Hardware Debug Telemetry (NUM_TELEMETRY = 64 + 16 ch RMS).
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
from neuro_wm_emulator import IdealWMPsytranceEmulator
from neuro_noise_basis import SpectralStochasticBasisGPU

NUM_TELEMETRY = 64  # [0..37]=core, [38..40]=mix/D_eff/stoch, [41..63]=HW & WM debug
_build_hodge_26mm_basis = build_hodge_26mm_basis
DELAY_BUF_LEN = 24000


class GPUCoherentNeuroPedal(nn.Module):
    """Dual-Gradient (AI-Prior -> WM & Stochastic -> WM) Pro-DJ Psytrance Engine."""

    def __init__(
        self,
        audio_fs: int = 48000,
        block_size: int = 64,
        mode: str = "psytrance",
        style: str = "forest",
        style_assist: float = 0.0,
        eeg_mix: float = 0.0,
        stochastic: float = 0.50,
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

        self.emulator = IdealWMPsytranceEmulator(
            U_120x120=U_120, audio_fs=self.audio_fs, block_size=N, bpm=emu_bpm, device=self.device
        )
        self.stoch_basis = SpectralStochasticBasisGPU(
            U_120x120=U_120, audio_fs=self.audio_fs, block_size=N, device=self.device
        )

        self.register_buffer("eeg_mix_gpu", torch.tensor(float(max(0.0, min(1.0, eeg_mix))), dtype=torch.float32))
        self.register_buffer("stochastic_gpu", torch.tensor(float(max(0.0, min(1.0, stochastic))), dtype=torch.float32))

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

        # SIGReg-style Online Isotropic Whitening Buffers for 120-D Brain WM (D'Agostino et al. 2026)
        self.register_buffer("eeg_z_mean_120", torch.zeros(M))
        self.register_buffer("eeg_z_var_120", torch.full((M,), 0.05))
        self.register_buffer("eeg_z_fast_120", torch.zeros(M))
        self.register_buffer("latent_snr_gpu", torch.tensor(0.0))

        self.register_buffer("smooth_wm_drift_120", torch.zeros(M))
        self.register_buffer("z_wm_120", torch.zeros(M))
        self.register_buffer("z_stoch_120", torch.zeros(M))
        self.register_buffer("z_drive_120", torch.zeros(M))
        self.register_buffer("prng_state_120", torch.linspace(0.11, 0.97, M, dtype=torch.float32))

        self.register_buffer("delay_buf_2xL", torch.zeros(2, DELAY_BUF_LEN, dtype=torch.float32))
        self.register_buffer("delay_ptr", torch.zeros((), dtype=torch.long))

        harm_14, harm_10 = torch.arange(1, 15, dtype=torch.float32), torch.arange(1, 11, dtype=torch.float32)
        self.register_buffer("harm_14", harm_14)
        self.register_buffer("saw_amp_14", ((-1.0) ** torch.arange(14, dtype=torch.float32)) / harm_14)
        self.register_buffer("harm_10", harm_10)
        self.register_buffer("saw_amp_10", ((-1.0) ** torch.arange(10, dtype=torch.float32)) / harm_10)
        self.register_buffer("phrygian_8", torch.tensor([1.0, 1.06667, 1.25, 1.33333, 1.5, 1.6, 1.8, 2.0]))
        self.register_buffer("word_harm_4", torch.tensor([1.0, 1.5, 2.0, 2.5]))
        self.register_buffer("_min_gate_scalar", torch.tensor(self.min_gate))
        self.register_buffer("_slide_slow", torch.tensor(0.08))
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
                     "g_spec_ema_120", "wm_hf_120"):
            self.register_buffer(name, torch.zeros(M))
        self.register_buffer("aud_s_state", torch.ones(M) / math.sqrt(float(M)))
        self.register_buffer("mix_gate_120", torch.full((M,), 0.65))
        self.register_buffer("mix_C_6x120", torch.zeros(NUM_BANDS, M))
        self.register_buffer("mix_word_4x8x120", torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, M))
        self.register_buffer("mix_uG_4x120", torch.zeros(G_DELTA_SLOTS, M))
        self.register_buffer("mix_tau_ms", torch.tensor(48.0))
        self.register_buffer("mix_beta_dir_2", torch.tensor([1.0, 0.0]))
        self.register_buffer("d_eff_wm", torch.tensor(8.0))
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
        self.register_buffer("latched_note_hz", torch.tensor(220.0))
        self.register_buffer("latched_accent", torch.tensor(0.0))
        self.register_buffer("latched_bass_mul", torch.tensor(1.0))
        self.register_buffer("lead_freq_cur", torch.tensor(220.0))

        self.register_buffer("aud_dl_bar_4", torch.tensor(0.0))
        self.register_buffer("aud_th_phase_01", torch.tensor(0.0))
        self.register_buffer("smooth_dl_hz", torch.tensor(float(emu_bpm) / 60.0))
        self.register_buffer("smooth_th_hz", torch.tensor(float(emu_bpm) / 30.0))
        self.register_buffer("ping_pulse_gpu", torch.tensor(0.0))

        self.register_buffer("f_root_smooth", torch.tensor(55.0))
        self.register_buffer("lead_phase", torch.tensor(0.0))
        self.register_buffer("lead_mod_phase", torch.tensor(0.0))
        self.register_buffer("word_phases_4", torch.zeros(4))
        self.register_buffer("word_detune_4", torch.zeros(4))
        self.register_buffer("word_freqs_4", torch.tensor([110.0, 165.0, 220.0, 275.0]))
        self.register_buffer("rip_shimmer_phase", torch.tensor(0.0))
        self.register_buffer("rip_shimmer_env", torch.tensor(0.0))
        self.register_buffer("aud_fast_env", torch.tensor(0.02))
        self.register_buffer("aud_slow_env", torch.tensor(0.02))
        self.register_buffer("audio_onset_gpu", torch.tensor(0.0))
        self.register_buffer("g_energy_ema", torch.tensor(0.01))
        self.register_buffer("g_onset_env", torch.tensor(0.0))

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
    def set_mastery_slider(self, mastery_01: float) -> tuple[float, float]:
        """Single macro-slider: 0.0 = Pure Sim WM Psytrance, 1.0 = 100% Brain WM + 0% Stochastic."""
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

        # 1. Extract Full-Band Live EEG Working Memory & Apply SIGReg Online Isotropic Whitening
        # Eliminates static electrode impedance DC offsets so every Hodge mode is 100% steerable!
        w_g_e, w_l_e = core.w_delta_G, core.w_theta_L
        eeg_uG_raw = core.M_word_GxLx120.mean(dim=1)
        eeg_z_now_raw = (
            torch.einsum("g,l,gld->d", w_g_e, w_l_e, core.M_content_GxLx120)
            + 0.30 * core.C_bands_6x120[1]
            + 0.25 * core.C_bands_6x120[2]
            + 0.35 * core.C_bands_6x120[3]
            + 0.35 * core.C_bands_6x120[4]
        )
        eeg_z_next_raw = torch.einsum("g,l,gld->d", w_g_e, torch.roll(w_l_e, 1, 0), core.M_content_GxLx120) + 0.35 * core.C_bands_6x120[3]
        eeg_z_past_raw = torch.einsum("g,l,gld->d", w_g_e, torch.roll(w_l_e, -1, 0), core.M_content_GxLx120) + 0.35 * core.C_bands_6x120[4]

        dz_now = eeg_z_now_raw - self.eeg_z_mean_120
        self.eeg_z_mean_120.add_(dz_now, alpha=0.004)
        self.eeg_z_var_120.lerp_(dz_now * dz_now + 1e-6, 0.004)
        inv_std_120 = torch.rsqrt(self.eeg_z_var_120 + 1e-4)

        eeg_z_now = (dz_now * inv_std_120).clamp(-3.0, 3.0)
        eeg_z_next = ((eeg_z_next_raw - self.eeg_z_mean_120) * inv_std_120).clamp(-3.0, 3.0)
        eeg_z_past = ((eeg_z_past_raw - self.eeg_z_mean_120) * inv_std_120).clamp(-3.0, 3.0)
        eeg_uG = ((eeg_uG_raw - self.eeg_z_mean_120.unsqueeze(0)) * inv_std_120.unsqueeze(0)).clamp(-3.0, 3.0)

        # Latent SNR (D'Agostino et al. 2026): structured slow trajectory variance vs fast step noise
        self.eeg_z_fast_120.lerp_(eeg_z_now, 0.15)
        sig_e = (self.eeg_z_fast_120 * self.eeg_z_fast_120).mean()
        noi_e = ((eeg_z_now - self.eeg_z_fast_120) ** 2).mean() + 1e-5
        self.latent_snr_gpu.lerp_((sig_e / noi_e).clamp(0.0, 20.0), 0.03)

        wb = core.wave_vec_6x2[2]
        eeg_bdir = wb * torch.rsqrt((wb * wb).sum() + 1e-8)

        # Equal-authority spherical blending on S^119 (1:1 parity between Sim WM and Real Brain WM!)
        self.mix_C_6x120.lerp_(sblend_norm_preserving(emu.C_6x120, core.C_bands_6x120, a), 0.14)
        self.mix_word_4x8x120.lerp_(sblend_norm_preserving(emu.M_word_4x8x120, core.M_word_GxLx120, a), 0.12)
        self.mix_uG_4x120.lerp_(sblend_norm_preserving(emu.u_G_4x120, eeg_uG, a), 0.10)
        self.mix_z_now_120.lerp_(sblend_norm_preserving(emu.z_now_120, eeg_z_now, a), 0.25)
        self.mix_z_next_120.lerp_(sblend_norm_preserving(emu.z_next_120, eeg_z_next, a), 0.25)
        self.mix_z_past_120.lerp_(sblend_norm_preserving(emu.z_past_120, eeg_z_past, a), 0.25)
        self.mix_sens_120.lerp_(sblend_norm_preserving(emu.sens_novelty_120, core.sens_novelty_120, a), 0.25)

        bd = (1.0 - a) * emu.beta_dir_2 + a * eeg_bdir
        self.mix_beta_dir_2.lerp_(bd * torch.rsqrt((bd * bd).sum() + 1e-8), 0.05)
        self.mix_gate_120.lerp_((1.0 - a) * emu.gate_in_120 + a * core.gate_in_120, 0.25)
        self.mix_clear_120.lerp_((1.0 - a) * emu.clear_out_120 + a * core.clear_out_120, 0.08)
        self.mix_prosp_120.lerp_((1.0 - a) * emu.prosp_120 + a * core.prosp_120, 0.08)
        self.mix_burst_120.lerp_((1.0 - a) * emu.burst_z_120 + a * core.burst_z_120, 0.20)
        self.mix_tau_ms.lerp_((1.0 - a) * emu.int_tau_ms + a * core.int_tau_ms, 0.05)

        sm = sblend_norm_preserving(emu.z_now_120, core.s_state_120, a)
        self.aud_s_state.lerp_(sm * torch.rsqrt((sm * sm).sum() + 1e-6), 0.10)

        # 2. Blended High-Frequency Working Memory Innovation Vector z_wm_120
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

        # 3. Effective Dimensionality D_eff (Participation Ratio of 32x120 WM Manifold)
        Xc = self.mix_word_4x8x120.reshape(32, NUM_PAIRS)
        Xc = Xc - Xc.mean(dim=0, keepdim=True)
        G32 = torch.mm(Xc, Xc.T)
        tr_g = torch.diagonal(G32).sum().clamp(min=1e-6)
        self.d_eff_wm.lerp_(((tr_g * tr_g) / ((G32 * G32).sum() + 1e-8)).clamp(1.0, 32.0), 0.05)

        # 4. Confidence-Weighted Kuramoto Tempo Lock (no artificial 3.7 Hz Theta clamp!)
        a_tempo_dl = a * (core.R_delta * core.R_delta).clamp(0.0, 1.0)
        a_tempo_th = a * (core.R_theta * core.R_theta).clamp(0.0, 1.0)
        self.smooth_dl_hz.lerp_((1.0 - a_tempo_dl) * emu.dl_hz + a_tempo_dl * core.dl_freq_hz.clamp(1.85, 2.55), 0.02)
        self.smooth_th_hz.lerp_((1.0 - a_tempo_th) * (self.smooth_dl_hz * 2.0) + a_tempo_th * (self.smooth_dl_hz * 2.0), 0.03)

        dl_pull = (1.0 - a) * 0.25 * torch.sin((emu.bar_phase_4 - self.aud_dl_bar_4) * (0.5 * math.pi)) + a * (0.12 * core.R_delta) * torch.sin((core.dl_phase_01 - self.aud_dl_bar_4.remainder(1.0)) * (2.0 * math.pi))
        th_pull = (1.0 - a) * 0.30 * torch.sin((emu.th_phase_01 - self.aud_th_phase_01) * (2.0 * math.pi)) + a * (0.15 * core.R_theta) * torch.sin((core.th_phase_01 - self.aud_th_phase_01) * (2.0 * math.pi))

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
    def _render_pro_dj_psytrance_gpu(self, bar_p4, dl_p, th_p, gate, with_kick_bass: bool = True):
        N, inv_fs = self.block_size, 1.0 / float(self.audio_fs)
        z_now, C6, z_drv = self.mix_z_now_120, self.mix_C_6x120, self.z_drive_120
        u_now = z_now * torch.rsqrt((z_now * z_now).sum() + 1e-6)
        self.osc_env_120.lerp_(u_now.abs() * 14.0 + self.mix_burst_120 * 0.9, 0.18)

        # 1. Hodge Embedding + Innovation z_drive -> Slow-Smoothed DJ Macro Config
        g_now = torch.mv(self.U_grad_15x120, z_now)
        self.last_g_now_15.copy_(g_now)
        c_curl = torch.mv(self.U_curl_105x120, C6[4] + z_now + 0.25 * z_drv)
        g_words = torch.mm(self.mix_uG_4x120, self.U_grad_15x120.T)

        curl_e8 = torch.sqrt(torch.mv(self.curl_grp_8x105, c_curl * c_curl) + 1e-7)
        curl_s8 = torch.mv(self.curl_grp_8x105, c_curl)
        self.dj_curl_e8.lerp_(curl_e8, 0.015)
        self.dj_curl_s8.lerp_(curl_s8, 0.015)

        step_16_now = (bar_p4[0] * 4.0).floor().to(torch.long).remainder(16)
        is_new_step = (step_16_now != self.prev_step_16).to(torch.float32)
        self.prev_step_16.copy_(step_16_now)

        # 2. 32-Band Orthonormal Spectral Noise Basis (Stochastic <-> 100% Deterministic 120-D WM!)
        noise_L_N, noise_R_N, note_drive_8, micro_drift_8 = self.stoch_basis.sample_step_and_synthesize_noise_gpu(
            wm_highfreq_120=self.wm_hf_120,
            wm_syll_g8=g_now[5:13],
            wm_curl_s8=self.dj_curl_s8,
            is_new_step=is_new_step,
            stochastic_t=self.stochastic_gpu,
        )

        gate_lvl = self.mix_gate_120.mean()
        prosp_lvl = self.mix_prosp_120.mean()
        self.dj_clear_smooth.lerp_(self.mix_clear_120.mean(), 0.04)
        tau_n = ((self.mix_tau_ms - 25.0) / 70.0).clamp(0.0, 1.0)

        self.dj_acid_fc.lerp_(
            (380.0 + 4200.0 * torch.sigmoid(g_now[1] * 2.8 + self.dj_curl_e8[0] * 2.2 + micro_drift_8[0] * 0.45 - 0.2)).clamp(280.0, 5600.0),
            0.025,
        )
        self.dj_acid_q.lerp_((1.8 + 2.4 * tau_n + 1.1 * self.dj_curl_e8[2] + 0.4 * micro_drift_8[2].abs()).clamp(1.6, 4.8), 0.025)
        self.dj_bass_bite.lerp_((620.0 + 1450.0 * torch.sigmoid(g_now[2] * 2.5 + self.dj_curl_e8[3] * 2.0 + micro_drift_8[3] * 0.4)).clamp(480.0, 2200.0), 0.025)

        # 3. STEP-LATCHED 16TH-NOTE SEQUENCER WITH ORTHOGONAL SYLLABLE SALIENCE GATING
        raw_sal = g_now[14] + 0.50 * g_now[0]
        d_sal = raw_sal - self.syll_salience_ema
        self.syll_salience_ema.add_(d_sal * 0.04)
        self.syll_salience_var.lerp_(d_sal * d_sal, 0.04)
        sal_z = (d_sal * torch.rsqrt(self.syll_salience_var + 0.01)).clamp(-3.0, 3.0)
        self.last_sal_z.copy_(sal_z)
        brain_step_gate = torch.sigmoid((sal_z - 0.05) * 3.2) * (0.35 + 0.65 * gate_lvl)
        eff_step_gate = (1.0 - self.eeg_mix_gpu) * gate_lvl + self.eeg_mix_gpu * brain_step_gate

        step_scores_8 = g_now[5:13] * 2.4 + note_drive_8 * (0.45 + 0.45 * self.stochastic_gpu)
        deg_idx = torch.argmax(step_scores_8)
        deg_ratio = self.phrygian_8.index_select(0, deg_idx.view(1)).squeeze(0)
        oct_reg = torch.where(prosp_lvl + 0.25 * micro_drift_8[5] > 0.30, 8.0, 4.0)
        cand_hz = (self.f_root_smooth * oct_reg * deg_ratio).clamp(165.0, 1100.0)
        cand_acc = torch.where(eff_step_gate > 0.26, ((eff_step_gate - 0.22) / 0.78).clamp(0.25, 1.0), torch.zeros_like(eff_step_gate))
        b_score = g_now[13] * 1.8 + 0.20 * z_drv[42]
        cand_bmul = torch.where(b_score > 0.35, 1.06667, torch.where(b_score < -0.35, 2.0, 1.0))

        self.latched_note_hz.copy_(self.latched_note_hz * (1.0 - is_new_step) + cand_hz * is_new_step)
        self.latched_accent.copy_(self.latched_accent * (1.0 - is_new_step) + cand_acc * is_new_step)
        self.latched_bass_mul.copy_(self.latched_bass_mul * (1.0 - is_new_step) + cand_bmul * is_new_step)

        slide_a = torch.where(prosp_lvl > 0.30, self._slide_slow, self._slide_fast)
        self.lead_freq_cur.lerp_(self.latched_note_hz, slide_a)

        # 4. DELTA KICK + PHASE-LOCKED THETA ROLLING 16TH BASS (Mono < 185 Hz)
        dl_period = 1.0 / self.smooth_dl_hz.clamp(1.20, 3.00)
        t_k = dl_p * dl_period
        phi_k = 2.0 * math.pi * (self.f_root_smooth * t_k + (380.0 / 85.0) * (1.0 - torch.exp(-85.0 * t_k)))
        k_env = (1.0 - torch.exp(-t_k * 750.0)) * torch.exp(-t_k * 15.0) * torch.sigmoid((0.215 - dl_p) * 70.0)
        k_click = torch.sin(2.0 * math.pi * 2200.0 * t_k) * torch.exp(-t_k * 600.0) * 0.18
        kick_drv = (1.0 - 0.92 * self.dj_clear_smooth).clamp(0.0, 1.0)
        kick_N = (torch.sin(phi_k) + k_click) * k_env * (0.85 * kick_drv * gate)

        th_sub_p = (th_p * 2.0).remainder(1.0)
        sub_period = 0.5 / self.smooth_th_hz.clamp(3.20, 9.00)
        t_b = th_sub_p * sub_period
        duck_k = torch.sigmoid((dl_p - 0.22) * 75.0) * torch.sigmoid((0.985 - dl_p) * 90.0)
        f_bass = (self.f_root_smooth * self.latched_bass_mul).clamp(48.0, 115.0)
        ph_b = (2.0 * math.pi * f_bass * t_b).remainder(2.0 * math.pi)

        b_env = (1.0 - torch.exp(-t_b * 900.0)) * torch.exp(-t_b * 13.5) * duck_k
        fc_b = (135.0 + self.dj_bass_bite * torch.exp(-t_b * 28.0)).clamp(120.0, 2400.0)
        rb = (self.harm_10[:, None] * f_bass) / fc_b[None, :]
        bass_saw = (torch.sin(self.harm_10[:, None] * ph_b[None, :]) * (self.saw_amp_10[:, None] / (1.0 + rb ** 4))).sum(dim=0)
        bass_sub = torch.sin(ph_b) * 0.62
        bass_N = torch.tanh((bass_saw * 0.62 + bass_sub) * 1.18) * b_env * (0.72 * kick_drv * gate)
        low_raw = (kick_N + bass_N) if with_kick_bass else (bass_sub * 0.35 * gate)

        # 5. 32-BAND SPECTRAL NOISE BASIS + 16-OSCILLATOR 909 METALLIC MATRIX + BREAKDOWN RISER
        ph_m16 = (self.metal_phases_16[:, None] + self.metal_inc_16[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        self.metal_phases_16.copy_(ph_m16[:, -1])
        w_m16 = (0.45 + 0.55 * torch.tanh(z_drv[0:16])) * 0.16
        fm_m16 = z_drv[16:32].clamp(-2.0, 2.0) * 1.6
        ph_mod16 = torch.roll(ph_m16, shifts=5, dims=0)
        metal_tex_N = (w_m16[:, None] * torch.sin(ph_m16 + fm_m16[:, None] * torch.sin(ph_mod16))).sum(dim=0)
        metal_hp_N = metal_tex_N - torch.roll(metal_tex_N, 1) * 0.78

        sens_lvl = torch.sqrt((self.mix_sens_120 ** 2).sum() * (1.0 / float(NUM_PAIRS)) + 1e-8)
        t_off8 = (dl_p + 0.5).remainder(1.0) * dl_period
        hat_open_decay = 22.0 + 35.0 * (1.0 - self.dj_curl_e8[4].clamp(0.0, 1.0))
        riser_env = self.dj_clear_smooth * (0.25 + 0.75 * tau_n) * 0.30
        h_env = (torch.exp(-t_off8 * hat_open_decay) * (0.34 * kick_drv) + torch.exp(-t_b * 65.0) * (sens_lvl * 0.48).clamp(0.0, 0.28) + riser_env) * gate
        hat_L_N = (0.65 * noise_L_N + 0.35 * metal_hp_N) * h_env
        hat_R_N = (0.65 * noise_R_N + 0.35 * metal_hp_N) * h_env

        # 6. ANALOG TB-303 LATCHED ACID LEAD + DOTTED 3/16th STEREO PING-PONG DELAY
        l_inc = self.lead_freq_cur * (2.0 * math.pi * inv_fs)
        ph_l = (self.lead_phase + l_inc * self.t_idx_1_N).remainder(2.0 * math.pi)
        ph_lm = (self.lead_mod_phase + (l_inc * 2.0) * self.t_idx_1_N).remainder(2.0 * math.pi)
        self.lead_phase.copy_(ph_l[-1]); self.lead_mod_phase.copy_(ph_lm[-1])

        acid_decay = (22.0 - 13.0 * tau_n).clamp(7.0, 24.0)
        acid_env = (1.0 - torch.exp(-t_b * 650.0)) * torch.exp(-t_b * acid_decay) * self.latched_accent
        fc_step = (self.dj_acid_fc * (0.45 + 1.35 * torch.exp(-t_b * 18.0))).clamp(220.0, 7500.0)
        rl = (self.harm_14[:, None] * self.lead_freq_cur) / fc_step[None, :]
        rl2 = rl * rl
        h_303 = (1.0 / torch.sqrt((1.0 - rl2) ** 2 + rl2 / (self.dj_acid_q ** 2) + 0.08)) * (1.0 / (1.0 + 0.25 * rl2))
        fm_bite = (0.05 + 0.38 * self.dj_curl_e8[1] + 0.12 * micro_drift_8[1].abs()).clamp(0.05, 0.60)
        acid_dry = (
            torch.sin(self.harm_14[:, None] * ph_l[None, :] + (torch.sin(ph_lm) * fm_bite)[None, :])
            * (self.saw_amp_14[:, None] * h_303)
        ).sum(dim=0)
        acid_dry = torch.tanh(acid_dry * 0.72) * acid_env * (0.58 * gate)

        acid_pan = torch.tanh(self.dj_curl_s8[6] * 2.0 + 0.35 * micro_drift_8[6]) * 0.55
        dry_l = acid_dry * 0.5 * (1.0 - acid_pan)
        dry_r = acid_dry * 0.5 * (1.0 + acid_pan)

        d_len = (0.75 * float(self.audio_fs) / self.smooth_dl_hz.clamp(1.20, 3.00)).to(torch.long).clamp(256, DELAY_BUF_LEN - N - 1)
        r_idx = (self.delay_ptr - d_len + self.t_idx_0_N_long).remainder(DELAY_BUF_LEN)
        w_idx = (self.delay_ptr + self.t_idx_0_N_long).remainder(DELAY_BUF_LEN)
        del_l = self.delay_buf_2xL[0].index_select(0, r_idx)
        del_r = self.delay_buf_2xL[1].index_select(0, r_idx)
        fb = (0.28 + 0.32 * tau_n + 0.14 * micro_drift_8[7].abs()).clamp(0.18, 0.68)
        self.delay_buf_2xL[0].index_copy_(0, w_idx, dry_l + del_r * fb)
        self.delay_buf_2xL[1].index_copy_(0, w_idx, dry_r + del_l * fb)
        self.delay_ptr.copy_((self.delay_ptr + N).remainder(DELAY_BUF_LEN))

        lead_l = dry_l + del_l * 0.58
        lead_r = dry_r + del_r * 0.58

        # 7. LUSH 4-WORD ORTHOGONAL ATMOSPHERIC PAD + 89.5 Hz CO-RIPPLE SPARKLE
        w_shift = torch.tanh(g_words[:, 0] * 1.4) * 0.04
        self.word_freqs_4.lerp_((self.f_root_smooth * 2.0 * self.word_harm_4 * (1.0 + w_shift)).clamp(95.0, 900.0), 0.008)
        w_inc = self.word_freqs_4 * (2.0 * math.pi * inv_fs)
        det_mul = 1.003 + 0.004 * micro_drift_8[4].abs().clamp(0.0, 1.0)
        ph_w = (self.word_phases_4[:, None] + w_inc[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        ph_wd = (self.word_detune_4[:, None] + (w_inc * det_mul)[:, None] * self.t_idx_1_N[None, :]).remainder(2.0 * math.pi)
        self.word_phases_4.copy_(ph_w[:, -1]); self.word_detune_4.copy_(ph_wd[:, -1])

        we4 = torch.sqrt((g_words * g_words).sum(dim=1) + 1e-6)
        pad_boost = 0.22 + 0.18 * tau_n + 0.22 * self.dj_clear_smooth
        wg4 = (we4 / (we4.sum() + 1e-6)) * pad_boost
        wp4 = torch.tanh(g_words[:, 1] * 1.8) * 0.78
        ww = (torch.sin(ph_w) * 0.65 + torch.sin(ph_wd) * 0.35) * (0.55 + 0.45 * duck_k)[None, :]
        pad_l = (ww * (wg4 * 0.5 * (1.0 - wp4))[:, None]).sum(dim=0) * gate
        pad_r = (ww * (wg4 * 0.5 * (1.0 + wp4))[:, None]).sum(dim=0) * gate

        rip_rms = torch.sqrt((self.mix_burst_120 ** 2).sum() * (1.0 / float(NUM_PAIRS)) + 1e-8)
        self.rip_shimmer_env.lerp_(torch.relu(rip_rms - 0.15).clamp(0.0, 1.0), 0.14)
        f_rip = (self.f_root_smooth * 32.0).clamp(1600.0, 6400.0)
        ph_ra = (self.rip_shimmer_phase + (f_rip * 2.0 * math.pi * inv_fs) * self.t_idx_1_N).remainder(2.0 * math.pi)
        self.rip_shimmer_phase.copy_(ph_ra[-1])
        rip_air = (torch.sin(ph_ra) * 0.6 + torch.sin(ph_ra * 1.5) * 0.4) * self.rip_shimmer_env * (0.20 * gate)

        xh = torch.stack([
            lead_l + pad_l + hat_L_N * 0.85 + rip_air,
            lead_r + pad_r + hat_R_N * 0.85 - rip_air,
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
        hl, hr, lr = self._render_pro_dj_psytrance_gpu(bar_p4, dl_p, th_p, gate, with_kick_bass=True)
        low_m = torch.tanh(lr * 1.08) * 0.72
        self.high_rms_ema.lerp_(torch.sqrt(((hl * hl).sum() + (hr * hr).sum()) * (0.5 / float(self.block_size)) + 1e-8), 0.04)
        hg = (self.wet_mix * 1.15) * torch.rsqrt(1.0 + 1.2 * self.high_rms_ema * self.high_rms_ema)
        m = torch.stack([low_m + hl * hg, low_m + hr * hg], dim=1)
        self.static_out_stereo.copy_(m * torch.rsqrt(1.0 + 0.14 * m * m) * 0.94)
        return self.static_out_stereo

    @torch.no_grad()
    def process_generator_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        bar_p4, dl_p, th_p, gate = self._step_blended_working_memory_gpu(core)
        hl, hr, lr = self._render_pro_dj_psytrance_gpu(bar_p4, dl_p, th_p, gate, with_kick_bass=False)
        low_m = torch.tanh(lr * 1.05) * 0.58
        self.high_rms_ema.lerp_(torch.sqrt(((hl * hl).sum() + (hr * hr).sum()) * (0.5 / float(self.block_size)) + 1e-8), 0.04)
        hg = 1.20 * torch.rsqrt(1.0 + 1.2 * self.high_rms_ema * self.high_rms_ema)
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
        hl, hr, lr = self._render_pro_dj_psytrance_gpu(bar_p4, dl_p, th_p, gate, with_kick_bass=False)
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
                self.latched_note_hz, self.latched_accent, self.last_sal_z, self.dj_clear_smooth,
                self.last_g_now_15[1],
            ]),
        ])
        self.static_stats_64.copy_(vec64)
        self.static_ch_rms_16.copy_(core.ch_rms_16)

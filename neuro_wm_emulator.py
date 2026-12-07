#!/usr/bin/env python3
"""
===================================================================================
neuro_wm_emulator.py — Full-Rank 23,040-D Ideal Working Memory Psytrance Emulator
===================================================================================
Simulates an idealized 26-mm cortical patch holding a 4-Word x 8-Syllable x 120-Dipole
Working Memory state:
- 4 Orthogonal Delta Word subspaces rotated via 90-deg FIFO Givens rotation (Yang & Yu 2026)
- 16 Discrete Theta-scanned syllable slots with Phrygian rank coding & salience contrast
  (Fan et al. 2024; Chen et al. 2024; Han & Miller 2026)
- Traveling-wave spiral vortex across all 105 Hodge Curl modes (Bieri 2014; Alamia 2026)
- Activity-Silent Push-Pull Gate-In & Bar-16 Beta Clear-Out Breakdown (Miller et al. 2018)
===================================================================================
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_geometry import G_DELTA_SLOTS, L_THETA_SLOTS, NUM_BANDS, NUM_PAIRS


class IdealWMPsytranceEmulator(nn.Module):
    """Generates rock-steady, full-rank 23,040-D WM embeddings for Pro-DJ Psytrance scaffolding."""

    def __init__(
        self,
        U_120x120: torch.Tensor,
        audio_fs: int = 48000,
        block_size: int = 64,
        bpm: float = 138.0,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.device = device or U_120x120.device
        self.dt_block = float(block_size) / float(audio_fs)
        self.dl_hz_val = float(bpm) / 60.0        # 2.30 Hz = 138 BPM (Delta Beat)
        self.th_hz_val = self.dl_hz_val * 2.0     # 4.60 Hz (Theta = 2 cycles/beat -> 4x 16th steps)

        U = U_120x120.to(device=self.device, dtype=torch.float32)
        self.register_buffer("U_120x120", U)

        # 1. 4 Orthogonal Delta Word embeddings (Fan et al. 2024 global rank axis G)
        w_pat = torch.zeros(G_DELTA_SLOTS, NUM_PAIRS, device=self.device)
        for g, (a, b, c, e) in enumerate(((0, 4, 15, 28), (1, 5, 41, 54), (2, 6, 67, 80), (3, 7, 93, 106))):
            w_pat[g] = 0.65 * U[a] + 0.40 * U[b] + 0.45 * U[c] + 0.30 * U[e]
        w_pat = w_pat * torch.rsqrt((w_pat * w_pat).sum(dim=1, keepdim=True) + 1e-8)
        self.register_buffer("word_proto_4x120", w_pat)

        # 2. 16 Discrete 16th-Note Psytrance Acid Motif Embeddings (sparse hypnotic pattern with RESTS)
        # (note_deg in 0..7 Phrygian, accent 0=REST / 0.6..1.0=squelch, bass_jump 0=root / 1=b2 / 2=oct)
        motif_16 = (
            (0, 0.00, 0), (1, 0.72, 0), (0, 0.00, 0), (4, 0.95, 0),  # Beat 1: rest, b2, rest, 5th
            (0, 0.00, 0), (0, 0.00, 0), (1, 0.68, 0), (3, 0.85, 1),  # Beat 2: rest, rest, b2, 4th (b2 bass)
            (0, 0.00, 0), (4, 0.75, 0), (5, 0.88, 0), (0, 0.00, 0),  # Beat 3: rest, 5th, b6, rest
            (0, 0.00, 0), (7, 1.00, 0), (6, 0.78, 2), (4, 0.65, 1),  # Beat 4: rest, OCT, b7, 5th
        )
        step_emb_16x120 = torch.zeros(16, NUM_PAIRS, device=self.device)
        step_acc_16 = torch.zeros(16, device=self.device)
        step_bass_16 = torch.zeros(16, device=self.device)
        for s_i, (deg, acc, b_jmp) in enumerate(motif_16):
            # Gradient modes 5..12 encode Phrygian degrees; Curl modes 15..119 encode step texture
            v = U[5 + (deg % 8)] * (0.35 + 0.85 * acc) + 0.40 * U[15 + ((s_i * 7) % 105)]
            if b_jmp == 1:
                v = v + 0.75 * U[13]
            elif b_jmp == 2:
                v = v - 0.75 * U[13]
            # Salience contrast along Gradient mode 14: active notes positive, rests negative
            v = v + (0.55 if acc > 0.1 else -0.45) * U[14]
            step_emb_16x120[s_i] = v * torch.rsqrt((v * v).sum() + 1e-8)
            step_acc_16[s_i] = acc
            step_bass_16[s_i] = float(b_jmp)

        self.register_buffer("step_emb_16x120", step_emb_16x120)
        self.register_buffer("step_acc_16", step_acc_16)
        self.register_buffer("step_bass_16", step_bass_16)
        self.register_buffer("sens_step_16", torch.tensor(
            [0.10, 0.35, 0.95, 0.40,  0.10, 0.35, 0.95, 0.55,
             0.10, 0.35, 0.95, 0.40,  0.15, 0.45, 1.00, 0.70], device=self.device
        ))

        # Orthonormal spiral traveling-wave coordinates across all 105 Hodge Curl modes
        curl_idx = torch.arange(105, device=self.device, dtype=torch.float32)
        self.register_buffer("curl_k_105", curl_idx * (2.0 * math.pi / 105.0))
        self.register_buffer("U_curl_105x120", U[15:120].contiguous())

        self.register_buffer("dl_hz", torch.tensor(self.dl_hz_val, device=self.device))
        self.register_buffer("th_hz", torch.tensor(self.th_hz_val, device=self.device))
        self.register_buffer("bar_phase_4", torch.tensor(0.0, device=self.device))
        self.register_buffer("macro_phase_64", torch.tensor(0.0, device=self.device))
        self.register_buffer("dl_phase_01", torch.tensor(0.0, device=self.device))
        self.register_buffer("th_phase_01", torch.tensor(0.0, device=self.device))

        self.register_buffer("u_G_4x120", w_pat.clone())
        self.register_buffer("M_word_4x8x120", torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS, device=self.device))
        self.register_buffer("C_6x120", torch.zeros(NUM_BANDS, NUM_PAIRS, device=self.device))
        self.register_buffer("z_now_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("z_next_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("z_past_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("sens_novelty_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("gate_in_120", torch.full((NUM_PAIRS,), 0.65, device=self.device))
        self.register_buffer("clear_out_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("prosp_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("burst_z_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("int_tau_ms", torch.tensor(48.0, device=self.device))
        self.register_buffer("beta_dir_2", torch.tensor([1.0, 0.0], device=self.device))
        self.to(self.device)

    @torch.no_grad()
    def step_block_gpu(self) -> None:
        d_beat = self.dl_hz * self.dt_block
        self.bar_phase_4.add_(d_beat).remainder_(4.0)
        self.macro_phase_64.add_(d_beat).remainder_(64.0)

        dl_p = self.bar_phase_4.remainder(1.0)
        th_p = (dl_p * 2.0).remainder(1.0)
        self.dl_phase_01.copy_(dl_p)
        self.th_phase_01.copy_(th_p)

        # Exact discrete 16th-note index (0..15)
        step_16 = (self.bar_phase_4 * 4.0).floor().to(torch.long).remainder(16)
        next_16 = (step_16 + 1).remainder(16)
        past_16 = (step_16 + 15).remainder(16)
        g_idx = (step_16 // 4).view(1)

        # 16-bar DJ macro arc + 4-bar FIFO orthogonal rotation (Yang & Yu 2026)
        phi_macro = self.macro_phase_64 * (2.0 * math.pi / 64.0)
        build_arc = 0.50 + 0.50 * torch.sin(phi_macro - 0.5 * math.pi)
        rot_ang = (self.macro_phase_64 * 0.0625) * (0.5 * math.pi)
        cr, sr = torch.cos(rot_ang), torch.sin(rot_ang)

        W0, W1, W2, W3 = self.word_proto_4x120[0], self.word_proto_4x120[1], self.word_proto_4x120[2], self.word_proto_4x120[3]
        uG = torch.stack([cr * W0 - sr * W2, cr * W1 - sr * W3, sr * W0 + cr * W2, sr * W1 + cr * W3], dim=0)
        self.u_G_4x120.copy_(uG)

        z_now = self.step_emb_16x120.index_select(0, step_16.view(1)).squeeze(0)
        z_next = self.step_emb_16x120.index_select(0, next_16.view(1)).squeeze(0)
        z_past = self.step_emb_16x120.index_select(0, past_16.view(1)).squeeze(0)
        word_cur = uG.index_select(0, g_idx).squeeze(0)

        # Full-rank 4x8x120 tensor for Visualizer & D_eff
        step_grid_4x4 = self.step_emb_16x120.view(4, 4, NUM_PAIRS)
        self.M_word_4x8x120[:, 0::2, :].copy_(0.45 * uG.unsqueeze(1) + 0.75 * step_grid_4x4)
        self.M_word_4x8x120[:, 1::2, :].copy_(0.45 * uG.unsqueeze(1) + 0.75 * torch.roll(step_grid_4x4, shifts=-1, dims=1))

        macro_vec = (build_arc * 1.4 - 0.6) * self.U_120x120[1] + (0.4 + 0.6 * build_arc) * self.U_120x120[2]
        self.z_now_120.copy_(z_now + 0.35 * macro_vec)
        self.z_next_120.copy_(z_next + 0.35 * macro_vec)
        self.z_past_120.copy_(z_past + 0.35 * macro_vec)

        # Bar-16 Beta Clear-Out Breakdown (Miller et al. 2018)
        bar8_pos = self.macro_phase_64.remainder(32.0)
        is_break = torch.sigmoid((bar8_pos - 30.1) * 6.0) * torch.sigmoid((31.9 - bar8_pos) * 10.0)
        acc_now = self.step_acc_16.index_select(0, step_16.view(1)).squeeze(0)
        gate_val = (acc_now * (0.45 + 0.55 * build_arc) * (1.0 - 0.35 * is_break)).clamp(0.0, 1.0)
        clear_val = (0.04 + 0.88 * is_break).clamp(0.0, 0.96)
        prosp_val = torch.sin(bar8_pos * (2.0 * math.pi / 32.0) - 0.5 * math.pi) * 0.75

        dip_mod = 0.85 + 0.30 * z_now.abs()
        self.gate_in_120.copy_((gate_val * dip_mod).clamp(0.0, 1.0))
        self.clear_out_120.fill_(1.0).mul_(clear_val)
        self.prosp_120.copy_((prosp_val * (0.80 + 0.40 * word_cur)).clamp(-1.0, 1.0))
        self.int_tau_ms.copy_(35.0 + 55.0 * build_arc)

        # Traveling-wave spiral vortex across all 105 Hodge Curl modes (Bieri 2014; Alamia 2026)
        tw_phase = self.bar_phase_4 * (2.0 * math.pi) + phi_macro * 3.0
        curl_wave_105 = (
            torch.sin(self.curl_k_105 * 3.0 - tw_phase) * 0.55
            + torch.cos(self.curl_k_105 * 7.0 + tw_phase * 0.5) * 0.45
        )
        spiral_120 = torch.mv(self.U_curl_105x120.T, curl_wave_105)
        spiral_120 = spiral_120 * torch.rsqrt((spiral_120 * spiral_120).sum() + 1e-8)

        sens_e = self.sens_step_16.index_select(0, step_16.view(1)).squeeze(0) * (0.55 + 0.45 * build_arc)
        self.sens_novelty_120.copy_(sens_e * (0.65 * self.U_120x120[112] + 0.75 * spiral_120))

        rip_trig = torch.exp(-0.5 * ((bar8_pos - 31.70) / 0.18) ** 2)
        self.burst_z_120.copy_(rip_trig.clamp(0.0, 1.0) * (1.2 + 0.6 * spiral_120.abs()))

        self.C_6x120[0].copy_(word_cur)
        self.C_6x120[1].copy_(z_now)
        self.C_6x120[2].copy_(-0.70 * word_cur + 0.35 * z_past)
        self.C_6x120[3].copy_(z_next + 0.25 * spiral_120)
        self.C_6x120[4].copy_(z_now + 0.45 * spiral_120 + 0.25 * self.sens_novelty_120)
        self.C_6x120[5].copy_(self.burst_z_120 * 0.5 + 0.30 * spiral_120)
        self.beta_dir_2[0].copy_(torch.cos(phi_macro))
        self.beta_dir_2[1].copy_(torch.sin(phi_macro))


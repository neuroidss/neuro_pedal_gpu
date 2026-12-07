#!/usr/bin/env python3
"""Full-Rank 23,040-D Ideal Working Memory Psytrance Emulator with Feigenbaum 4.6692 Fractal Cascade."""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_geometry import G_DELTA_SLOTS, L_THETA_SLOTS, NUM_BANDS, NUM_PAIRS

FEIGEN_DELTA = 4.669201609
FEIGEN_ALPHA = 2.502907875


class IdealWMPsytranceEmulator(nn.Module):
    """Generates full-rank 23,040-D WM embeddings with continuous Feigenbaum 4.6692 fractal unfolding."""

    def __init__(
        self,
        U_120x120: torch.Tensor,
        audio_fs: int = 48000,
        block_size: int = 64,
        bpm: float = 138.0,
        complexity: float = 0.35,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.device = device or U_120x120.device
        self.dt_block = float(block_size) / float(audio_fs)
        self.dl_hz_val = float(bpm) / 60.0
        self.th_hz_val = self.dl_hz_val * 2.0

        U = U_120x120.to(device=self.device, dtype=torch.float32)
        self.register_buffer("U_120x120", U)

        w_pat = torch.zeros(G_DELTA_SLOTS, NUM_PAIRS, device=self.device)
        for g, (a, b, c, e) in enumerate(((0, 4, 15, 28), (1, 5, 41, 54), (2, 6, 67, 80), (3, 7, 93, 106))):
            w_pat[g] = 0.65 * U[a] + 0.40 * U[b] + 0.45 * U[c] + 0.30 * U[e]
        w_pat = w_pat * torch.rsqrt((w_pat * w_pat).sum(dim=1, keepdim=True) + 1e-8)
        self.register_buffer("word_proto_4x120", w_pat)

        motif_16 = (
            (0, 0.00, 0), (1, 0.72, 0), (0, 0.00, 0), (4, 0.95, 0),
            (0, 0.00, 0), (0, 0.00, 0), (1, 0.68, 0), (3, 0.85, 1),
            (0, 0.00, 0), (4, 0.75, 0), (5, 0.88, 0), (0, 0.00, 0),
            (0, 0.00, 0), (7, 1.00, 0), (6, 0.78, 2), (4, 0.65, 1),
        )
        step_emb_16x120 = torch.zeros(16, NUM_PAIRS, device=self.device)
        step_acc_16 = torch.zeros(16, device=self.device)
        step_bass_16 = torch.zeros(16, device=self.device)
        for s_i, (deg, acc, b_jmp) in enumerate(motif_16):
            v = U[5 + (deg % 8)] * (0.35 + 0.85 * acc) + 0.40 * U[15 + ((s_i * 7) % 105)]
            if b_jmp == 1:
                v = v + 0.75 * U[13]
            elif b_jmp == 2:
                v = v - 0.75 * U[13]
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

        curl_idx = torch.arange(105, device=self.device, dtype=torch.float32)
        self.register_buffer("curl_k_105", curl_idx * (2.0 * math.pi / 105.0))
        self.register_buffer("U_curl_105x120", U[15:120].contiguous())

        # Precompute 5 Feigenbaum Fractal Sub-Branch Projectors across all 105 Curl Modes
        feigen_proj_5x120 = torch.zeros(5, NUM_PAIRS, device=self.device)
        for m in range(5):
            scale_a = FEIGEN_ALPHA ** (-(m + 1))
            m_start = 15 + (((m + 1) * 19) % 85)
            v_m = torch.zeros(NUM_PAIRS, device=self.device)
            for b in range(4):
                k = min(119, m_start + b * 5)
                v_m = v_m + scale_a * U[k]
            feigen_proj_5x120[m] = v_m
        self.register_buffer("feigen_proj_5x120", feigen_proj_5x120)
        self.register_buffer("feigen_pow2_5", torch.tensor([4.0, 8.0, 16.0, 32.0, 64.0], device=self.device))

        self.register_buffer("complexity_gpu", torch.tensor(float(max(0.0, min(1.0, complexity))), device=self.device))
        self.register_buffer("dl_hz", torch.tensor(self.dl_hz_val, device=self.device))
        self.register_buffer("th_dl_ratio", torch.tensor(2.0, device=self.device))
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
        phi_c = self.complexity_gpu.clamp(0.0, 1.0)
        self.th_dl_ratio.copy_(2.0 + (FEIGEN_DELTA - 2.0) * (phi_c * phi_c))
        self.th_hz.copy_(self.dl_hz * self.th_dl_ratio)

        d_beat = self.dl_hz * self.dt_block
        self.bar_phase_4.add_(d_beat).remainder_(4.0)
        self.macro_phase_64.add_(d_beat).remainder_(64.0)

        dl_p = self.bar_phase_4.remainder(1.0)
        th_p = (dl_p * self.th_dl_ratio).remainder(1.0)
        self.dl_phase_01.copy_(dl_p)
        self.th_phase_01.copy_(th_p)

        step_16 = (self.bar_phase_4 * 4.0).floor().to(torch.long).remainder(16)
        next_16 = (step_16 + 1).remainder(16)
        past_16 = (step_16 + 15).remainder(16)
        g_idx = (step_16 // 4).view(1)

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

        # Feigenbaum Renormalization Cascade (delta = 4.6692016, alpha = 2.5029078)
        tw_phase = self.bar_phase_4 * (2.0 * math.pi) + phi_macro * 3.0
        r_bif = 3.0 + 0.98 * torch.pow(phi_c + 1e-6, 1.0 / math.log(FEIGEN_DELTA))
        x1 = r_bif * (0.5 + 0.35 * torch.sin(tw_phase)) * (0.5 - 0.35 * torch.sin(tw_phase))
        x2 = r_bif * x1 * (1.0 - x1)
        x3 = r_bif * x2 * (1.0 - x2)
        x4 = r_bif * x3 * (1.0 - x3)
        x5 = r_bif * x4 * (1.0 - x4)
        x_vec5 = (torch.stack([x1, x2, x3, x4, x5]) - 0.5) * (2.2 * phi_c) * torch.sin(self.bar_phase_4 * self.feigen_pow2_5 * (2.0 * math.pi))
        feigen_120 = torch.mv(self.feigen_proj_5x120.T, x_vec5)

        step_grid_4x4 = self.step_emb_16x120.view(4, 4, NUM_PAIRS)
        self.M_word_4x8x120[:, 0::2, :].copy_(0.45 * uG.unsqueeze(1) + 0.70 * step_grid_4x4 + feigen_120.view(1, 1, NUM_PAIRS))
        self.M_word_4x8x120[:, 1::2, :].copy_(0.45 * uG.unsqueeze(1) + 0.70 * torch.roll(step_grid_4x4, shifts=-1, dims=1) - (feigen_120 / FEIGEN_ALPHA).view(1, 1, NUM_PAIRS))

        macro_vec = (build_arc * 1.4 - 0.6) * self.U_120x120[1] + (0.4 + 0.6 * build_arc) * self.U_120x120[2]
        self.z_now_120.copy_(z_now + 0.35 * macro_vec + feigen_120)
        self.z_next_120.copy_(z_next + 0.35 * macro_vec + feigen_120 * 0.8)
        self.z_past_120.copy_(z_past + 0.35 * macro_vec - feigen_120 * 0.5)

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
        self.int_tau_ms.copy_(35.0 + 55.0 * build_arc + 25.0 * phi_c)

        curl_wave_105 = (
            torch.sin(self.curl_k_105 * 3.0 - tw_phase) * 0.55
            + torch.cos(self.curl_k_105 * 7.0 + tw_phase * 0.5) * 0.45
        )
        spiral_120 = torch.mv(self.U_curl_105x120.T, curl_wave_105)
        spiral_120 = spiral_120 * torch.rsqrt((spiral_120 * spiral_120).sum() + 1e-8)

        sens_e = self.sens_step_16.index_select(0, step_16.view(1)).squeeze(0) * (0.55 + 0.45 * build_arc)
        self.sens_novelty_120.copy_(sens_e * (0.65 * self.U_120x120[112] + 0.75 * spiral_120) + 0.65 * feigen_120)

        rip_trig = torch.exp(-0.5 * ((bar8_pos - 31.70) / 0.18) ** 2) + 0.35 * phi_c * torch.relu(torch.sin(tw_phase * 2.0))
        self.burst_z_120.copy_(rip_trig.clamp(0.0, 1.0) * (1.2 + 0.6 * (spiral_120 + feigen_120).abs()))

        self.C_6x120[0].copy_(word_cur)
        self.C_6x120[1].copy_(self.z_now_120)
        self.C_6x120[2].copy_(-0.70 * word_cur + 0.35 * self.z_past_120)
        self.C_6x120[3].copy_(self.z_next_120 + 0.25 * spiral_120)
        self.C_6x120[4].copy_(self.z_now_120 + 0.45 * spiral_120 + 0.25 * self.sens_novelty_120)
        self.C_6x120[5].copy_(self.burst_z_120 * 0.5 + 0.30 * spiral_120)
        self.beta_dir_2[0].copy_(torch.cos(phi_macro))
        self.beta_dir_2[1].copy_(torch.sin(phi_macro))

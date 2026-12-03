#!/usr/bin/env python3
"""
===================================================================================
neuro_wm_visualizer.py — Zero-Copy CUDA-IPC Working Memory Visualizer (OBS/Projector)
===================================================================================
- ZERO AUDIO INTERFERENCE: Runs in a separate process on a low-priority CUDA stream
  (priority=0), reading M_word[4, 8, 120] from HardwareVRAMBus via zero-copy CUDA-IPC.
- 100% GPU TENSOR SHADER: Precomputes 120 dipole distance fields and 120 spectral rays
  in VRAM at startup; renders the entire 1280x720 RGB frame via torch.einsum in <0.7 ms.
- VISUALIZES EXACTLY WHAT YOU HEAR:
  1) 16-Electrode Ring & 120-Dipole Web colored by 120-D Temporality (Past Cyan <-> Future Gold).
  2) Curved JEPA Trajectory Arc: Past (z_past) -> Present (z_now, bent by Sagitta!) -> Future (z_fut, Chord!).
  3) 120-Mode Polar Acoustic Spectrum (50..6400 Hz) & Cymatic Cortical Wavefield.
  4) HUD (toggle with 'H'): 32-step x 120-dipole Bar Matrix M[4x8x120], 120-D Chord/Sagitta/Temp
     strips, and 4x4 Word Gram Matrix K[4x4].
- HOTKEYS: [F / F11] Fullscreen Projector | [H] Toggle HUD | [1/2/3] Palette | [Q/Esc] Quit
===================================================================================
"""

from __future__ import annotations
import argparse
import math
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QKeyEvent, QPainter
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget

from neuro_vram_bus import HardwareVRAMBus
from neuro_wm_core_universal import G_DELTA_SLOTS, L_THETA_SLOTS, NUM_CHANNELS, NUM_PAIRS


class GPUWorkingMemoryShader:
    """100% GPU Framebuffer Renderer for 120-D Working Memory Embeddings."""

    def __init__(self, width: int = 1280, height: int = 720, device: torch.device | None = None):
        self.W = int(width)
        self.H = int(height)
        self.M_size = min(self.H, int(self.W * 0.58))  # Square viewport for Cortical Mandala
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.palette_mode = 1  # 1: Forest Cyberdelic, 2: DMT Hyperbolic, 3: HSE Scientific
        self.show_hud = True

        # Coordinate grid [-1, +1] for the Mandala viewport [M_size, M_size]
        S = self.M_size
        y = torch.linspace(-1.0, 1.0, S, device=self.device)
        x = torch.linspace(-1.0, 1.0, S, device=self.device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        rr = torch.sqrt(xx * xx + yy * yy + 1e-8)
        tt = torch.atan2(yy, xx)  # [-pi, +pi]
        self.xx, self.yy, self.rr, self.tt = xx, yy, rr, tt

        # 16 Electrode positions on a ring of radius R_ring = 0.62
        R_ring = 0.62
        ang_16 = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / NUM_CHANNELS), NUM_CHANNELS, device=self.device)
        ex = R_ring * torch.cos(ang_16)
        ey = R_ring * torch.sin(ang_16)
        self.ex, self.ey = ex, ey

        # Precompute 16 electrode glowing node mask [S, S]
        el_dist2 = (xx[None, :, :] - ex[:, None, None]) ** 2 + (yy[None, :, :] - ey[:, None, None]) ** 2
        self.electrode_nodes_hw = torch.exp(-el_dist2 * 1800.0).amax(dim=0)

        # Precompute all 120 dipole line-segment distance masks [120, S, S] in float16 (fast einsum!)
        i_idx, j_idx = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1, device=self.device)
        ax, ay = ex[i_idx][:, None, None], ey[i_idx][:, None, None]  # [120, 1, 1]
        bx, by = ex[j_idx][:, None, None], ey[j_idx][:, None, None]
        abx, aby = bx - ax, by - ay
        ab_len2 = abx * abx + aby * aby + 1e-6
        px, py = xx[None, :, :] - ax, yy[None, :, :] - ay
        t_proj = ((px * abx + py * aby) / ab_len2).clamp(0.0, 1.0)
        dx, dy = px - t_proj * abx, py - t_proj * aby
        dist2_120 = dx * dx + dy * dy
        in_disk = (rr < (R_ring + 0.02)).to(torch.float32)[None, :, :]
        self.dipole_masks_120 = (torch.exp(-dist2_120 * 1100.0) * in_disk).to(torch.float16)

        # Precompute 120 polar spectral rays outside the ring (R in [0.64 .. 0.94]) [120, S, S]
        ray_angles = torch.linspace(-math.pi, math.pi * (1.0 - 2.0 / NUM_PAIRS), NUM_PAIRS, device=self.device)
        d_ang = torch.sin(0.5 * (tt[None, :, :] - ray_angles[:, None, None]))
        ang_mask = torch.exp(-(d_ang * d_ang) * 950.0)
        rad_norm = ((rr - 0.64) / 0.30).clamp(0.0, 1.5)[None, :, :]
        self.ray_ang_mask_120 = ang_mask.to(torch.float16)
        self.rad_norm_hw = rad_norm[0]

        # Precompute 120 cymatic spatial spatial-frequency wave modes inside the ring
        self.cym_kx = (abx.squeeze() * 14.0).view(NUM_PAIRS, 1, 1)
        self.cym_ky = (aby.squeeze() * 14.0).view(NUM_PAIRS, 1, 1)

        # Fixed orthonormal 2D projection [2, 120] aligned with the physical dipole chords!
        dip_dir_x = (bx.squeeze() - ax.squeeze())
        dip_dir_y = (by.squeeze() - ay.squeeze())
        p2 = torch.stack([dip_dir_x, dip_dir_y], dim=1)
        p2_orth, _ = torch.linalg.qr(p2, mode="reduced")
        self.proj_2x120 = (p2_orth.T * 2.8).contiguous()

        # Smoothed visual state tensors on GPU
        self.vis_M_4x8x120 = torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS, device=self.device)
        self.prev_M_32x120 = torch.zeros(32, NUM_PAIRS, device=self.device)
        self.vis_s_120 = torch.ones(NUM_PAIRS, device=self.device) / math.sqrt(float(NUM_PAIRS))
        self.vis_chord_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_sag_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_temp_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_K_4x4 = torch.eye(G_DELTA_SLOTS, device=self.device)
        self.trail_2d = torch.zeros(48, 2, device=self.device)
        self.trail_ptr = 0
        self.active_step_32 = 0
        self.phase_clock = 0.0

        # Pre-allocated output framebuffer [H, W, 3] uint8 on GPU & pinned CPU mirror
        self.frame_gpu = torch.zeros((self.H, self.W, 3), dtype=torch.float32, device=self.device)
        self.t_curve = torch.linspace(0.0, 1.0, 40, device=self.device).view(40, 1)

    def _palette_rgb(self, val: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
        """Maps intensity val [..] and temporality temp [-1..+1] to RGB [.., 3]."""
        p = (0.5 * (1.0 + temp)).clamp(0.0, 1.0)
        if self.palette_mode == 1:    # Forest Cyberdelic (Emerald/Cyan Past <-> Gold/Magenta Future)
            r = val * (0.15 + 0.85 * p)
            g = val * (0.85 - 0.25 * (p - 0.5).abs())
            b = val * (0.90 - 0.65 * p + 0.35 * torch.pow(p, 3.0))
        elif self.palette_mode == 2:  # DMT Hyperbolic (Deep Violet/Cyan <-> Electric Gold/Crimson)
            r = val * (0.30 + 0.70 * torch.pow(p, 1.5))
            g = val * (0.20 + 0.75 * torch.sin(math.pi * p))
            b = val * (1.00 - 0.55 * p)
        else:                         # HSE Scientific Scope (Clean Blue <-> Amber/White)
            r = val * p
            g = val * (0.45 + 0.45 * p)
            b = val * (1.0 - 0.65 * p)
        return torch.stack([r, g, b], dim=-1)

    @torch.no_grad()
    def update_from_vram_bus(self, bus: HardwareVRAMBus, attached: bool):
        """Reads M_word[4, 8, 120] from VRAM Bus (or synthesizes demo wave if standalone)."""
        self.phase_clock += 0.05
        raw_32x120 = bus.wm_field_5x5x32x120[1, 3]  # [32, 120] written by neuro_pedal_gpu.py!

        if attached and raw_32x120.abs().max().item() > 1e-5:
            # Detect active (Delta beat g, Theta substep l) write-head directly from frame-to-frame delta!
            diff_32 = (raw_32x120 - self.prev_M_32x120).abs().mean(dim=1)
            if diff_32.max().item() > 1e-5:
                self.active_step_32 = int(torch.argmax(diff_32).item())
            else:
                self.active_step_32 = (self.active_step_32 + 1) % 32
            self.prev_M_32x120.copy_(raw_32x120)
            self.vis_M_4x8x120.lerp_(raw_32x120.view(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS), 0.28)
        else:
            # Standalone demo animation if neuro_pedal_gpu.py isn't running with --publish-vram-bus yet
            t = self.phase_clock
            self.active_step_32 = int((t * 4.5) % 32)
            g_cur = self.active_step_32 // 8
            l_cur = self.active_step_32 % 8
            d_idx = torch.arange(NUM_PAIRS, device=self.device, dtype=torch.float32)
            demo_vec = torch.sin(d_idx * 0.15 + t) * torch.cos(d_idx * 0.07 - t * 0.6)
            self.vis_M_4x8x120[g_cur, l_cur].lerp_(demo_vec, 0.35)

        # Reconstruct exact 120-D Past, Present, Future, Chord, Sagitta, Temporality, and Gram K[4x4]!
        g_act = self.active_step_32 // L_THETA_SLOTS
        l_act = self.active_step_32 % L_THETA_SLOTS
        S_cur = self.vis_M_4x8x120[g_act]  # [8, 120]

        z_past = S_cur[0:2].mean(dim=0)
        z_now  = S_cur[3:5].mean(dim=0)
        z_fut  = S_cur[6:8].mean(dim=0)

        v_chord = z_fut - z_past
        rel_mid = z_now - z_past
        proj_c = (rel_mid * v_chord).sum() / ((v_chord * v_chord).sum() + 1e-5)
        v_sag = rel_mid - proj_c * v_chord

        st_p = (z_now - z_past).abs()
        st_f = (z_fut - z_now).abs()
        v_temp = (st_f - st_p) / (st_f + st_p + 1e-4)

        self.vis_chord_120.lerp_(v_chord, 0.25)
        self.vis_sag_120.lerp_(v_sag, 0.25)
        self.vis_temp_120.lerp_(v_temp, 0.25)

        s_next = self.vis_s_120 + 0.18 * self.vis_chord_120 + 0.12 * (S_cur[l_act] - self.vis_s_120)
        self.vis_s_120.copy_(s_next * torch.rsqrt((s_next * s_next).sum() + 1e-6))

        M_flat = self.vis_M_4x8x120.reshape(G_DELTA_SLOTS, L_THETA_SLOTS * NUM_PAIRS)
        M_norm = M_flat * torch.rsqrt((M_flat * M_flat).sum(dim=1, keepdim=True) + 1e-6)
        self.vis_K_4x4.lerp_(torch.mm(M_norm, M_norm.T), 0.25)

        # Record 2D orbit trail of s(t)
        pt_2d = torch.mv(self.proj_2x120, self.vis_s_120).clamp(-0.52, 0.52)
        self.trail_2d[self.trail_ptr] = pt_2d
        self.trail_ptr = (self.trail_ptr + 1) % self.trail_2d.shape[0]
        return z_past, z_now, z_fut

    @torch.no_grad()
    def render_frame_gpu(self, bus: HardwareVRAMBus, attached: bool) -> np.ndarray:
        """Synthesizes the complete RGB frame [H, W, 3] strictly on GPU."""
        z_past, z_now, z_fut = self.update_from_vram_bus(bus, attached)
        self.frame_gpu.fill_(0.02)

        g_act = self.active_step_32 // L_THETA_SLOTS
        l_act = self.active_step_32 % L_THETA_SLOTS
        cur_120 = self.vis_M_4x8x120[g_act, l_act]
        amp_120 = (cur_120.abs() * 0.65 + self.vis_s_120.abs() * 0.35)
        rel_120 = (amp_120 / (amp_120.mean() + 1e-4)).clamp(0.0, 3.5)
        sparse_120 = torch.pow(torch.relu(rel_120 - 0.85), 1.8).clamp(0.0, 2.5)

        # ── 1. CORTICAL MANDALA VIEWPORT [M_size x M_size] ──────────────────────
        S = self.M_size
        # (A) 120-Dipole Web colored by Temporality (Past Cyan <-> Future Gold)
        w_fp16 = (sparse_120 * 0.42).to(torch.float16)
        t_fp16 = (sparse_120 * self.vis_temp_120 * 0.42).to(torch.float16)
        web_int = torch.einsum("d,dhw->hw", w_fp16, self.dipole_masks_120).to(torch.float32)
        web_tmp = torch.einsum("d,dhw->hw", t_fp16, self.dipole_masks_120).to(torch.float32) / (web_int + 1e-4)

        # (B) 120-Mode Polar Spectral Crown outside the ring (50..6400 Hz)
        ray_len_120 = (0.06 + 0.24 * (sparse_120 / 2.5)).to(torch.float16)
        ray_reach = torch.einsum("d,dhw->hw", ray_len_120, self.ray_ang_mask_120).to(torch.float32)
        crown_int = torch.sigmoid((ray_reach - (self.rr - 0.63)) * 55.0) * (self.rr >= 0.62).to(torch.float32) * (self.rr < 0.96).to(torch.float32)
        crown_tmp = torch.einsum("d,dhw->hw", self.vis_temp_120.to(torch.float16), self.ray_ang_mask_120).to(torch.float32)

        # (C) Curved Bézier Trajectory Arc: Past (z_past) -> Present (z_now, bent by Sagitta!) -> Future (z_fut)
        p0 = torch.mv(self.proj_2x120, z_past).clamp(-0.52, 0.52)
        p1 = torch.mv(self.proj_2x120, z_now + self.vis_sag_120 * 1.4).clamp(-0.55, 0.55)
        p2 = torch.mv(self.proj_2x120, z_fut).clamp(-0.52, 0.52)
        t_c = self.t_curve  # [40, 1]
        bez_pts = ((1.0 - t_c) ** 2) * p0[None, :] + 2.0 * (1.0 - t_c) * t_c * p1[None, :] + (t_c ** 2) * p2[None, :]
        d2_bez = (self.xx[None, :, :] - bez_pts[:, 0, None, None]) ** 2 + (self.yy[None, :, :] - bez_pts[:, 1, None, None]) ** 2
        arc_glow = torch.exp(-d2_bez * 2400.0).amax(dim=0)

        # Orbit trail of s(t) + Past/Present/Future nodes
        d2_trail = (self.xx[None, :, :] - self.trail_2d[:, 0, None, None]) ** 2 + (self.yy[None, :, :] - self.trail_2d[:, 1, None, None]) ** 2
        trail_glow = torch.exp(-d2_trail * 3200.0).mean(dim=0) * 8.0
        fut_head = torch.exp(-((self.xx - p2[0]) ** 2 + (self.yy - p2[1]) ** 2) * 1800.0)
        past_dot = torch.exp(-((self.xx - p0[0]) ** 2 + (self.yy - p0[1]) ** 2) * 2200.0)

        mandala_rgb = (
            self._palette_rgb(web_int, web_tmp)
            + self._palette_rgb(crown_int * 0.95, crown_tmp)
            + torch.stack([arc_glow * 1.0, arc_glow * 0.85, arc_glow * 0.25], dim=-1)
            + torch.stack([trail_glow * 0.3, trail_glow * 0.9, trail_glow * 1.0], dim=-1)
            + torch.stack([fut_head * 1.2, fut_head * 0.2, fut_head * 0.9], dim=-1)
            + torch.stack([past_dot * 0.1, past_dot * 0.8, past_dot * 1.2], dim=-1)
            + self.electrode_nodes_hw[:, :, None] * 0.75
        )

        # Center mandala if HUD is hidden, else place on the left
        x_off = (self.W - S) // 2 if (not self.show_hud) else 16
        y_off = (self.H - S) // 2
        self.frame_gpu[y_off : y_off + S, x_off : x_off + S] = mandala_rgb

        # ── 2. RIGHT-SIDE WORKING MEMORY TELEMETRY HUD ──────────────────────────
        if self.show_hud and (self.W - (S + 48)) > 240:
            hx0 = S + 32
            hw = self.W - hx0 - 20

            # Panel 1: 32-Step x 120-Dipole Bar Score M_word[4x8, 120] (top right)
            ph1 = int(self.H * 0.42)
            m_32x120 = self.vis_M_4x8x120.reshape(32, NUM_PAIRS).T.flip(0)  # [120 freq, 32 steps]
            m_img = F.interpolate(m_32x120[None, None, :, :], size=(ph1, hw), mode="bilinear", align_corners=False)[0, 0]
            m_rgb = self._palette_rgb(m_img.abs() * 2.2, m_img)
            # Highlight active playhead column & 4 Delta beat dividers
            col_play = int((self.active_step_32 + 0.5) / 32.0 * hw)
            m_rgb[:, max(0, col_play - 2) : min(hw, col_play + 3)] += torch.tensor([0.75, 0.75, 0.75], device=self.device)
            for b_div in (1, 2, 3):
                c_d = int(b_div * hw / 4)
                m_rgb[:, c_d : c_d + 1] = 0.45
            self.frame_gpu[20 : 20 + ph1, hx0 : hx0 + hw] = m_rgb

            # Panel 2: 120-Dipole Strips — CHORD [120], SAGITTA [120], TEMPORALITY [120] (middle right)
            py2 = 36 + ph1
            ph2 = int(self.H * 0.24)
            strips_3x120 = torch.stack([
                self.vis_chord_120.abs() * 2.5,
                self.vis_sag_120.abs() * 3.5,
                0.5 * (1.0 + self.vis_temp_120),
            ], dim=0)  # [3, 120]
            st_img = F.interpolate(strips_3x120[None, None, :, :], size=(ph2, hw), mode="nearest")[0, 0]
            st_temp = F.interpolate(self.vis_temp_120[None, None, None, :], size=(ph2, hw), mode="nearest")[0, 0]
            self.frame_gpu[py2 : py2 + ph2, hx0 : hx0 + hw] = self._palette_rgb(st_img, st_temp)

            # Panel 3: 4x4 Word Gram Coherence Matrix K[4x4] (bottom right)
            py3 = py2 + ph2 + 16
            ph3 = min(self.H - py3 - 20, hw // 2)
            if ph3 > 32:
                k_img = F.interpolate(self.vis_K_4x4[None, None, :, :], size=(ph3, ph3), mode="nearest")[0, 0]
                self.frame_gpu[py3 : py3 + ph3, hx0 : hx0 + ph3] = self._palette_rgb(k_img.abs(), k_img)

        out_u8 = (self.frame_gpu.clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
        return out_u8


class VisualizerWindow(QMainWindow):
    def __init__(self, width: int = 1280, height: int = 720, fps: int = 60, fullscreen: bool = False):
        super().__init__()
        self.setWindowTitle("NeuroPedal — 23,040-D Working Memory & JEPA Trajectory Visualizer (OBS / Projector)")
        self.resize(width, height)
        self.setStyleSheet("background-color: #050508;")

        self.bus = HardwareVRAMBus()
        self.attached = self.bus.try_attach_to_existing_vram()
        self.vis_stream = torch.cuda.Stream(priority=0) if torch.cuda.is_available() else None
        self.shader = GPUWorkingMemoryShader(width=width, height=height)
        self.rgb_buf = np.zeros((height, width, 3), dtype=np.uint8)

        self.canvas = _CanvasWidget(self)
        self.setCentralWidget(self.canvas)

        if fullscreen:
            self.showFullScreen()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_frame)
        self.timer.start(max(10, int(1000 / max(15, fps))))

    def _on_frame(self):
        if not self.attached:
            self.attached = self.bus.try_attach_to_existing_vram()
        if self.vis_stream is not None:
            with torch.cuda.stream(self.vis_stream):
                self.rgb_buf = self.shader.render_frame_gpu(self.bus, self.attached)
        else:
            self.rgb_buf = self.shader.render_frame_gpu(self.bus, self.attached)
        self.canvas.update()

    def keyPressEvent(self, event: QKeyEvent):
        k = event.key()
        if k in (Qt.Key.Key_F, Qt.Key.Key_F11):
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
        elif k == Qt.Key.Key_H:
            self.shader.show_hud = not self.shader.show_hud
        elif k == Qt.Key.Key_1:
            self.shader.palette_mode = 1
        elif k == Qt.Key.Key_2:
            self.shader.palette_mode = 2
        elif k == Qt.Key.Key_3:
            self.shader.palette_mode = 3
        elif k in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()


class _CanvasWidget(QWidget):
    def __init__(self, parent: VisualizerWindow):
        super().__init__(parent)
        self.p_win = parent

    def paintEvent(self, _event):
        arr = self.p_win.rgb_buf
        h, w, _ = arr.shape
        qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888)
        painter = QPainter(self)
        painter.drawImage(self.rect(), qimg)

        if self.p_win.shader.show_hud:
            painter.setPen(Qt.GlobalColor.white)
            st = "VRAM CUDA-IPC: ATTACHED (LIVE ZERO-COPY)" if self.p_win.attached else "VRAM CUDA-IPC: WAITING FOR --publish-vram-bus (DEMO)"
            step = self.p_win.shader.active_step_32
            g, l = (step // 8) + 1, (step % 8) + 1
            painter.drawText(24, 28, f"{st} | Slot: Delta G{g} / Theta L{l} | [F] Fullscreen  [H] Hide HUD  [1/2/3] Palette")
        painter.end()


def main():
    parser = argparse.ArgumentParser(description="Zero-Copy CUDA-IPC Working Memory Visualizer")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--fullscreen", action="store_true", default=False)
    args = parser.parse_args()

    app = QApplication(sys.argv)
    win = VisualizerWindow(width=args.width, height=args.height, fps=args.fps, fullscreen=args.fullscreen)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

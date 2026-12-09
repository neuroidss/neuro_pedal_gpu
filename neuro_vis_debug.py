#!/usr/bin/env python3
"""[D] Unclipped 16-CH EEG Oscilloscope + 1-180 Hz Log-PSD + 6 Pure-Phase Waves + 8 Intrinsic Manifold Axes."""

from __future__ import annotations
import numpy as np
import torch
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget

from neuro_vram_bus import HardwareVRAMBus

# Monotonic 48 bins: Bands 0..4 (1.1..94 Hz) + Band 6 (108..180 Hz @ 500 SPS)
FREQS_MONO_48 = np.concatenate([
    np.linspace(1.1, 3.4, 8),
    np.linspace(3.8, 8.4, 8),
    np.array([9.2, 10.6, 12.2, 14.5, 17.5, 21.0, 24.8, 28.8]),
    np.array([31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 53.0, 55.0]),
    np.linspace(58.0, 94.0, 8),
    np.linspace(108.0, 180.0, 8),
]).astype(np.float32)
MONO_IDX_48 = np.concatenate([np.arange(0, 40), np.arange(48, 56)])


class EEGDebugBenchWidget(QWidget):
    """Unclipped Raw 16-ch EEG + 1..180 Hz Log-PSD + 6 Pure-Phase Band Waves + 8 Intrinsic Manifold Axes."""

    def __init__(self, bus: HardwareVRAMBus, parent=None):
        super().__init__(parent)
        self.bus = bus
        self.attached = False
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.eeg_256x16 = np.zeros((256, 16), dtype=np.float32)
        self.bands_256x6 = np.zeros((256, 6), dtype=np.float32)
        self.psd_56 = np.full(56, 1e-4, dtype=np.float32)
        self.ch_rms_16 = np.zeros(16, dtype=np.float32)
        self.ch_sat_16 = np.zeros(16, dtype=np.float32)
        self.stats_64 = np.zeros(64, dtype=np.float32)

    def pull_from_vram(self):
        if not self.attached:
            return
        with torch.no_grad():
            self.eeg_256x16 = self.bus.monty_l23_5x4096[0].reshape(256, 16).cpu().numpy()
            self.bands_256x6 = self.bus.monty_l23_5x4096[1, 0:1536].reshape(256, 6).cpu().numpy()
            meta = self.bus.monty_l23_5x4096[2, 0:152].cpu().numpy()
            self.psd_56 = meta[0:56]
            self.ch_rms_16 = meta[56:72]
            self.ch_sat_16 = meta[72:88]
            self.stats_64 = meta[88:152]

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(8, 10, 16))
        p.setFont(QFont("Monospace", 9))

        s = self.stats_64
        r_wm, comp_c, eps, cka = float(s[6]), float(s[7]), float(s[8]), float(s[11])
        phase_q, hg_on, sign_on = float(s[12]), (s[18] > 0.5), (s[19] > 0.5)
        f1_hz, f2_hz, note_hz, sat_cnt = float(s[20]), float(s[21]), float(s[22]), int(s[23])
        rms_cln, slope, hum50, eeg_fs = float(s[5]), float(s[10]), float(s[47]), max(250.0, float(s[49]))
        z_now_8 = s[38:46]

        top_y = 30
        usable_h = max(120, h - top_y - 8)
        left_w = int(w * 0.52)
        rx = left_w + 14
        rw = max(160, w - rx - 12)

        # 1. LEFT: 16-Channel RAW Unclipped Oscilloscope
        row_h = usable_h / 16.0
        centered = self.eeg_256x16 - np.mean(self.eeg_256x16, axis=0, keepdims=True)
        ac_rms = np.sqrt(np.mean(centered ** 2, axis=0))
        scale_uv = max(10.0, float(np.max(np.abs(centered)))) * 1.25

        p.fillRect(0, 0, w, 25, QColor(14, 18, 28))
        hdr_col = QColor("#2ee6a6") if eps < 0.35 else (QColor("#f5b041") if eps < 0.65 else QColor("#f87171"))
        p.setPen(hdr_col)
        p.drawText(
            10, 17,
            f"R_WM={r_wm:.2f} | C={comp_c:.2f} | ε={eps:.2f} | CKA={cka:.2f} | PhaseQ={int(phase_q*100)}% | "
            f"{'1-BIT Sign-ciPLV' if sign_on else 'F32 ciPLV'} | Fs={eeg_fs:.0f}Hz ({'108-180Hz ON' if hg_on else '250SPS'}) | "
            f"RMS={rms_cln:.1f}uV 50Hz={int(hum50*100)}% Sat={sat_cnt}/16",
        )

        x0 = 82
        xs = np.linspace(x0, max(x0 + 40, left_w), 256)
        for c in range(16):
            yc = top_y + (c + 0.5) * row_h
            p.setPen(QColor(255, 255, 255, 16))
            p.drawLine(x0, int(yc), left_w, int(yc))
            rmsc = float(ac_rms[c])
            is_sat = self.ch_sat_16[c] > 0.5
            is_flat = rmsc < 0.25
            col = QColor("#f87171") if is_sat else (QColor("#fbbf24") if is_flat else QColor("#2ee6a6"))
            p.setPen(col)
            p.drawText(6, int(yc + 4), f"C{c+1:02d} {rmsc:4.1f}uV")

            path = QPainterPath()
            ys = yc - (centered[:, c] / scale_uv) * (row_h * 0.48)
            path.moveTo(float(xs[0]), float(ys[0]))
            for i in range(1, 256):
                path.lineTo(float(xs[i]), float(ys[i]))
            p.setPen(QPen(QColor("#f87171") if is_sat else (QColor("#fbbf24") if is_flat else QColor("#38bdf8")), 1.1))
            p.drawPath(path)

        # 2. TOP-RIGHT: Live Log-PSD Spectrum (1..100 Hz @ 250 SPS or 1..180 Hz @ 500 SPS)
        sh1 = int(usable_h * 0.33)
        p.fillRect(rx, top_y, rw, sh1, QColor(12, 15, 24))
        max_f = 185.0 if hg_on else 100.0
        n_bins = 48 if hg_on else 40
        p.setPen(QColor("#e6edf3"))
        p.drawText(rx + 6, top_y + 14, f"LOG-PSD SPECTRUM (1..{int(max_f)} Hz) | Scale:±{scale_uv:.0f}uV | 1/f={slope:.2f}")

        sx0, sy0, sw, sh = rx + 8, top_y + 20, rw - 16, sh1 - 34
        psd_m = self.psd_56[MONO_IDX_48[:n_bins]]
        log_p = np.log10(np.maximum(psd_m, 1e-7))
        p_min, p_max = float(np.min(log_p)) - 0.3, float(np.max(log_p)) + 0.3
        p_span = max(1.0, p_max - p_min)

        x50 = sx0 + int((50.0 / max_f) * sw)
        p.setPen(QPen(QColor("#f87171"), 1, Qt.PenStyle.DashLine))
        p.drawLine(x50, sy0, x50, sy0 + sh)
        if hg_on:
            x105 = sx0 + int((105.0 / max_f) * sw)
            p.fillRect(x105, sy0, max(1, sx0 + sw - x105), sh, QColor(46, 230, 166, 26))

        spec_path = QPainterPath()
        for k in range(n_bins):
            px_k = sx0 + (float(FREQS_MONO_48[k]) / max_f) * sw
            py_k = sy0 + sh * (1.0 - (float(log_p[k]) - p_min) / p_span)
            if k == 0: spec_path.moveTo(px_k, py_k)
            else: spec_path.lineTo(px_k, py_k)
        p.setPen(QPen(QColor("#2ee6a6"), 1.6))
        p.drawPath(spec_path)

        p.setPen(QColor("#9ca3af"))
        ticks = (1, 20, 50, 80, 105, 140, 180) if hg_on else (1, 10, 20, 30, 50, 70, 95)
        for hz in ticks:
            p.drawText(sx0 + int((hz / max_f) * sw) - 8, sy0 + sh + 12, f"{hz}")

        # 3. MID-RIGHT: 6 Pure-Phase Unit-Circle Waves
        by0 = top_y + sh1 + 8
        sh2 = int(usable_h * 0.35)
        p.fillRect(rx, by0, rw, sh2, QColor(12, 15, 24))
        p.setPen(QColor("#e6edf3"))
        p.drawText(rx + 6, by0 + 13, "6 PURE-PHASE UNIT-CIRCLE WAVES (P = Z / |Z|, ZERO AMPLITUDE)")
        b_names = ("Δ 1-3", "θ 4-8", "α 9-13", "β 14-29", "sγ 31-55", "fγ 58-94")
        b_cols = ("#60a5fa", "#2ee6a6", "#a78bfa", "#f5b041", "#f472b6", "#fb7185")
        b_row_h = (sh2 - 20) / 6.0
        bx_s = np.linspace(rx + 64, rx + rw - 8, 256)
        for b in range(6):
            yc = by0 + 18 + (b + 0.5) * b_row_h
            p.setPen(QColor(b_cols[b]))
            p.drawText(rx + 6, int(yc + 4), b_names[b])
            tr = self.bands_256x6[:, b]
            path = QPainterPath()
            ys = yc - tr * (b_row_h * 0.44)
            path.moveTo(float(bx_s[0]), float(ys[0]))
            for i in range(1, 256, 2):
                path.lineTo(float(bx_s[i]), float(ys[i]))
            p.setPen(QPen(QColor(b_cols[b]), 1.2))
            p.drawPath(path)

        # 4. BOT-RIGHT: 8 Live Intrinsic Manifold Axes (Auditory Glyph Coordinates!)
        cy0 = by0 + sh2 + 8
        sh3 = max(60, top_y + usable_h - cy0)
        p.fillRect(rx, cy0, rw, sh3, QColor(12, 15, 24))
        p.setPen(QColor("#2ee6a6"))
        p.drawText(rx + 6, cy0 + 14, f"INTRINSIC MANIFOLD (8 ORTHOGONAL AXES) | Vowels F1/F2={f1_hz:.0f}/{f2_hz:.0f}Hz Note={note_hz:.0f}Hz")

        ax_lbl = ("F1 Vow", "F2 Vow", "ChrmX", "ChrmY", "Oct", "FM", "Pan", "Mod")
        bar_y0, bar_h, bar_w = cy0 + 22, max(24, sh3 - 38), (rw - 16) / 8.0
        for k in range(8):
            bx = rx + 8 + int(k * bar_w)
            norm = max(0.05, min(1.0, 0.5 + float(z_now_8[k]) * 0.9))
            bh = int(bar_h * norm)
            bc = QColor("#f5b041") if k < 2 else (QColor("#2ee6a6") if k < 5 else QColor("#38bdf8"))
            p.fillRect(bx + 2, bar_y0 + (bar_h - bh), int(bar_w - 6), bh, bc)
            p.setPen(QColor("#e6edf3"))
            p.drawText(bx + 4, bar_y0 + bar_h + 12, ax_lbl[k])
        p.end()

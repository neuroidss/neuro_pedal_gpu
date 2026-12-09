#!/usr/bin/env python3
"""NeuroPedal 64-Slot Pure-Phase Visualizer Window, Live Control Dock & Hardware UDP Bridge."""

from __future__ import annotations
import argparse
import json
import os
import socket
import sys
import torch
from PyQt6.QtCore import QCoreApplication, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QSurfaceFormat
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from neuro_vram_bus import HardwareVRAMBus
from neuro_vis_gl import ZeroCopyGLWidget
from neuro_vis_debug import EEGDebugBenchWidget

HW_UDP_PORT = 19816
HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"


class VisualizerWindow(QMainWindow):
    def __init__(self, width: int = 1360, height: int = 820, fps: int = 60, fullscreen: bool = False):
        super().__init__()
        self.setWindowTitle("NeuroPedal — Pure-Phase Heterarchical WM Visualizer & Hardware Bench")
        self.resize(width, height)
        self.bus = HardwareVRAMBus()
        self.attached = self.bus.try_attach_to_existing_vram()
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._syncing_sliders = False
        self._last_hw_mtime = 0.0

        root = QWidget(self)
        root.setStyleSheet(
            "QWidget { background:#0b0e16; color:#e6edf3; font-family:monospace; font-size:11px; }"
            "QPushButton { background:#131b2c; border:1px solid #2a5f53; border-radius:6px; padding:5px 9px; font-weight:bold; }"
            "QPushButton:hover { background:#1c2b44; }"
            "QPushButton:checked { background:#2ee6a6; color:#05080f; }"
            "QComboBox { background:#111827; border:1px solid #2a5f53; border-radius:5px; padding:3px 6px; }"
            "QSlider::groove:horizontal { height:6px; background:#1c2538; border-radius:3px; }"
            "QSlider::handle:horizontal { width:14px; margin:-4px 0; background:#2ee6a6; border-radius:7px; }"
        )
        vbox = QVBoxLayout(root)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)

        self.stack = QStackedWidget(root)
        self.gl_widget = ZeroCopyGLWidget(self.bus, parent=self.stack)
        self.gl_widget.attached = self.attached
        self.debug_widget = EEGDebugBenchWidget(self.bus, parent=self.stack)
        self.debug_widget.attached = self.attached
        self.stack.addWidget(self.gl_widget)
        self.stack.addWidget(self.debug_widget)
        vbox.addWidget(self.stack, stretch=1)

        self.ctrl_dock = QWidget(root)
        self.ctrl_dock.setStyleSheet("background:#0e1320; border-top:1px solid #234942;")
        dock_v = QVBoxLayout(self.ctrl_dock)
        dock_v.setContentsMargins(10, 7, 10, 7)
        dock_v.setSpacing(6)

        # Row 1: Mode toggles, Presets & Verified Hardware SPI Controls
        r1 = QHBoxLayout()
        self.btn_debug = QPushButton("DEBUG [D]")
        self.btn_debug.setCheckable(True)
        self.btn_debug.clicked.connect(self.toggle_debug)
        r1.addWidget(self.btn_debug)

        self.btn_auto_c = QPushButton("🌀 Auto-C: ON")
        self.btn_auto_c.setCheckable(True); self.btn_auto_c.setChecked(True)
        self.btn_auto_c.clicked.connect(self._on_toggle_modes)
        r1.addWidget(self.btn_auto_c)

        self.btn_sign_m = QPushButton("⚡ Sign-ciPLV: OFF")
        self.btn_sign_m.setCheckable(True)
        self.btn_sign_m.clicked.connect(self._on_toggle_modes)
        r1.addWidget(self.btn_sign_m)

        btn_p0 = QPushButton("🤖 Blind Sim")
        btn_p5 = QPushButton("⚡ 50% Co-Pilot")
        btn_p9 = QPushButton("🧠 100% Brain")
        btn_p0.clicked.connect(lambda: self.apply_mix(0.0, 0.25))
        btn_p5.clicked.connect(lambda: self.apply_mix(0.50, 0.15))
        btn_p9.clicked.connect(lambda: self.apply_mix(1.0, 0.0))
        r1.addWidget(btn_p0); r1.addWidget(btn_p5); r1.addWidget(btn_p9)

        r1.addSpacing(8)
        r1.addWidget(QLabel("CHIP HW:"))
        self.cmb_pga = QComboBox()
        for g in (1, 2, 4, 8, 16, 32, 64, 128):
            self.cmb_pga.addItem(f"PGA {g}x", g)
        r1.addWidget(self.cmb_pga)

        self.cmb_sps = QComboBox()
        self.cmb_sps.addItem("250 SPS", 250); self.cmb_sps.addItem("500 SPS (180Hz)", 500)
        r1.addWidget(self.cmb_sps)

        self.cmb_mux = QComboBox()
        self.cmb_mux.addItem("MUX:Norm", 0); self.cmb_mux.addItem("MUX:Noise", 1); self.cmb_mux.addItem("MUX:DC", 2)
        r1.addWidget(self.cmb_mux)

        self.cmb_dc = QComboBox()
        self.cmb_dc.addItem("DCBlk:On", 15); self.cmb_dc.addItem("DCBlk:Off", 0)
        r1.addWidget(self.cmb_dc)

        self.btn_hw_apply = QPushButton("APPLY SPI")
        self.btn_hw_apply.setStyleSheet("background:#0d9488; color:#fff; border-color:#38bdf8;")
        self.btn_hw_apply.clicked.connect(self.send_hw_udp)
        r1.addWidget(self.btn_hw_apply)
        dock_v.addLayout(r1)

        # Row 2: Live GPU Sliders (including fixed sld_wet!)
        r2 = QHBoxLayout()
        self.lbl_simcap = QLabel("🧬 SimCap: 65%")
        self.lbl_simcap.setStyleSheet("color:#2ee6a6; font-weight:bold;")
        self.sld_simcap = QSlider(Qt.Orientation.Horizontal); self.sld_simcap.setRange(5, 100); self.sld_simcap.setValue(65)
        self.sld_simcap.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_simcap); r2.addWidget(self.sld_simcap, 2)

        self.lbl_cfloor = QLabel("🌀 C-Floor: 1.5")
        self.lbl_cfloor.setStyleSheet("color:#f5b041; font-weight:bold;")
        self.sld_cfloor = QSlider(Qt.Orientation.Horizontal); self.sld_cfloor.setRange(4, 120); self.sld_cfloor.setValue(15)
        self.sld_cfloor.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_cfloor); r2.addWidget(self.sld_cfloor, 1)

        self.lbl_mix = QLabel("Sim↔Brain: 0%")
        self.sld_mix = QSlider(Qt.Orientation.Horizontal); self.sld_mix.setRange(0, 100); self.sld_mix.setValue(0)
        self.sld_mix.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_mix); r2.addWidget(self.sld_mix, 1)

        self.lbl_stoch = QLabel("Stoch: 0.25")
        self.sld_stoch = QSlider(Qt.Orientation.Horizontal); self.sld_stoch.setRange(0, 100); self.sld_stoch.setValue(25)
        self.sld_stoch.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_stoch); r2.addWidget(self.sld_stoch, 1)

        self.lbl_wet = QLabel("Wet: 0.80")
        self.sld_wet = QSlider(Qt.Orientation.Horizontal); self.sld_wet.setRange(0, 100); self.sld_wet.setValue(80)
        self.sld_wet.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_wet); r2.addWidget(self.sld_wet, 1)
        dock_v.addLayout(r2)

        vbox.addWidget(self.ctrl_dock)
        self.setCentralWidget(root)

        self._poll_verified_hw_state()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick_frame)
        self.timer.start(max(14, int(1000 / max(15, fps))))
        if fullscreen:
            self.showFullScreen()

    def _poll_verified_hw_state(self):
        if not os.path.exists(HW_STATE_FILE):
            return
        try:
            mt = os.path.getmtime(HW_STATE_FILE)
            if mt != self._last_hw_mtime:
                self._last_hw_mtime = mt
                with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                    d = json.load(f)
                g, sps, mux, dc = int(d.get("gain", 32)), int(d.get("sps", 250)), int(d.get("mux", 0)), int(d.get("dc", 0))
                verified = bool(d.get("verified", True))
                for cmb, val in ((self.cmb_pga, g), (self.cmb_sps, sps), (self.cmb_mux, mux), (self.cmb_dc, 15 if dc > 0 else 0)):
                    idx = cmb.findData(val)
                    if idx >= 0: cmb.setCurrentIndex(idx)
                self.btn_hw_apply.setText(f"{'OK' if verified else 'FAIL'} {g}x@{sps}")
        except Exception:
            pass

    def _push_sliders_to_vram(self):
        if not self.attached:
            return
        with torch.no_grad():
            self.bus.meta_64[54].fill_(1.0 if self.btn_auto_c.isChecked() else 0.0)
            self.bus.meta_64[55].fill_(1.0 if self.btn_sign_m.isChecked() else 0.0)
            self.bus.meta_64[58].fill_(self.sld_mix.value() / 100.0)
            self.bus.meta_64[59].fill_(self.sld_stoch.value() / 100.0)
            self.bus.meta_64[60].fill_(self.sld_wet.value() / 100.0)
            self.bus.meta_64[61].fill_(self.sld_simcap.value() / 100.0)
            self.bus.meta_64[63].fill_(self.sld_cfloor.value() / 10.0)
            self.bus.meta_64[57].fill_(1.0)

    def _on_toggle_modes(self):
        self.btn_auto_c.setText(f"🌀 Auto-C: {'ON' if self.btn_auto_c.isChecked() else 'LOCK'}")
        self.btn_sign_m.setText(f"⚡ Sign-ciPLV: {'1-BIT' if self.btn_sign_m.isChecked() else 'OFF'}")
        self._push_sliders_to_vram()

    def apply_mix(self, mix: float, stoch: float):
        self._syncing_sliders = True
        self.sld_mix.setValue(int(round(mix * 100)))
        self.sld_stoch.setValue(int(round(stoch * 100)))
        self.lbl_mix.setText(f"Sim↔Brain: {self.sld_mix.value()}%")
        self.lbl_stoch.setText(f"Stoch: {self.sld_stoch.value()/100.0:.2f}")
        self._syncing_sliders = False
        self._push_sliders_to_vram()

    def _on_slider_changed(self, _val: int):
        if self._syncing_sliders:
            return
        self.lbl_simcap.setText(f"🧬 SimCap: {self.sld_simcap.value()}%")
        self.lbl_cfloor.setText(f"🌀 C-Floor: {self.sld_cfloor.value()/10.0:.1f}")
        self.lbl_mix.setText(f"Sim↔Brain: {self.sld_mix.value()}%")
        self.lbl_stoch.setText(f"Stoch: {self.sld_stoch.value()/100.0:.2f}")
        self.lbl_wet.setText(f"Wet: {self.sld_wet.value()/100.0:.2f}")
        self._push_sliders_to_vram()

    def send_hw_udp(self):
        cmd = {
            "gain": int(self.cmb_pga.currentData()),
            "sps": int(self.cmb_sps.currentData()),
            "mux": int(self.cmb_mux.currentData()),
            "dc": int(self.cmb_dc.currentData()),
        }
        try:
            self.btn_hw_apply.setText("VERIFYING...")
            self.udp_sock.sendto(json.dumps(cmd).encode("utf-8"), ("127.0.0.1", HW_UDP_PORT))
        except Exception as e:
            self.btn_hw_apply.setText(f"ERR: {e}")

    def toggle_debug(self):
        is_dbg = (self.stack.currentIndex() == 0)
        self.stack.setCurrentIndex(1 if is_dbg else 0)
        self.btn_debug.setChecked(is_dbg)

    def _tick_frame(self):
        self._poll_verified_hw_state()
        if not self.attached:
            self.attached = self.bus.try_attach_to_existing_vram()
            self.gl_widget.attached = self.attached
            self.debug_widget.attached = self.attached
        if self.stack.currentIndex() == 0:
            self.gl_widget.update()
        else:
            self.debug_widget.pull_from_vram()
            self.debug_widget.update()

    def keyPressEvent(self, event: QKeyEvent):
        k = event.key()
        if k in (Qt.Key.Key_F, Qt.Key.Key_F11):
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif k == Qt.Key.Key_D:
            self.toggle_debug()
        elif k == Qt.Key.Key_C:
            self.ctrl_dock.setVisible(not self.ctrl_dock.isVisible())
        elif k == Qt.Key.Key_H:
            self.gl_widget.show_hud = not self.gl_widget.show_hud
        elif k == Qt.Key.Key_1:
            self.gl_widget.palette_mode = 1
        elif k == Qt.Key.Key_2:
            self.gl_widget.palette_mode = 2
        elif k == Qt.Key.Key_3:
            self.gl_widget.palette_mode = 3
        elif k in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()

    def closeEvent(self, event):
        if self.attached:
            self.bus.meta_64[62].zero_()
        self.gl_widget.release_gl()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="100% GPU GLSL + Live Control + 16-ch EEG/WM Bench")
    parser.add_argument("--width", type=int, default=1360)
    parser.add_argument("--height", type=int, default=820)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--fullscreen", action="store_true", default=False)
    args = parser.parse_args()

    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    win = VisualizerWindow(width=args.width, height=args.height, fps=args.fps, fullscreen=args.fullscreen)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

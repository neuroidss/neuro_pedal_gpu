#!/usr/bin/env python3
"""
===================================================================================
neuro_wm_visualizer.py — 100% GPU GLSL Zero-Copy Visualizer + Unclipped EEG/WM Bench
===================================================================================
- Top View (Default): 100% GPU GLSL 330 Core Zero-Copy CUDA->OpenGL Mandala & HUD.
- Press [D] (or click DEBUG): Live Unclipped Raw 16-ch EEG + 1..100 Hz Log-PSD +
  6 Filtered Band Waves + WM Signal Quality Score (ZERO signal clipping/zeroing!).
- Bottom Control Dock (Toggle [C]):
  * Sliders synced directly via HardwareVRAMBus.meta_64[57..61].
  * Hardware PGA/SPS/MUX/DC controls read ACTUAL chip state from /dev/shm/freeeeg_hw_state.json
    and send live SPI commands via UDP (127.0.0.1:19816) to direct_ble_to_lsl.py.
===================================================================================
"""

from __future__ import annotations
import argparse
import ctypes
import json
import math
import os
import socket
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PyQt6.QtCore import QCoreApplication, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QKeyEvent, QPainter, QPainterPath, QPen, QSurfaceFormat, QVector2D
from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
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
from neuro_wm_core_universal import (
    FREEEEG16_COORDS_X,
    FREEEEG16_COORDS_Y,
    G_DELTA_SLOTS,
    L_THETA_SLOTS,
    NUM_CHANNELS,
    NUM_PAIRS,
)

GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_RED = 0x1903
GL_R32F = 0x822E
GL_FLOAT = 0x1406
GL_NEAREST = 0x2600
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_CLAMP_TO_EDGE = 0x812F
GL_PIXEL_UNPACK_BUFFER = 0x88EC
GL_STREAM_DRAW = 0x88E0
GL_TRIANGLE_STRIP = 0x0005
GL_COLOR_BUFFER_BIT = 0x00004000
CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD = 2

DATA_W = NUM_PAIRS
DATA_H = 42
HW_UDP_PORT = 19816
HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"

FREQS_48_NP = np.concatenate([
    np.linspace(1.1, 3.4, 8),
    np.linspace(3.8, 8.4, 8),
    np.array([9.2, 10.6, 12.2, 14.5, 17.5, 21.0, 24.8, 28.8]),
    np.array([31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 53.0, 55.0]),
    np.linspace(58.0, 94.0, 8),
    np.array([80.0, 83.0, 86.0, 88.5, 90.5, 93.0, 96.0, 99.0]),
]).astype(np.float32)


class _TinyCudaGLBridge:
    def __init__(self, ctx):
        self.nbytes = DATA_W * DATA_H * 4
        self.libgl = ctypes.CDLL("libGL.so.1")
        self.glGenBuffers = self._gl(ctx, "glGenBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindBuffer = self._gl(ctx, "glBindBuffer", [ctypes.c_uint, ctypes.c_uint])
        self.glBufferData = self._gl(ctx, "glBufferData", [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint])
        self.glDeleteBuffers = self._gl(ctx, "glDeleteBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glGenTextures = self._gl(ctx, "glGenTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindTexture = self._gl(ctx, "glBindTexture", [ctypes.c_uint, ctypes.c_uint])
        self.glTexImage2D = self._gl(ctx, "glTexImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexSubImage2D = self._gl(ctx, "glTexSubImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexParameteri = self._gl(ctx, "glTexParameteri", [ctypes.c_uint, ctypes.c_uint, ctypes.c_int])
        self.glDeleteTextures = self._gl(ctx, "glDeleteTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glActiveTexture = self._gl(ctx, "glActiveTexture", [ctypes.c_uint])
        self.glGenVertexArrays = self._gl(ctx, "glGenVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindVertexArray = self._gl(ctx, "glBindVertexArray", [ctypes.c_uint])
        self.glDeleteVertexArrays = self._gl(ctx, "glDeleteVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glViewport = self._gl(ctx, "glViewport", [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])
        self.glClearColor = self._gl(ctx, "glClearColor", [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float])
        self.glClear = self._gl(ctx, "glClear", [ctypes.c_uint])
        self.glDrawArrays = self._gl(ctx, "glDrawArrays", [ctypes.c_uint, ctypes.c_int, ctypes.c_int])

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.cuGraphicsGLRegisterBuffer = self.libcuda.cuGraphicsGLRegisterBuffer
        self.cuGraphicsGLRegisterBuffer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_uint]
        self.cuGraphicsGLRegisterBuffer.restype = ctypes.c_int
        self.cuGraphicsMapResources = self.libcuda.cuGraphicsMapResources
        self.cuGraphicsMapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsMapResources.restype = ctypes.c_int
        self.cuGraphicsResourceGetMappedPointer = self.libcuda.cuGraphicsResourceGetMappedPointer_v2
        self.cuGraphicsResourceGetMappedPointer.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p]
        self.cuGraphicsResourceGetMappedPointer.restype = ctypes.c_int
        self.cuMemcpyDtoDAsync = self.libcuda.cuMemcpyDtoDAsync_v2
        self.cuMemcpyDtoDAsync.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self.cuMemcpyDtoDAsync.restype = ctypes.c_int
        self.cuGraphicsUnmapResources = self.libcuda.cuGraphicsUnmapResources
        self.cuGraphicsUnmapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsUnmapResources.restype = ctypes.c_int
        self.cuGraphicsUnregisterResource = self.libcuda.cuGraphicsUnregisterResource
        self.cuGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
        self.cuGraphicsUnregisterResource.restype = ctypes.c_int

        vao = ctypes.c_uint(0)
        self.glGenVertexArrays(1, ctypes.byref(vao))
        self.vao_id = vao.value

        pbo = ctypes.c_uint(0)
        self.glGenBuffers(1, ctypes.byref(pbo))
        self.pbo_id = pbo.value
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glBufferData(GL_PIXEL_UNPACK_BUFFER, self.nbytes, None, GL_STREAM_DRAW)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

        self.cuda_res = ctypes.c_void_p(0)
        err = self.cuGraphicsGLRegisterBuffer(ctypes.byref(self.cuda_res), self.pbo_id, CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD)
        if err != 0:
            raise RuntimeError(f"cuGraphicsGLRegisterBuffer failed with CUDA error {err}")

        tex = ctypes.c_uint(0)
        self.glGenTextures(1, ctypes.byref(tex))
        self.tex_id = tex.value
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        self.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, DATA_W, DATA_H, 0, GL_RED, GL_FLOAT, None)
        self.glBindTexture(GL_TEXTURE_2D, 0)

        self._dev_ptr = ctypes.c_uint64(0)
        self._mapped_sz = ctypes.c_size_t(0)

    def _gl(self, ctx, name: str, argtypes, restype=None):
        addr = ctx.getProcAddress(name.encode("ascii"))
        fn_addr = int(addr) if addr is not None else 0
        if fn_addr != 0:
            return ctypes.CFUNCTYPE(restype, *argtypes)(fn_addr)
        fn = getattr(self.libgl, name)
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def upload_data_vram_to_texture(self, data_42x120_gpu: torch.Tensor, cuda_stream: torch.cuda.Stream):
        s_handle = ctypes.c_void_p(cuda_stream.cuda_stream)
        self.cuGraphicsMapResources(1, ctypes.byref(self.cuda_res), s_handle)
        self.cuGraphicsResourceGetMappedPointer(ctypes.byref(self._dev_ptr), ctypes.byref(self._mapped_sz), self.cuda_res)
        self.cuMemcpyDtoDAsync(self._dev_ptr, ctypes.c_uint64(data_42x120_gpu.data_ptr()), self.nbytes, s_handle)
        self.cuGraphicsUnmapResources(1, ctypes.byref(self.cuda_res), s_handle)

        self.glActiveTexture(GL_TEXTURE0)
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, DATA_W, DATA_H, GL_RED, GL_FLOAT, ctypes.c_void_p(0))
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

    def release(self):
        if self.cuda_res.value:
            self.cuGraphicsUnregisterResource(self.cuda_res); self.cuda_res = ctypes.c_void_p(0)
        if self.pbo_id:
            p = ctypes.c_uint(self.pbo_id); self.glDeleteBuffers(1, ctypes.byref(p)); self.pbo_id = 0
        if self.tex_id:
            t = ctypes.c_uint(self.tex_id); self.glDeleteTextures(1, ctypes.byref(t)); self.tex_id = 0
        if self.vao_id:
            v = ctypes.c_uint(self.vao_id); self.glDeleteVertexArrays(1, ctypes.byref(v)); self.vao_id = 0


class TinyVRAMStatePacker:
    def __init__(self, device: torch.device | None = None):
        if not torch.cuda.is_available():
            raise RuntimeError("Strict GPU-only policy: CUDA GPU is required.")
        self.device = device or torch.device("cuda:0")
        scale_mm = 0.62 / 10.6
        ex = torch.tensor(FREEEEG16_COORDS_X, device=self.device, dtype=torch.float32) * scale_mm
        ey = torch.tensor(FREEEEG16_COORDS_Y, device=self.device, dtype=torch.float32) * scale_mm
        i_idx, j_idx = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1, device=self.device)
        p2 = torch.stack([ex[j_idx] - ex[i_idx], ey[j_idx] - ey[i_idx]], dim=1)
        p2_orth, _ = torch.linalg.qr(p2, mode="reduced")
        self.proj_2x120 = (p2_orth.T * 2.8).contiguous()

        self.vis_M_4x8x120 = torch.zeros(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS, device=self.device)
        self.prev_M_32x120 = torch.zeros(32, NUM_PAIRS, device=self.device)
        self.vis_s_120 = torch.ones(NUM_PAIRS, device=self.device) / math.sqrt(float(NUM_PAIRS))
        self.vis_chord_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_sag_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_temp_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_K_4x4 = torch.eye(G_DELTA_SLOTS, device=self.device)
        self.vis_rdm_16x16 = torch.zeros(16, 16, device=self.device)
        self.vis_meta_64 = torch.zeros(64, device=self.device)
        self.vis_wave_beta = torch.zeros(2, device=self.device)
        self.vis_wave_fastg = torch.zeros(2, device=self.device)
        self.trail_32x2 = torch.zeros(32, 2, device=self.device)
        self.active_step_gpu = torch.zeros((), dtype=torch.long, device=self.device)
        self.phase_clock_gpu = torch.zeros((), dtype=torch.float32, device=self.device)
        self.d_idx_120 = torch.arange(NUM_PAIRS, device=self.device, dtype=torch.float32)
        self.vis_fast_e = torch.tensor(0.1, device=self.device)
        self.vis_slow_e = torch.tensor(0.1, device=self.device)
        self.pack_42x120 = torch.zeros((DATA_H, DATA_W), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def step_and_pack_vram(self, bus: HardwareVRAMBus, attached: bool) -> torch.Tensor:
        self.phase_clock_gpu.add_(0.05)
        raw_32x120 = bus.wm_field_5x5x32x120[1, 3]
        has_live = (raw_32x120.abs().amax() > 1e-5) if attached else torch.tensor(False, device=self.device)

        diff_32 = (raw_32x120 - self.prev_M_32x120).abs().mean(dim=1)
        has_diff = diff_32.amax() > 1e-5
        live_step = torch.where(has_diff, torch.argmax(diff_32), (self.active_step_gpu + 1) % 32)
        demo_step = ((self.phase_clock_gpu * 4.5).to(torch.long)) % 32
        self.active_step_gpu.copy_(torch.where(has_live, live_step, demo_step))
        self.prev_M_32x120.copy_(raw_32x120)

        t = self.phase_clock_gpu
        demo_vec = torch.sin(self.d_idx_120 * 0.15 + t) * torch.cos(self.d_idx_120 * 0.07 - t * 0.6)
        step_onehot = F.one_hot(demo_step, num_classes=32).to(torch.float32).view(G_DELTA_SLOTS, L_THETA_SLOTS, 1)
        demo_M = self.vis_M_4x8x120 + step_onehot * 0.35 * (demo_vec.view(1, 1, NUM_PAIRS) - self.vis_M_4x8x120)
        live_M = self.vis_M_4x8x120 + 0.28 * (raw_32x120.view(G_DELTA_SLOTS, L_THETA_SLOTS, NUM_PAIRS) - self.vis_M_4x8x120)
        self.vis_M_4x8x120.copy_(torch.where(has_live, live_M, demo_M))

        self.vis_meta_64.lerp_(torch.where(has_live, bus.meta_64, self.vis_meta_64 * 0.98), 0.25)
        demo_wb = torch.stack([torch.cos(t * 0.7), torch.sin(t * 0.7)]) * 0.15
        demo_wg = torch.stack([-torch.cos(t * 0.7 + 0.3), -torch.sin(t * 0.7 + 0.3)]) * 0.15
        self.vis_wave_beta.lerp_(torch.where(has_live, bus.meta_64[42:44], demo_wb), 0.20)
        self.vis_wave_fastg.lerp_(torch.where(has_live, bus.meta_64[46:48], demo_wg), 0.20)
        self.vis_rdm_16x16.lerp_(torch.where(has_live, bus.ripple_dag_5x16x16[1], self.vis_rdm_16x16 * 0.98), 0.25)

        g_act_1d = (self.active_step_gpu // L_THETA_SLOTS).view(1)
        l_act_1d = (self.active_step_gpu % L_THETA_SLOTS).view(1)
        S_cur = self.vis_M_4x8x120.index_select(0, g_act_1d).squeeze(0)

        z_past, z_now, z_fut = S_cur[0:2].mean(dim=0), S_cur[3:5].mean(dim=0), S_cur[6:8].mean(dim=0)
        v_chord = z_fut - z_past
        rel_mid = z_now - z_past
        proj_c = (rel_mid * v_chord).sum() / ((v_chord * v_chord).sum() + 1e-5)
        v_sag = rel_mid - proj_c * v_chord
        st_p, st_f = (z_now - z_past).abs(), (z_fut - z_now).abs()
        v_temp = (st_f - st_p) / (st_f + st_p + 1e-4)

        self.vis_chord_120.lerp_(v_chord, 0.25)
        self.vis_sag_120.lerp_(v_sag, 0.25)
        self.vis_temp_120.lerp_(v_temp, 0.25)

        cur_120 = S_cur.index_select(0, l_act_1d).squeeze(0)
        s_next = self.vis_s_120 + 0.18 * self.vis_chord_120 + 0.12 * (cur_120 - self.vis_s_120)
        self.vis_s_120.copy_(s_next * torch.rsqrt((s_next * s_next).sum() + 1e-6))

        M_flat = self.vis_M_4x8x120.reshape(G_DELTA_SLOTS, L_THETA_SLOTS * NUM_PAIRS)
        M_norm = M_flat * torch.rsqrt((M_flat * M_flat).sum(dim=1, keepdim=True) + 1e-6)
        self.vis_K_4x4.lerp_(torch.mm(M_norm, M_norm.T), 0.25)

        p0 = torch.mv(self.proj_2x120, z_past).clamp(-0.52, 0.52)
        p1 = torch.mv(self.proj_2x120, z_now + self.vis_sag_120 * 1.4).clamp(-0.55, 0.55)
        p2 = torch.mv(self.proj_2x120, z_fut).clamp(-0.52, 0.52)
        pt_s = torch.mv(self.proj_2x120, self.vis_s_120).clamp(-0.52, 0.52)

        self.trail_32x2.copy_(torch.roll(self.trail_32x2, shifts=-1, dims=0))
        self.trail_32x2[-1].copy_(pt_s)

        amp_120 = cur_120.abs() * 0.65 + self.vis_s_120.abs() * 0.35
        rel_120 = (amp_120 / (amp_120.mean() + 1e-4)).clamp(0.0, 3.5)
        sparse_120 = torch.pow(torch.relu(rel_120 - 0.85), 1.8).clamp(0.0, 2.5)

        vis_e_now = sparse_120.mean() + 0.5 * torch.sqrt((p1 * p1).sum() + (p2 * p2).sum() + 1e-8)
        self.vis_fast_e.lerp_(vis_e_now, 0.45)
        self.vis_slow_e.lerp_(vis_e_now, 0.04)
        if attached:
            bus.meta_64[62].copy_((self.vis_fast_e - self.vis_slow_e) / (self.vis_slow_e + 1e-3))

        P = self.pack_42x120
        P[0:32].copy_(self.vis_M_4x8x120.reshape(32, NUM_PAIRS))
        P[32].copy_(sparse_120); P[33].copy_(self.vis_temp_120)
        P[34].copy_(self.vis_chord_120); P[35].copy_(self.vis_sag_120); P[36].copy_(self.vis_s_120)
        P[37, 0:64].copy_(self.vis_meta_64)
        P[38, 0:16].copy_(self.vis_K_4x4.reshape(16))
        P[38, 16:18].copy_(p0); P[38, 18:20].copy_(p1); P[38, 20:22].copy_(p2)
        P[38, 22].copy_(self.active_step_gpu.to(torch.float32))
        P[38, 23:25].copy_(self.vis_wave_beta); P[38, 25:27].copy_(self.vis_wave_fastg)
        P[38, 27].copy_(self.vis_rdm_16x16.amax() + 1e-4)
        P[38, 28:92].copy_(self.trail_32x2.reshape(64))
        rdm_flat = self.vis_rdm_16x16.reshape(256)
        P[39, 0:120].copy_(rdm_flat[0:120]); P[40, 0:120].copy_(rdm_flat[120:240]); P[41, 0:16].copy_(rdm_flat[240:256])
        return P


_VS_SRC = """
#version 330 core
void main() {
    vec2 pos[4] = vec2[4](vec2(-1.0,-1.0), vec2(1.0,-1.0), vec2(-1.0,1.0), vec2(1.0,1.0));
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
"""

_FS_SRC = """
#version 330 core
uniform sampler2D uData;
uniform vec2 uRes;
uniform int uPalette;
uniform int uShowHud;
out vec4 fragColor;

const vec2 ELEC[16] = vec2[16](
    vec2( 0.5931, -0.1591), vec2( 0.4346, -0.4346), vec2( 0.1608, -0.2790), vec2( 0.1591, -0.5937),
    vec2(-0.1591, -0.5931), vec2(-0.1608, -0.2790), vec2(-0.4340, -0.4340), vec2(-0.5931, -0.1597),
    vec2(-0.5931,  0.1591), vec2(-0.4346,  0.4346), vec2(-0.1608,  0.2784), vec2(-0.1591,  0.5931),
    vec2( 0.1591,  0.5937), vec2( 0.1608,  0.2790), vec2( 0.4340,  0.4340), vec2( 0.5931,  0.1585)
);
const vec2 REF_PIN = vec2( 0.3217, 0.0);
const vec2 GND_PIN = vec2(-0.3211, 0.0);

float fetch(int r, int c) { return texelFetch(uData, ivec2(c, r), 0).r; }
float fetchRdm(int idx) { int r = 39 + (idx / 120); return fetch(r, idx - (idx / 120) * 120); }

vec3 paletteRGB(float val, float temp) {
    float p = clamp(0.5 * (1.0 + temp), 0.0, 1.0);
    if (uPalette == 1) return vec3(val * (0.15 + 0.85 * p), val * (0.85 - 0.25 * abs(p - 0.5)), val * (0.90 - 0.65 * p + 0.35 * p * p * p));
    if (uPalette == 2) return vec3(val * (0.30 + 0.70 * pow(p, 1.5)), val * (0.20 + 0.75 * sin(3.14159265 * p)), val * (1.00 - 0.55 * p));
    return vec3(val * p, val * (0.45 + 0.45 * p), val * (1.0 - 0.65 * p));
}
float segDist2(vec2 p, vec2 a, vec2 b) { vec2 ab = b - a; float t = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-6), 0.0, 1.0); vec2 d = (p - a) - t * ab; return dot(d, d); }
float arrowGlow(vec2 uv, vec2 v) { float vn = sqrt(dot(v, v) + 1e-8); vec2 vend = (v / vn) * (0.32 * tanh(vn * 8.0) + 0.08); return max(exp(-segDist2(uv, vec2(0.0), vend) * 2600.0) * 0.85, exp(-dot(uv - vend, uv - vend) * 1600.0) * 1.25); }

vec3 wmBarColor(int idx) {
    if (idx == 0) return vec3(0.20, 0.90, 0.70); if (idx == 1) return vec3(0.20, 0.75, 1.00);
    if (idx == 2) return vec3(0.85, 0.65, 1.00); if (idx == 3) return vec3(0.25, 1.00, 0.45);
    if (idx == 4) return vec3(1.00, 0.35, 0.30); if (idx == 5) return vec3(1.00, 0.80, 0.20);
    if (idx == 6) return vec3(0.30, 0.95, 1.00); if (idx == 7) return vec3(1.00, 0.55, 0.85);
    if (idx == 8) return vec3(0.45, 0.85, 1.00); return vec3(1.00, 0.90, 0.35);
}
float wmBarVal(int idx) {
    if (idx == 0) return clamp(fetch(37, 0), 0.0, 1.0); if (idx == 1) return clamp(fetch(37, 1), 0.0, 1.0);
    if (idx == 2) return clamp(fetch(37, 10) / 2.5, 0.0, 1.0); if (idx == 3) return clamp(fetch(37, 11), 0.0, 1.0);
    if (idx == 4) return clamp(fetch(37, 12), 0.0, 1.0); if (idx == 5) return clamp(0.5 * (1.0 + fetch(37, 13)), 0.0, 1.0);
    if (idx == 6) return clamp(fetch(37, 16), 0.0, 1.0); if (idx == 7) return clamp(0.5 * (1.0 + fetch(37, 17) * 2.0), 0.0, 1.0);
    if (idx == 8) return clamp(fetch(37, 18), 0.0, 1.0); return clamp(fetch(37, 19) * 3.0, 0.0, 1.0);
}
vec3 senseBarColor(int idx) {
    if (idx == 0) return vec3(1.00, 0.82, 0.20); if (idx == 1) return vec3(0.18, 0.95, 1.00);
    if (idx == 2) return vec3(0.25, 0.55, 1.00); if (idx == 3) return vec3(0.20, 0.85, 0.85);
    if (idx == 4) return vec3(0.25, 0.95, 0.45); if (idx == 5) return vec3(0.85, 0.95, 0.25);
    if (idx == 6) return vec3(1.00, 0.55, 0.20); return vec3(1.00, 0.28, 0.55);
}
float senseBarVal(int idx) {
    if (idx == 0) return clamp(fetch(37, 27), 0.0, 1.0);
    if (idx == 1) return clamp(fetch(37, 30), 0.0, 1.0);
    return clamp(fetch(37, 32 + (idx - 2)), 0.0, 1.0);
}

void main() {
    vec2 px = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);
    float S = min(uRes.y, uRes.x * 0.56);
    float xOff = (uShowHud == 0) ? 0.5 * (uRes.x - S) : 14.0;
    float yOff = 0.5 * (uRes.y - S);
    vec3 col = vec3(0.018, 0.020, 0.030);

    if (px.x >= xOff && px.x < xOff + S && px.y >= yOff && px.y < yOff + S) {
        vec2 uv = ((px - vec2(xOff, yOff)) / (0.5 * S)) - 1.0;
        float r = length(uv), theta = atan(uv.y, uv.x);
        float webInt = 0.0, webTmp = 0.0;
        if (r < 0.65) {
            int idx = 0;
            for (int i = 0; i < 16; i++) for (int j = i + 1; j < 16; j++) {
                float w = fetch(32, idx);
                if (w > 0.015) { float m = exp(-segDist2(uv, ELEC[i], ELEC[j]) * 1150.0) * w * 0.42; webInt += m; webTmp += m * fetch(33, idx); }
                idx++;
            }
            webTmp /= (webInt + 1e-4);
        }
        float crownInt = 0.0, crownTmp = 0.0;
        if (r >= 0.61 && r < 0.96) {
            for (int d = 0; d < 120; d++) {
                float da = sin(0.5 * (theta - (-3.14159265 + (6.2831853 * float(d)) / 120.0)));
                float rayLen = 0.06 + 0.24 * clamp(fetch(32, d) / 2.5, 0.0, 1.0);
                float c = exp(-(da * da) * 950.0) / (1.0 + exp(-((rayLen - (r - 0.63)) * 55.0)));
                crownInt += c; crownTmp += c * fetch(33, d);
            }
            crownTmp /= (crownInt + 1e-4);
        }
        float elGlow = 0.0;
        for (int i = 0; i < 16; i++) { vec2 de = uv - ELEC[i]; elGlow = max(elGlow, exp(-dot(de, de) * 1900.0)); }
        float refGlow = exp(-dot(uv - REF_PIN, uv - REF_PIN) * 1400.0);
        float gndGlow = exp(-dot(uv - GND_PIN, uv - GND_PIN) * 1400.0);
        float pcbRing = exp(-((r - 0.635) * (r - 0.635)) * 5500.0) * 0.25;

        vec2 p0 = vec2(fetch(38, 16), fetch(38, 17)), p1 = vec2(fetch(38, 18), fetch(38, 19)), p2 = vec2(fetch(38, 20), fetch(38, 21));
        float arcGlow = 0.0, trailGlow = 0.0;
        if (r < 0.65) {
            for (int k = 0; k < 28; k++) { float t = float(k) / 27.0, omt = 1.0 - t; vec2 db = uv - (omt * omt * p0 + 2.0 * omt * t * p1 + t * t * p2); arcGlow = max(arcGlow, exp(-dot(db, db) * 2400.0)); }
            for (int k = 0; k < 32; k++) { vec2 dt = uv - vec2(fetch(38, 28 + k * 2), fetch(38, 29 + k * 2)); trailGlow += exp(-dot(dt, dt) * 3000.0); }
            trailGlow *= 0.25;
        }
        float wbGlow = (r < 0.55) ? arrowGlow(uv, vec2(fetch(38, 23), fetch(38, 24))) : 0.0;
        float wgGlow = (r < 0.55) ? arrowGlow(uv, vec2(fetch(38, 25), fetch(38, 26))) : 0.0;
        col += paletteRGB(webInt, webTmp) + paletteRGB(crownInt * 0.90, crownTmp)
             + vec3(1.0, 0.85, 0.25) * arcGlow + vec3(0.25, 0.85, 1.0) * trailGlow
             + vec3(1.2, 0.22, 0.88) * exp(-dot(uv - p2, uv - p2) * 1800.0)
             + vec3(0.12, 0.82, 1.2) * exp(-dot(uv - p0, uv - p0) * 2200.0)
             + vec3(1.0, 0.22, 0.35) * wbGlow + vec3(0.15, 0.95, 0.85) * wgGlow
             + vec3(1.0, 0.25, 0.12) * refGlow + vec3(0.15, 1.0, 0.45) * gndGlow
             + vec3(0.78) * elGlow + vec3(0.55) * pcbRing;
    }

    float hx0 = S + 28.0, hw = uRes.x - hx0 - 18.0;
    if (uShowHud == 1 && hw > 160.0 && px.x >= hx0 && px.x < hx0 + hw) {
        float lx = (px.x - hx0) / hw;
        float ph1 = uRes.y * 0.33, py2 = 28.0 + ph1, ph2 = uRes.y * 0.14;
        float py3 = py2 + ph2 + 12.0, ph3 = uRes.y * 0.24, py4 = py3 + ph3 + 12.0, ph4 = max(40.0, uRes.y - py4 - 16.0);
        if (px.y >= 16.0 && px.y < 16.0 + ph1) {
            float ly = (px.y - 16.0) / ph1;
            float mv = fetch(clamp(int(lx * 32.0), 0, 31), clamp(int((1.0 - ly) * 120.0), 0, 119));
            col = paletteRGB(abs(mv) * 2.2, mv);
            if (abs(lx * 32.0 - (fetch(38, 22) + 0.5)) < 0.42) col += vec3(0.65);
            if (abs(lx - 0.25) < 0.003 || abs(lx - 0.50) < 0.003 || abs(lx - 0.75) < 0.003) col += vec3(0.30);
        } else if (px.y >= py2 && px.y < py2 + ph2) {
            float ly = (px.y - py2) / ph2; int dip = clamp(int(lx * 120.0), 0, 119); float tmp = fetch(33, dip);
            float val = (ly < 0.333) ? abs(fetch(34, dip)) * 2.5 : (ly < 0.666) ? abs(fetch(35, dip)) * 3.5 : 0.5 * (1.0 + tmp);
            col = paletteRGB(val, tmp);
        } else if (px.y >= py3 && px.y < py3 + ph3) {
            float sq = min(ph3, (hw - 14.0) * 0.5), ry = (px.y - py3) / sq;
            if (ry >= 0.0 && ry < 1.0) {
                if (px.x < hx0 + sq) {
                    int rIdx = clamp(int(ry * 16.0), 0, 15) * 16 + clamp(int(((px.x - hx0) / sq) * 16.0), 0, 15);
                    float rv = clamp(fetchRdm(rIdx) / max(fetch(38, 27), 1e-4), 0.0, 1.0);
                    col = paletteRGB(rv, rv * 2.0 - 1.0);
                } else if (px.x >= hx0 + sq + 14.0 && px.x < hx0 + 2.0 * sq + 14.0) {
                    int kIdx = clamp(int(ry * 4.0), 0, 3) * 4 + clamp(int(((px.x - (hx0 + sq + 14.0)) / sq) * 4.0), 0, 3);
                    float kv = fetch(38, kIdx); col = paletteRGB(abs(kv), kv);
                }
            }
        } else if (px.y >= py4 && px.y < py4 + ph4) {
            float ly = (px.y - py4) / ph4;
            if (lx < 0.50) {
                float sx = lx / 0.50, rowF = ly * 10.0; int rowI = clamp(int(rowF), 0, 9);
                if (fract(rowF) > 0.16 && fract(rowF) < 0.84) { vec3 bc = wmBarColor(rowI); col = (sx <= wmBarVal(rowI)) ? bc * 0.92 : bc * 0.11; }
            } else if (lx >= 0.54) {
                float sx = (lx - 0.54) / 0.46, rowF = ly * 8.0; int rowI = clamp(int(rowF), 0, 7);
                if (fract(rowF) > 0.16 && fract(rowF) < 0.84) { vec3 bc = senseBarColor(rowI); col = (sx <= senseBarVal(rowI)) ? bc * 0.96 : bc * 0.12; }
            }
        }
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


class ZeroCopyGLWidget(QOpenGLWidget):
    def __init__(self, bus: HardwareVRAMBus, parent=None):
        super().__init__(parent)
        self.palette_mode = 1
        self.show_hud = True
        self.bus = bus
        self.attached = False
        self.vis_stream = torch.cuda.Stream(priority=0)
        self.packer = TinyVRAMStatePacker()
        self.bridge: _TinyCudaGLBridge | None = None
        self.gl_prog: QOpenGLShaderProgram | None = None

    def initializeGL(self):
        torch.cuda.init()
        self.bridge = _TinyCudaGLBridge(self.context())
        prog = QOpenGLShaderProgram(self)
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VS_SRC):
            raise RuntimeError(f"VS error: {prog.log()}")
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FS_SRC):
            raise RuntimeError(f"FS error: {prog.log()}")
        if not prog.link():
            raise RuntimeError(f"Link error: {prog.log()}")
        prog.bind()
        prog.setUniformValue("uData", 0)
        prog.release()
        self.gl_prog = prog

    def resizeGL(self, w: int, h: int):
        if self.bridge is not None:
            dpr = self.devicePixelRatioF()
            self.bridge.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def paintGL(self):
        if self.bridge is None or self.gl_prog is None:
            return
        with torch.cuda.stream(self.vis_stream):
            data_42x120 = self.packer.step_and_pack_vram(self.bus, self.attached)

        self.bridge.upload_data_vram_to_texture(data_42x120, self.vis_stream)
        dpr = self.devicePixelRatioF()
        rw = max(1, int(self.width() * dpr))
        rh = max(1, int(self.height() * dpr))
        self.bridge.glViewport(0, 0, rw, rh)
        self.bridge.glClearColor(0.015, 0.015, 0.025, 1.0)
        self.bridge.glClear(GL_COLOR_BUFFER_BIT)

        self.gl_prog.bind()
        self.gl_prog.setUniformValue("uRes", QVector2D(float(rw), float(rh)))
        self.gl_prog.setUniformValue("uPalette", int(self.palette_mode))
        self.gl_prog.setUniformValue("uShowHud", 1 if self.show_hud else 0)
        self.bridge.glBindVertexArray(self.bridge.vao_id)
        self.bridge.glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        self.bridge.glBindVertexArray(0)
        self.gl_prog.release()

    def release_gl(self):
        if self.bridge is not None:
            self.makeCurrent()
            self.bridge.release()
            self.doneCurrent()


class EEGDebugBenchWidget(QWidget):
    """Unclipped Raw 16-ch EEG Oscilloscope + 1-100 Hz Log-PSD Spectrum + 6 Filtered Band Waves + WM Quality."""

    def __init__(self, bus: HardwareVRAMBus, parent=None):
        super().__init__(parent)
        self.bus = bus
        self.attached = False
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.eeg_256x16 = np.zeros((256, 16), dtype=np.float32)
        self.bands_256x6 = np.zeros((256, 6), dtype=np.float32)
        self.psd_48 = np.full(48, 1e-4, dtype=np.float32)
        self.ch_rms_16 = np.zeros(16, dtype=np.float32)
        self.ch_sat_16 = np.zeros(16, dtype=np.float32)
        self.g_now_15 = np.zeros(15, dtype=np.float32)
        self.stats_64 = np.zeros(64, dtype=np.float32)

    def pull_from_vram(self):
        if not self.attached:
            return
        with torch.no_grad():
            self.eeg_256x16 = self.bus.monty_l23_5x4096[0].reshape(256, 16).cpu().numpy()
            self.bands_256x6 = self.bus.monty_l23_5x4096[1, 0:1536].reshape(256, 6).cpu().numpy()
            meta_row = self.bus.monty_l23_5x4096[2, 0:159].cpu().numpy()
            self.psd_48 = meta_row[0:48]
            self.ch_rms_16 = meta_row[48:64]
            self.ch_sat_16 = meta_row[64:80]
            self.g_now_15 = meta_row[80:95]
            self.stats_64 = meta_row[95:159]

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(8, 10, 16))
        p.setFont(QFont("Monospace", 9))

        s = self.stats_64
        rms_raw, rms_cln, hum50 = float(s[43]), float(s[5]), float(s[42])
        sat_cnt, slope = int(s[23]), float(s[10])
        dl_hz, th_hz, r_dl, r_th = float(s[2]), float(s[3]), float(s[0]), float(s[1])
        lga, fit_r, wm_snr, d_eff = float(s[14]), float(s[16]), float(s[56]), float(s[39])
        acid_fc, note_hz, acc = float(s[57]), float(s[59]), float(s[60])

        q_contact = 1.0 if (sat_cnt == 0 and 4.0 <= rms_cln <= 150.0) else (0.3 if sat_cnt <= 2 else 0.0)
        q_hum = max(0.0, min(1.0, 1.0 - max(0.0, hum50 - 0.15) * 1.4))
        q_slope = max(0.0, min(1.0, 1.0 - abs(slope - 1.35) / 1.4))
        q_torus = max(0.0, min(1.0, fit_r / 0.55)) * max(0.3, 1.0 - abs(lga - 90.0) / 90.0)
        q_snr = max(0.0, min(1.0, wm_snr / 8.0)) * max(0.2, min(1.0, d_eff / 6.0))
        wm_qual = int(round(100.0 * (0.25 * q_contact + 0.20 * q_hum + 0.15 * q_slope + 0.20 * q_torus + 0.20 * q_snr)))

        top_y = 32
        usable_h = max(120, h - top_y - 8)
        left_w = int(w * 0.54)
        rx = left_w + 14
        rw = max(160, w - rx - 12)

        # 1. LEFT: 16-Channel RAW Unclipped Oscilloscope (window mean centered, honest global auto-scale!)
        row_h = usable_h / 16.0
        ch_means = np.mean(self.eeg_256x16, axis=0, keepdims=True)
        centered_256x16 = self.eeg_256x16 - ch_means
        ac_rms_16 = np.sqrt(np.mean(centered_256x16 ** 2, axis=0))
        max_amp = max(10.0, float(np.max(np.abs(centered_256x16))))
        scale_uv = max_amp * 1.25

        p.fillRect(0, 0, w, 26, QColor(14, 18, 28))
        q_col = QColor("#2ee6a6") if wm_qual >= 65 else (QColor("#f5b041") if wm_qual >= 40 else QColor("#f87171"))
        p.setPen(q_col)
        p.drawText(
            10, 17,
            f"WM QUALITY: {wm_qual:3d}% | Scale:±{scale_uv:.0f}uV | EEG Δ={dl_hz:.2f}Hz(R={r_dl:.2f}) θ={th_hz:.2f}Hz(R={r_th:.2f}) | "
            f"RMS={rms_raw:.1f}->{rms_cln:.1f}uV 50Hz={hum50*100:.0f}% Sat={sat_cnt}/16 | 1/f={slope:.2f} LGA={lga:.0f}° FitR={fit_r:.2f} WM_SNR={wm_snr:.1f} Deff={d_eff:.1f}",
        )

        x0 = 82
        plot_w = max(40, left_w - x0)
        xs = np.linspace(x0, x0 + plot_w, 256)
        for c in range(16):
            yc = top_y + (c + 0.5) * row_h
            p.setPen(QColor(255, 255, 255, 18))
            p.drawLine(x0, int(yc), left_w, int(yc))
            rmsc = float(ac_rms_16[c])
            is_sat = self.ch_sat_16[c] > 0.5
            is_flat = rmsc < 0.25
            lbl_col = QColor("#f87171") if is_sat else (QColor("#fbbf24") if is_flat else QColor("#2ee6a6"))
            p.setPen(lbl_col)
            p.drawText(6, int(yc + 4), f"C{c+1:02d} {rmsc:4.1f}uV")

            path = QPainterPath()
            ys = yc - (centered_256x16[:, c] / scale_uv) * (row_h * 0.48)
            path.moveTo(float(xs[0]), float(ys[0]))
            for i in range(1, 256):
                path.lineTo(float(xs[i]), float(ys[i]))
            p.setPen(QPen(QColor("#f87171") if is_sat else (QColor("#fbbf24") if is_flat else QColor("#38bdf8")), 1.1))
            p.drawPath(path)

        # 2. TOP-RIGHT: Full 40-Bin 1..100 Hz Log-PSD Spectrum + Live 1/f Curve + 50 Hz Marker
        sh1 = int(usable_h * 0.34)
        p.fillRect(rx, top_y, rw, sh1, QColor(12, 15, 24))
        p.setPen(QColor("#e6edf3"))
        p.drawText(rx + 6, top_y + 14, "LIVE LOG-PSD SPECTRUM (1..100 Hz, 48 Resonators) + 1/f Fit")
        sx0, sy0, sw, sh = rx + 8, top_y + 20, rw - 16, sh1 - 36
        band_zones = [(1, 3.6, "#60a5fa"), (3.8, 8.6, "#2ee6a6"), (8.8, 13.5, "#a78bfa"), (14, 30, "#f5b041"), (30, 56, "#f472b6"), (58, 99, "#fb7185")]
        for f0, f1, hex_c in band_zones:
            c_fill = QColor(hex_c); c_fill.setAlpha(28)
            bx0 = sx0 + int((f0 / 100.0) * sw); bx1 = sx0 + int((f1 / 100.0) * sw)
            p.fillRect(bx0, sy0, max(1, bx1 - bx0), sh, c_fill)

        x50 = sx0 + int(0.50 * sw)
        p.setPen(QPen(QColor("#f87171"), 1, Qt.PenStyle.DashLine))
        p.drawLine(x50, sy0, x50, sy0 + sh)
        p.drawText(x50 + 3, sy0 + 11, "50Hz")

        log_p = np.log10(np.maximum(self.psd_48[:40], 1e-7))
        p_min, p_max = float(np.min(log_p)) - 0.3, float(np.max(log_p)) + 0.3
        p_span = max(1.0, p_max - p_min)
        spec_path = QPainterPath()
        for k in range(40):
            px_k = sx0 + (float(FREQS_48_NP[k]) / 100.0) * sw
            py_k = sy0 + sh * (1.0 - (float(log_p[k]) - p_min) / p_span)
            if k == 0: spec_path.moveTo(px_k, py_k)
            else: spec_path.lineTo(px_k, py_k)
        p.setPen(QPen(QColor("#2ee6a6"), 1.6))
        p.drawPath(spec_path)

        f_ref = np.linspace(1.5, 95.0, 40)
        log_fit = float(np.mean(log_p)) - slope * np.log10(f_ref / 18.0)
        fit_path = QPainterPath()
        for k in range(40):
            px_k = sx0 + (float(f_ref[k]) / 100.0) * sw
            py_k = sy0 + sh * (1.0 - np.clip((float(log_fit[k]) - p_min) / p_span, 0.0, 1.0))
            if k == 0: fit_path.moveTo(px_k, py_k)
            else: fit_path.lineTo(px_k, py_k)
        p.setPen(QPen(QColor("#f5b041"), 1.1, Qt.PenStyle.DashLine))
        p.drawPath(fit_path)

        p.setPen(QColor("#9ca3af"))
        for hz in (1, 10, 20, 30, 40, 60, 80, 100):
            p.drawText(sx0 + int((hz / 100.0) * sw) - 8, sy0 + sh + 12, f"{hz}")

        # 3. MID-RIGHT: 6 Live Scrolling Filtered Brain Waves
        by0 = top_y + sh1 + 8
        sh2 = int(usable_h * 0.36)
        p.fillRect(rx, by0, rw, sh2, QColor(12, 15, 24))
        p.setPen(QColor("#e6edf3"))
        p.drawText(rx + 6, by0 + 13, "6 FILTERED BAND WAVEFORMS (Real-Time Dynamics)")
        b_names = ("Δ 1-3Hz", "θ 4-8Hz", "α 9-13", "β 14-29", "sγ 31-55", "fγ 58-94")
        b_cols = ("#60a5fa", "#2ee6a6", "#a78bfa", "#f5b041", "#f472b6", "#fb7185")
        b_row_h = (sh2 - 20) / 6.0
        bx_s = np.linspace(rx + 68, rx + rw - 8, 256)
        for b in range(6):
            yc = by0 + 18 + (b + 0.5) * b_row_h
            p.setPen(QColor(b_cols[b]))
            p.drawText(rx + 6, int(yc + 4), b_names[b])
            tr = self.bands_256x6[:, b]
            b_sc = max(1e-4, float(np.max(np.abs(tr))) * 1.15)
            path = QPainterPath()
            ys = yc - (tr / b_sc) * (b_row_h * 0.46)
            path.moveTo(float(bx_s[0]), float(ys[0]))
            for i in range(1, 256, 2):
                path.lineTo(float(bx_s[i]), float(ys[i]))
            p.setPen(QPen(QColor(b_cols[b]), 1.2))
            p.drawPath(path)

        # 4. BOT-RIGHT: 5 WM Quality LEDs + 8 Live Phrygian Hodge Note Bars
        cy0 = by0 + sh2 + 8
        sh3 = max(60, top_y + usable_h - cy0)
        p.fillRect(rx, cy0, rw, sh3, QColor(12, 15, 24))
        p.setPen(QColor("#2ee6a6"))
        p.drawText(rx + 6, cy0 + 14, f"WM HODGE STEERING | Fc={acid_fc:.0f}Hz Note={note_hz:.0f}Hz Acc={acc:.2f}")

        leds = [("CONTACT", q_contact), ("50Hz", q_hum), ("1/f", q_slope), ("TORUS", q_torus), ("WM_SNR", q_snr)]
        lw = (rw - 16) / 5.0
        for i, (nm, qv) in enumerate(leds):
            lx = rx + 8 + int(i * lw)
            lc = QColor("#2ee6a6") if qv >= 0.65 else (QColor("#f5b041") if qv >= 0.35 else QColor("#f87171"))
            p.fillRect(lx, cy0 + 20, int(lw - 6), 14, QColor(lc.red(), lc.green(), lc.blue(), 60))
            p.setPen(lc)
            p.drawText(lx + 4, cy0 + 31, f"{nm}:{int(qv*100)}%")

        phryg = ("R", "b2", "3", "4", "5", "b6", "b7", "8")
        bar_y0 = cy0 + 40
        bar_h = max(24, sh3 - 54)
        bar_w = (rw - 16) / 8.0
        best_k = int(np.argmax(self.g_now_15[5:13]))
        for k in range(8):
            bx = rx + 8 + int(k * bar_w)
            norm = max(0.06, min(1.0, 0.5 + float(self.g_now_15[5 + k]) * 0.8))
            bh = int(bar_h * norm)
            p.fillRect(bx + 2, bar_y0 + (bar_h - bh), int(bar_w - 6), bh, QColor("#2ee6a6") if k == best_k else QColor(56, 189, 248, 120))
            p.setPen(QColor("#e6edf3"))
            p.drawText(bx + 6, bar_y0 + bar_h + 12, phryg[k])
        p.end()


class VisualizerWindow(QMainWindow):
    def __init__(self, width: int = 1360, height: int = 820, fps: int = 60, fullscreen: bool = False):
        super().__init__()
        self.setWindowTitle("NeuroPedal 23,040-D — GPU Visualizer, Live Gradient Mixer & Hardware Bench")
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

        r1 = QHBoxLayout()
        self.btn_debug = QPushButton("DEBUG SCOPE [D]")
        self.btn_debug.setCheckable(True)
        self.btn_debug.clicked.connect(self.toggle_debug)
        r1.addWidget(self.btn_debug)

        btn_p0 = QPushButton("🎧 0% Sim WM")
        btn_p5 = QPushButton("⚡ 50% Co-Pilot")
        btn_p9 = QPushButton("🧠 100% Pure Brain")
        btn_p0.clicked.connect(lambda: self.apply_dual(0.0, 0.50, True))
        btn_p5.clicked.connect(lambda: self.apply_dual(0.50, 0.25, True))
        btn_p9.clicked.connect(lambda: self.apply_dual(1.0, 0.0, True))
        r1.addWidget(btn_p0); r1.addWidget(btn_p5); r1.addWidget(btn_p9)

        r1.addSpacing(12)
        r1.addWidget(QLabel("CHIP HW:"))
        self.cmb_pga = QComboBox()
        for g in (1, 2, 4, 8, 16, 32, 64, 128):
            self.cmb_pga.addItem(f"PGA {g}x", g)
        r1.addWidget(self.cmb_pga)

        self.cmb_sps = QComboBox()
        self.cmb_sps.addItem("250 SPS", 250); self.cmb_sps.addItem("500 SPS", 500)
        r1.addWidget(self.cmb_sps)

        self.cmb_mux = QComboBox()
        self.cmb_mux.addItem("MUX:Normal", 0); self.cmb_mux.addItem("MUX:Noise", 1); self.cmb_mux.addItem("MUX:DC", 2)
        r1.addWidget(self.cmb_mux)

        self.cmb_dc = QComboBox()
        self.cmb_dc.addItem("DCBlk:On", 15); self.cmb_dc.addItem("DCBlk:Off", 0)
        r1.addWidget(self.cmb_dc)

        self.btn_hw_apply = QPushButton("HW: UNVERIFIED")
        self.btn_hw_apply.setStyleSheet("background:#0d9488; color:#fff; border-color:#38bdf8;")
        self.btn_hw_apply.clicked.connect(self.send_hw_udp)
        r1.addWidget(self.btn_hw_apply)
        dock_v.addLayout(r1)

        r2 = QHBoxLayout()
        self.lbl_comp = QLabel("🌀 Fractal 4.669 Φ: 35%")
        self.lbl_comp.setStyleSheet("color:#f5b041; font-weight:bold;")
        self.sld_comp = QSlider(Qt.Orientation.Horizontal); self.sld_comp.setRange(0, 100); self.sld_comp.setValue(35)
        self.sld_comp.valueChanged.connect(self._on_mix_or_stoch_changed)
        r2.addWidget(self.lbl_comp); r2.addWidget(self.sld_comp, 1)

        self.lbl_mast = QLabel("🧠 Sim↔Brain: 0%")
        self.lbl_mast.setStyleSheet("color:#2ee6a6; font-weight:bold;")
        self.sld_mast = QSlider(Qt.Orientation.Horizontal); self.sld_mast.setRange(0, 100); self.sld_mast.setValue(0)
        self.sld_mast.valueChanged.connect(self._on_mastery_changed)
        r2.addWidget(self.lbl_mast); r2.addWidget(self.sld_mast, 2)

        self.lbl_mix = QLabel("Prior↔Brain: 0%")
        self.sld_mix = QSlider(Qt.Orientation.Horizontal); self.sld_mix.setRange(0, 100); self.sld_mix.setValue(0)
        self.sld_mix.valueChanged.connect(self._on_mix_or_stoch_changed)
        r2.addWidget(self.lbl_mix); r2.addWidget(self.sld_mix, 1)

        self.lbl_stoch = QLabel("Stoch: 0.50")
        self.sld_stoch = QSlider(Qt.Orientation.Horizontal); self.sld_stoch.setRange(0, 100); self.sld_stoch.setValue(50)
        self.sld_stoch.valueChanged.connect(self._on_mix_or_stoch_changed)
        r2.addWidget(self.lbl_stoch); r2.addWidget(self.sld_stoch, 1)

        self.lbl_wet = QLabel("Wet: 0.78")
        self.sld_wet = QSlider(Qt.Orientation.Horizontal); self.sld_wet.setRange(0, 100); self.sld_wet.setValue(78)
        self.sld_wet.valueChanged.connect(self._on_mix_or_stoch_changed)
        r2.addWidget(self.lbl_wet); r2.addWidget(self.lbl_wet, 1)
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
                g = int(d.get("gain", 1))
                sps = int(d.get("sps", 250))
                mux = int(d.get("mux", 0))
                dc = int(d.get("dc", 0))
                verified = bool(d.get("verified", True))

                idx_g = self.cmb_pga.findData(g)
                if idx_g >= 0: self.cmb_pga.setCurrentIndex(idx_g)
                idx_s = self.cmb_sps.findData(sps)
                if idx_s >= 0: self.cmb_sps.setCurrentIndex(idx_s)
                idx_m = self.cmb_mux.findData(mux)
                if idx_m >= 0: self.cmb_mux.setCurrentIndex(idx_m)
                idx_d = self.cmb_dc.findData(15 if dc > 0 else 0)
                if idx_d >= 0: self.cmb_dc.setCurrentIndex(idx_d)

                status = "VERIFIED" if verified else "FAIL"
                self.btn_hw_apply.setText(f"{status} {g}x@{sps}")
        except Exception:
            pass

    def _push_sliders_to_vram(self):
        if not self.attached:
            return
        with torch.no_grad():
            self.bus.meta_64[58].fill_(self.sld_mix.value() / 100.0)
            self.bus.meta_64[59].fill_(self.sld_stoch.value() / 100.0)
            self.bus.meta_64[60].fill_(self.sld_wet.value() / 100.0)
            self.bus.meta_64[63].fill_(self.sld_comp.value() / 100.0)
            self.bus.meta_64[57].fill_(1.0)

    def apply_dual(self, mix: float, stoch: float, sync_mast: bool):
        self._syncing_sliders = True
        mi, si = int(round(mix * 100)), int(round(stoch * 100))
        self.sld_mix.setValue(mi); self.sld_stoch.setValue(si)
        if sync_mast:
            self.sld_mast.setValue(mi)
        self.lbl_mast.setText(f"🧠 Sim↔Brain: {self.sld_mast.value()}%")
        self.lbl_mix.setText(f"Prior↔Brain: {mi}%")
        self.lbl_stoch.setText(f"Stoch: {si/100.0:.2f}")
        self._syncing_sliders = False
        self._push_sliders_to_vram()

    def _on_mastery_changed(self, val: int):
        if self._syncing_sliders:
            return
        self.apply_dual(val / 100.0, (100 - val) / 100.0, False)
        self.lbl_mast.setText(f"🧠 Sim↔Brain: {val}%")

    def _on_mix_or_stoch_changed(self, _val: int):
        if self._syncing_sliders:
            return
        ci, mi, si, wi = self.sld_comp.value(), self.sld_mix.value(), self.sld_stoch.value(), self.sld_wet.value()
        self.lbl_comp.setText(f"🌀 Fractal 4.669 Φ: {ci}%")
        self.lbl_mix.setText(f"Prior↔Brain: {mi}%")
        self.lbl_stoch.setText(f"Stoch: {si/100.0:.2f}")
        self.lbl_wet.setText(f"Wet: {wi/100.0:.2f}")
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
    parser = argparse.ArgumentParser(description="100% GPU GLSL + Live Control + 16-ch EEG/WM Quality Bench")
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

#!/usr/bin/env python3
"""
===================================================================================
neuro_wm_visualizer.py — 100% GPU GLSL + 19.7 KB Zero-Copy CUDA->OpenGL Visualizer
===================================================================================
STRICT ZERO-CPU, 100% BRAIN-DRIVEN & ZERO AUDIO-INTERFERENCE ARCHITECTURE:
- ZERO external PRN tags, ZERO .cpu(), ZERO .numpy(), ZERO .item(), ZERO QPainter!
- CUDA packs only a tiny [42 x 120] float32 texture (19.7 KB) and copies it
  Device-to-Device into OpenGL GL_R32F via PBO (~1 us CUDA time!).
- Publishes 1 endogenous frame-flux float (vis_flux -> bus.meta_64[62]) of the
  brain's own rendered 120-D visual motion (resets to 0.0 on close; 0% audio impact!).
- 100% GPU GLSL 330 Core Fragment Shader:
  * Left: 26-mm FreeEEG16-alpha2 (16 electrodes + REF crimson + GND emerald),
    120-Dipole Web, 120-Ray Polar Crown, JEPA Bezier Arc, Alpha/Beta & FastG Waves.
  * Right HUD [H]: 32x120 Bar Matrix, 120-D Chord/Sag/Temp, 16x16 Mahalanobis RDM,
    4x4 Word Gram K, Bottom-Left 10 WM bars, Bottom-Right OUR_AUD / OUR_VIS + 6
    Region probability bars (Oz, Pz, Cz, FCz, F3/F4, Fpz/AFz).
===================================================================================
"""

from __future__ import annotations
import argparse
import ctypes
import math
import sys
import torch
import torch.nn.functional as F
from PyQt6.QtCore import QCoreApplication, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QSurfaceFormat, QVector2D
from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import QApplication, QMainWindow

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

DATA_W = NUM_PAIRS   # 120 columns
DATA_H = 42          # 42 rows -> 20,160 bytes (19.7 KB!)


class _TinyCudaGLBridge:
    """19.7 KB Device-to-Device CUDA VRAM -> OpenGL GL_R32F Texture Bridge (0 CPU copies)."""

    def __init__(self, ctx):
        self.nbytes = DATA_W * DATA_H * 4

        self.libgl = ctypes.CDLL("libGL.so.1")
        self.glGenBuffers = self._gl(ctx, "glGenBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindBuffer = self._gl(ctx, "glBindBuffer", [ctypes.c_uint, ctypes.c_uint])
        self.glBufferData = self._gl(ctx, "glBufferData", [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint])
        self.glDeleteBuffers = self._gl(ctx, "glDeleteBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glGenTextures = self._gl(ctx, "glGenTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindTexture = self._gl(ctx, "glBindTexture", [ctypes.c_uint, ctypes.c_uint])
        self.glTexImage2D = self._gl(
            ctx, "glTexImage2D",
            [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
             ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p],
        )
        self.glTexSubImage2D = self._gl(
            ctx, "glTexSubImage2D",
            [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
             ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p],
        )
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
        self.cuGraphicsResourceGetMappedPointer.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p
        ]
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
        err = self.cuGraphicsGLRegisterBuffer(
            ctypes.byref(self.cuda_res), self.pbo_id, CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD
        )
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
        self.cuGraphicsResourceGetMappedPointer(
            ctypes.byref(self._dev_ptr), ctypes.byref(self._mapped_sz), self.cuda_res
        )
        self.cuMemcpyDtoDAsync(
            self._dev_ptr, ctypes.c_uint64(data_42x120_gpu.data_ptr()), self.nbytes, s_handle
        )
        self.cuGraphicsUnmapResources(1, ctypes.byref(self.cuda_res), s_handle)

        self.glActiveTexture(GL_TEXTURE0)
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, DATA_W, DATA_H, GL_RED, GL_FLOAT, ctypes.c_void_p(0))
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

    def release(self):
        if self.cuda_res.value:
            self.cuGraphicsUnregisterResource(self.cuda_res)
            self.cuda_res = ctypes.c_void_p(0)
        if self.pbo_id:
            p = ctypes.c_uint(self.pbo_id)
            self.glDeleteBuffers(1, ctypes.byref(p))
            self.pbo_id = 0
        if self.tex_id:
            t = ctypes.c_uint(self.tex_id)
            self.glDeleteTextures(1, ctypes.byref(t))
            self.tex_id = 0
        if self.vao_id:
            v = ctypes.c_uint(self.vao_id)
            self.glDeleteVertexArrays(1, ctypes.byref(v))
            self.vao_id = 0


class TinyVRAMStatePacker:
    """Ultra-lightweight GPU packer: <20K ops, 19.7 KB VRAM texture, 100% Brain-Driven, 0 CPU."""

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

        # Endogenous visual motion flux trackers (100% brain-generated visual transients!)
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

        # Endogenous visual transient flux of the rendered mandala + Bezier arc (100% brain-generated!)
        vis_e_now = sparse_120.mean() + 0.5 * torch.sqrt((p1 * p1).sum() + (p2 * p2).sum() + 1e-8)
        self.vis_fast_e.lerp_(vis_e_now, 0.45)
        self.vis_slow_e.lerp_(vis_e_now, 0.04)
        if attached:
            bus.meta_64[62].copy_((self.vis_fast_e - self.vis_slow_e) / (self.vis_slow_e + 1e-3))

        P = self.pack_42x120
        P[0:32].copy_(self.vis_M_4x8x120.reshape(32, NUM_PAIRS))
        P[32].copy_(sparse_120)
        P[33].copy_(self.vis_temp_120)
        P[34].copy_(self.vis_chord_120)
        P[35].copy_(self.vis_sag_120)
        P[36].copy_(self.vis_s_120)
        P[37, 0:64].copy_(self.vis_meta_64)
        P[38, 0:16].copy_(self.vis_K_4x4.reshape(16))
        P[38, 16:18].copy_(p0)
        P[38, 18:20].copy_(p1)
        P[38, 20:22].copy_(p2)
        P[38, 22].copy_(self.active_step_gpu.to(torch.float32))
        P[38, 23:25].copy_(self.vis_wave_beta)
        P[38, 25:27].copy_(self.vis_wave_fastg)
        P[38, 27].copy_(self.vis_rdm_16x16.amax() + 1e-4)
        P[38, 28:92].copy_(self.trail_32x2.reshape(64))

        rdm_flat = self.vis_rdm_16x16.reshape(256)
        P[39, 0:120].copy_(rdm_flat[0:120])
        P[40, 0:120].copy_(rdm_flat[120:240])
        P[41, 0:16].copy_(rdm_flat[240:256])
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

float fetch(int r, int c) {
    return texelFetch(uData, ivec2(c, r), 0).r;
}

float fetchRdm(int idx) {
    int r = 39 + (idx / 120);
    int c = idx - (idx / 120) * 120;
    return fetch(r, c);
}

vec3 paletteRGB(float val, float temp) {
    float p = clamp(0.5 * (1.0 + temp), 0.0, 1.0);
    if (uPalette == 1) {
        return vec3(val * (0.15 + 0.85 * p), val * (0.85 - 0.25 * abs(p - 0.5)), val * (0.90 - 0.65 * p + 0.35 * p * p * p));
    } else if (uPalette == 2) {
        return vec3(val * (0.30 + 0.70 * pow(p, 1.5)), val * (0.20 + 0.75 * sin(3.14159265 * p)), val * (1.00 - 0.55 * p));
    } else {
        return vec3(val * p, val * (0.45 + 0.45 * p), val * (1.0 - 0.65 * p));
    }
}

float segDist2(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float t = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-6), 0.0, 1.0);
    vec2 d = (p - a) - t * ab;
    return dot(d, d);
}

float arrowGlow(vec2 uv, vec2 v) {
    float vn = sqrt(dot(v, v) + 1e-8);
    vec2 vend = (v / vn) * (0.32 * tanh(vn * 8.0) + 0.08);
    float d2s = segDist2(uv, vec2(0.0), vend);
    vec2 dt = uv - vend;
    return max(exp(-d2s * 2600.0) * 0.85, exp(-dot(dt, dt) * 1600.0) * 1.25);
}

vec3 wmBarColor(int idx) {
    if (idx == 0) return vec3(0.20, 0.90, 0.70);
    if (idx == 1) return vec3(0.20, 0.75, 1.00);
    if (idx == 2) return vec3(0.85, 0.65, 1.00);
    if (idx == 3) return vec3(0.25, 1.00, 0.45);
    if (idx == 4) return vec3(1.00, 0.35, 0.30);
    if (idx == 5) return vec3(1.00, 0.80, 0.20);
    if (idx == 6) return vec3(0.30, 0.95, 1.00);
    if (idx == 7) return vec3(1.00, 0.55, 0.85);
    if (idx == 8) return vec3(0.45, 0.85, 1.00);
    return vec3(1.00, 0.90, 0.35);
}

float wmBarVal(int idx) {
    if (idx == 0) return clamp(fetch(37, 0), 0.0, 1.0);
    if (idx == 1) return clamp(fetch(37, 1), 0.0, 1.0);
    if (idx == 2) return clamp(fetch(37, 10) / 2.5, 0.0, 1.0);
    if (idx == 3) return clamp(fetch(37, 11), 0.0, 1.0);
    if (idx == 4) return clamp(fetch(37, 12), 0.0, 1.0);
    if (idx == 5) return clamp(0.5 * (1.0 + fetch(37, 13)), 0.0, 1.0);
    if (idx == 6) return clamp(fetch(37, 16), 0.0, 1.0);
    if (idx == 7) return clamp(0.5 * (1.0 + fetch(37, 17) * 2.0), 0.0, 1.0);
    if (idx == 8) return clamp(fetch(37, 18), 0.0, 1.0);
    return clamp(fetch(37, 19) * 3.0, 0.0, 1.0);
}

vec3 senseBarColor(int idx) {
    if (idx == 0) return vec3(1.00, 0.82, 0.20); // OUR_AUD
    if (idx == 1) return vec3(0.18, 0.95, 1.00); // OUR_VIS
    if (idx == 2) return vec3(0.25, 0.55, 1.00); // Oz
    if (idx == 3) return vec3(0.20, 0.85, 0.85); // Pz
    if (idx == 4) return vec3(0.25, 0.95, 0.45); // Cz
    if (idx == 5) return vec3(0.85, 0.95, 0.25); // FCz
    if (idx == 6) return vec3(1.00, 0.55, 0.20); // F3/F4
    return vec3(1.00, 0.28, 0.55);               // Fpz/AFz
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

    // 1. CORTICAL MANDALA VIEWPORT
    if (px.x >= xOff && px.x < xOff + S && px.y >= yOff && px.y < yOff + S) {
        vec2 uv = ((px - vec2(xOff, yOff)) / (0.5 * S)) - 1.0;
        float r = length(uv);
        float theta = atan(uv.y, uv.x);

        float webInt = 0.0;
        float webTmp = 0.0;
        if (r < 0.65) {
            int idx = 0;
            for (int i = 0; i < 16; i++) {
                for (int j = i + 1; j < 16; j++) {
                    float w = fetch(32, idx);
                    if (w > 0.015) {
                        float d2 = segDist2(uv, ELEC[i], ELEC[j]);
                        float m = exp(-d2 * 1150.0) * w * 0.42;
                        webInt += m;
                        webTmp += m * fetch(33, idx);
                    }
                    idx++;
                }
            }
            webTmp /= (webInt + 1e-4);
        }

        float crownInt = 0.0;
        float crownTmp = 0.0;
        if (r >= 0.61 && r < 0.96) {
            for (int d = 0; d < 120; d++) {
                float rayAng = -3.14159265 + (6.2831853 * float(d)) / 120.0;
                float da = sin(0.5 * (theta - rayAng));
                float angM = exp(-(da * da) * 950.0);
                float rayLen = 0.06 + 0.24 * clamp(fetch(32, d) / 2.5, 0.0, 1.0);
                float radM = 1.0 / (1.0 + exp(-((rayLen - (r - 0.63)) * 55.0)));
                float c = angM * radM;
                crownInt += c;
                crownTmp += c * fetch(33, d);
            }
            crownTmp /= (crownInt + 1e-4);
        }

        float elGlow = 0.0;
        for (int i = 0; i < 16; i++) {
            vec2 de = uv - ELEC[i];
            elGlow = max(elGlow, exp(-dot(de, de) * 1900.0));
        }
        float refGlow = exp(-dot(uv - REF_PIN, uv - REF_PIN) * 1400.0);
        float gndGlow = exp(-dot(uv - GND_PIN, uv - GND_PIN) * 1400.0);
        float pcbRing = exp(-((r - 0.635) * (r - 0.635)) * 5500.0) * 0.25;

        vec2 p0 = vec2(fetch(38, 16), fetch(38, 17));
        vec2 p1 = vec2(fetch(38, 18), fetch(38, 19));
        vec2 p2 = vec2(fetch(38, 20), fetch(38, 21));
        float arcGlow = 0.0;
        if (r < 0.65) {
            for (int k = 0; k < 28; k++) {
                float t = float(k) / 27.0;
                float omt = 1.0 - t;
                vec2 bp = omt * omt * p0 + 2.0 * omt * t * p1 + t * t * p2;
                vec2 db = uv - bp;
                arcGlow = max(arcGlow, exp(-dot(db, db) * 2400.0));
            }
        }
        float trailGlow = 0.0;
        if (r < 0.65) {
            for (int k = 0; k < 32; k++) {
                vec2 tp = vec2(fetch(38, 28 + k * 2), fetch(38, 29 + k * 2));
                vec2 dt = uv - tp;
                trailGlow += exp(-dot(dt, dt) * 3000.0);
            }
            trailGlow *= 0.25;
        }
        float futDot = exp(-dot(uv - p2, uv - p2) * 1800.0);
        float pastDot = exp(-dot(uv - p0, uv - p0) * 2200.0);

        vec2 wb = vec2(fetch(38, 23), fetch(38, 24));
        vec2 wg = vec2(fetch(38, 25), fetch(38, 26));
        float wbGlow = (r < 0.55) ? arrowGlow(uv, wb) : 0.0;
        float wgGlow = (r < 0.55) ? arrowGlow(uv, wg) : 0.0;

        col += paletteRGB(webInt, webTmp)
             + paletteRGB(crownInt * 0.90, crownTmp)
             + vec3(1.0, 0.85, 0.25) * arcGlow
             + vec3(0.25, 0.85, 1.0) * trailGlow
             + vec3(1.2, 0.22, 0.88) * futDot
             + vec3(0.12, 0.82, 1.2) * pastDot
             + vec3(1.0, 0.22, 0.35) * wbGlow
             + vec3(0.15, 0.95, 0.85) * wgGlow
             + vec3(1.0, 0.25, 0.12) * refGlow
             + vec3(0.15, 1.0, 0.45) * gndGlow
             + vec3(0.78) * elGlow
             + vec3(0.55) * pcbRing;
    }

    // 2. RIGHT-SIDE 100% GPU WORKING MEMORY & SENSE HUD
    float hx0 = S + 28.0;
    float hw = uRes.x - hx0 - 18.0;
    if (uShowHud == 1 && hw > 160.0 && px.x >= hx0 && px.x < hx0 + hw) {
        float lx = (px.x - hx0) / hw;
        float ph1 = uRes.y * 0.33;
        float py2 = 28.0 + ph1;
        float ph2 = uRes.y * 0.14;
        float py3 = py2 + ph2 + 12.0;
        float ph3 = uRes.y * 0.24;
        float py4 = py3 + ph3 + 12.0;
        float ph4 = max(40.0, uRes.y - py4 - 16.0);

        if (px.y >= 16.0 && px.y < 16.0 + ph1) {
            float ly = (px.y - 16.0) / ph1;
            int step = clamp(int(lx * 32.0), 0, 31);
            int dip = clamp(int((1.0 - ly) * 120.0), 0, 119);
            float mv = fetch(step, dip);
            col = paletteRGB(abs(mv) * 2.2, mv);
            float act = fetch(38, 22);
            if (abs(lx * 32.0 - (act + 0.5)) < 0.42) col += vec3(0.65);
            if (abs(lx - 0.25) < 0.003 || abs(lx - 0.50) < 0.003 || abs(lx - 0.75) < 0.003) col += vec3(0.30);
        }
        else if (px.y >= py2 && px.y < py2 + ph2) {
            float ly = (px.y - py2) / ph2;
            int dip = clamp(int(lx * 120.0), 0, 119);
            float tmp = fetch(33, dip);
            float val = (ly < 0.333) ? abs(fetch(34, dip)) * 2.5
                      : (ly < 0.666) ? abs(fetch(35, dip)) * 3.5
                      : 0.5 * (1.0 + tmp);
            col = paletteRGB(val, tmp);
        }
        else if (px.y >= py3 && px.y < py3 + ph3) {
            float sq = min(ph3, (hw - 14.0) * 0.5);
            float ry = (px.y - py3) / sq;
            if (ry >= 0.0 && ry < 1.0) {
                if (px.x < hx0 + sq) {
                    float rx = (px.x - hx0) / sq;
                    int rIdx = clamp(int(ry * 16.0), 0, 15) * 16 + clamp(int(rx * 16.0), 0, 15);
                    float rv = clamp(fetchRdm(rIdx) / max(fetch(38, 27), 1e-4), 0.0, 1.0);
                    col = paletteRGB(rv, rv * 2.0 - 1.0);
                } else if (px.x >= hx0 + sq + 14.0 && px.x < hx0 + 2.0 * sq + 14.0) {
                    float kx = (px.x - (hx0 + sq + 14.0)) / sq;
                    int kIdx = clamp(int(ry * 4.0), 0, 3) * 4 + clamp(int(kx * 4.0), 0, 3);
                    float kv = fetch(38, kIdx);
                    col = paletteRGB(abs(kv), kv);
                }
            }
        }
        else if (px.y >= py4 && px.y < py4 + ph4) {
            float ly = (px.y - py4) / ph4;
            if (lx < 0.50) {
                float sx = lx / 0.50;
                float rowF = ly * 10.0;
                int rowI = clamp(int(rowF), 0, 9);
                float rf = fract(rowF);
                if (rf > 0.16 && rf < 0.84) {
                    float v = wmBarVal(rowI);
                    vec3 bc = wmBarColor(rowI);
                    col = (sx <= v) ? bc * 0.92 : bc * 0.11;
                }
            } else if (lx >= 0.54) {
                float sx = (lx - 0.54) / 0.46;
                float rowF = ly * 8.0;
                int rowI = clamp(int(rowF), 0, 7);
                float rf = fract(rowF);
                if (rf > 0.16 && rf < 0.84) {
                    float v = senseBarVal(rowI);
                    vec3 bc = senseBarColor(rowI);
                    col = (sx <= v) ? bc * 0.96 : bc * 0.12;
                }
            }
        }
    }

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


class ZeroCopyGLWidget(QOpenGLWidget):
    """Pure GPU QOpenGLWidget: 19.7 KB CUDA->PBO->GL_R32F + Pure GLSL 330 Core Shader."""

    def __init__(self, fps: int, parent=None):
        super().__init__(parent)
        self.palette_mode = 1
        self.show_hud = True
        self.bus = HardwareVRAMBus()
        self.attached = self.bus.try_attach_to_existing_vram()
        self.vis_stream = torch.cuda.Stream(priority=0)
        self.packer = TinyVRAMStatePacker()
        self.bridge: _TinyCudaGLBridge | None = None
        self.gl_prog: QOpenGLShaderProgram | None = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(max(12, int(1000 / max(15, fps))))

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
        if not self.attached:
            self.attached = self.bus.try_attach_to_existing_vram()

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

    def closeEvent(self, event):
        if self.attached:
            self.bus.meta_64[62].zero_()
        if self.bridge is not None:
            self.makeCurrent()
            self.bridge.release()
            self.doneCurrent()
        super().closeEvent(event)


class VisualizerWindow(QMainWindow):
    def __init__(self, width: int = 1280, height: int = 720, fps: int = 60, fullscreen: bool = False):
        super().__init__()
        self.setWindowTitle("NeuroPedal — 100% GPU GLSL Zero-Copy Working Memory Visualizer")
        self.resize(width, height)
        self.gl_widget = ZeroCopyGLWidget(fps=fps, parent=self)
        self.setCentralWidget(self.gl_widget)
        if fullscreen:
            self.showFullScreen()

    def keyPressEvent(self, event: QKeyEvent):
        k = event.key()
        if k in (Qt.Key.Key_F, Qt.Key.Key_F11):
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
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


def main():
    parser = argparse.ArgumentParser(description="100% GPU GLSL + 19.7 KB Zero-Copy CUDA->GL WM Visualizer")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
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

#!/usr/bin/env python3
"""100% GPU GLSL 330 Core Zero-Copy CUDA-OpenGL PBO Mandala & Smooth Continuous-River VRAM Packer."""

from __future__ import annotations
import ctypes
import math
import torch
import torch.nn.functional as F
from PyQt6.QtGui import QVector2D
from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from neuro_vram_bus import HardwareVRAMBus
from neuro_wm_geometry import FREEEEG16_COORDS_X, FREEEEG16_COORDS_Y, NUM_CHANNELS, NUM_PAIRS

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

DATA_W = NUM_PAIRS  # 120
DATA_H = 42
VIS_G = 4
VIS_L = 8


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
            raise RuntimeError(f"cuGraphicsGLRegisterBuffer failed (CUDA err {err})")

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
        cuda_stream.synchronize()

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
            raise RuntimeError("CUDA GPU required for Zero-Copy GLSL Visualizer.")
        self.device = device or torch.device("cuda:0")
        scale_mm = 0.62 / 10.6
        ex = torch.tensor(FREEEEG16_COORDS_X, device=self.device, dtype=torch.float32) * scale_mm
        ey = torch.tensor(FREEEEG16_COORDS_Y, device=self.device, dtype=torch.float32) * scale_mm
        i_idx, j_idx = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1, device=self.device)
        p2 = torch.stack([ex[j_idx] - ex[i_idx], ey[j_idx] - ey[i_idx]], dim=1)
        p2_orth, _ = torch.linalg.qr(p2, mode="reduced")
        self.proj_2x120 = (p2_orth.T * 2.8).contiguous()

        self.vis_M_32x120 = torch.zeros(32, NUM_PAIRS, device=self.device)
        self.vis_s_120 = torch.ones(NUM_PAIRS, device=self.device) / math.sqrt(float(NUM_PAIRS))
        self.vis_chord_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_sag_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_temp_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_sparse_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_p0 = torch.zeros(2, device=self.device)
        self.vis_p1 = torch.zeros(2, device=self.device)
        self.vis_p2 = torch.zeros(2, device=self.device)
        self.vis_K_4x4 = torch.eye(VIS_G, device=self.device)
        self.vis_rdm_16x16 = torch.zeros(16, 16, device=self.device)
        self.vis_meta_64 = torch.zeros(64, device=self.device)
        self.vis_wave_beta = torch.zeros(2, device=self.device)
        self.vis_wave_fastg = torch.zeros(2, device=self.device)
        self.trail_32x2 = torch.zeros(32, 2, device=self.device)
        self.phase_clock_gpu = torch.zeros((), dtype=torch.float32, device=self.device)
        self.d_idx_120 = torch.arange(NUM_PAIRS, device=self.device, dtype=torch.float32)
        self.vis_fast_e = torch.tensor(0.1, device=self.device)
        self.vis_slow_e = torch.tensor(0.1, device=self.device)
        self.pack_42x120 = torch.zeros((DATA_H, DATA_W), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def step_and_pack_vram(self, bus: HardwareVRAMBus, attached: bool) -> torch.Tensor:
        self.phase_clock_gpu.add_(0.04)
        raw_32x120 = bus.wm_field_5x5x32x120[1, 3]
        has_live = (raw_32x120.abs().amax() > 1e-5) if attached else torch.tensor(False, device=self.device)

        # Smooth continuous FIFO river (no teleporting argmax cursor!)
        t = self.phase_clock_gpu
        demo_vec = torch.sin(self.d_idx_120 * 0.15 + t) * torch.cos(self.d_idx_120 * 0.07 - t * 0.6)
        demo_M = torch.roll(self.vis_M_32x120, shifts=-1, dims=0)
        demo_M[-1].copy_(demo_vec)
        # Smooth visual temporal filter (0.30) keeps river crisp yet silky at 60 FPS!
        live_M = self.vis_M_32x120 + 0.32 * (raw_32x120 - self.vis_M_32x120)
        self.vis_M_32x120.copy_(torch.where(has_live, live_M, demo_M))

        self.vis_meta_64.lerp_(torch.where(has_live, bus.meta_64, self.vis_meta_64 * 0.98), 0.20)
        demo_wb = torch.stack([torch.cos(t * 0.7), torch.sin(t * 0.7)]) * 0.15
        demo_wg = torch.stack([-torch.cos(t * 0.7 + 0.3), -torch.sin(t * 0.7 + 0.3)]) * 0.15
        self.vis_wave_beta.lerp_(torch.where(has_live, bus.meta_64[42:44], demo_wb), 0.14)
        self.vis_wave_fastg.lerp_(torch.where(has_live, bus.meta_64[46:48], demo_wg), 0.14)
        self.vis_rdm_16x16.lerp_(torch.where(has_live, bus.ripple_dag_5x16x16[1], self.vis_rdm_16x16 * 0.98), 0.18)

        # Continuous trajectory directly along the flowing 32-slot river (0=Past .. 16=Mid .. 31=NOW!)
        M = self.vis_M_32x120
        z_past = M[0:8].mean(dim=0)
        z_now  = M[12:20].mean(dim=0)
        z_fut  = M[24:32].mean(dim=0)
        cur_120 = M[28:32].mean(dim=0)

        v_chord = z_fut - z_past
        rel_mid = z_now - z_past
        proj_c = (rel_mid * v_chord).sum() / ((v_chord * v_chord).sum() + 1e-5)
        v_sag = rel_mid - proj_c * v_chord
        st_p, st_f = (z_now - z_past).abs(), (z_fut - z_now).abs()
        v_temp = (st_f - st_p) / (st_f + st_p + 1e-4)

        self.vis_chord_120.lerp_(v_chord, 0.16)
        self.vis_sag_120.lerp_(v_sag, 0.16)
        self.vis_temp_120.lerp_(v_temp, 0.16)

        s_next = self.vis_s_120 + 0.14 * self.vis_chord_120 + 0.10 * (cur_120 - self.vis_s_120)
        self.vis_s_120.copy_(s_next * torch.rsqrt((s_next * s_next).sum() + 1e-6))

        M_flat = M.view(VIS_G, VIS_L * NUM_PAIRS)
        M_norm = M_flat * torch.rsqrt((M_flat * M_flat).sum(dim=1, keepdim=True) + 1e-6)
        self.vis_K_4x4.lerp_(torch.mm(M_norm, M_norm.T), 0.15)

        # Smooth 60-FPS Bezier arc & trail (zero jitter!)
        self.vis_p0.lerp_(torch.mv(self.proj_2x120, z_past).clamp(-0.52, 0.52), 0.18)
        self.vis_p1.lerp_(torch.mv(self.proj_2x120, z_now + self.vis_sag_120 * 1.2).clamp(-0.55, 0.55), 0.18)
        self.vis_p2.lerp_(torch.mv(self.proj_2x120, z_fut).clamp(-0.52, 0.52), 0.18)
        pt_s = torch.mv(self.proj_2x120, self.vis_s_120).clamp(-0.52, 0.52)

        self.trail_32x2.copy_(torch.roll(self.trail_32x2, shifts=-1, dims=0))
        self.trail_32x2[-1].copy_(pt_s)

        amp_120 = cur_120.abs() * 0.65 + self.vis_s_120.abs() * 0.35
        rel_120 = (amp_120 / (amp_120.mean() + 1e-4)).clamp(0.0, 3.5)
        sparse_now = torch.pow(torch.relu(rel_120 - 0.85), 1.8).clamp(0.0, 2.5)
        self.vis_sparse_120.lerp_(sparse_now, 0.18)

        vis_e_now = self.vis_sparse_120.mean() + 0.5 * torch.sqrt((self.vis_p1 ** 2).sum() + (self.vis_p2 ** 2).sum() + 1e-8)
        self.vis_fast_e.lerp_(vis_e_now, 0.45)
        self.vis_slow_e.lerp_(vis_e_now, 0.04)
        if attached:
            bus.meta_64[62].copy_((self.vis_fast_e - self.vis_slow_e) / (self.vis_slow_e + 1e-3))

        P = self.pack_42x120
        P[0:32].copy_(M)
        P[32].copy_(self.vis_sparse_120); P[33].copy_(self.vis_temp_120)
        P[34].copy_(self.vis_chord_120); P[35].copy_(self.vis_sag_120); P[36].copy_(self.vis_s_120)
        P[37, 0:64].copy_(self.vis_meta_64)
        P[38, 0:16].copy_(self.vis_K_4x4.reshape(16))
        P[38, 16:18].copy_(self.vis_p0); P[38, 18:20].copy_(self.vis_p1); P[38, 20:22].copy_(self.vis_p2)
        P[38, 22].fill_(31.0)  # Live river head sits smoothly at right edge (slot 31 = NOW)!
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
    if (idx == 2) return vec3(0.25, 1.00, 0.45); if (idx == 3) return vec3(1.00, 0.80, 0.20);
    if (idx == 4) return vec3(1.00, 0.30, 0.30); if (idx == 5) return vec3(0.30, 0.95, 1.00);
    if (idx == 6) return vec3(0.85, 0.65, 1.00); if (idx == 7) return vec3(1.00, 0.55, 0.85);
    if (idx == 8) return vec3(0.45, 0.85, 1.00); return vec3(1.00, 0.90, 0.35);
}
float wmBarVal(int idx) {
    if (idx == 0) return clamp(fetch(37, 0), 0.0, 1.0);
    if (idx == 1) return clamp(fetch(37, 1), 0.0, 1.0);
    if (idx == 2) return clamp(fetch(37, 6) / 8.0, 0.0, 1.0);
    if (idx == 3) return clamp(fetch(37, 7) / 8.0, 0.0, 1.0);
    if (idx == 4) return clamp(fetch(37, 8), 0.0, 1.0);
    if (idx == 5) return clamp(fetch(37, 11), 0.0, 1.0);
    if (idx == 6) return clamp(fetch(37, 12), 0.0, 1.0);
    if (idx == 7) return clamp(fetch(37, 13), 0.0, 1.0);
    if (idx == 8) return clamp(fetch(37, 28), 0.0, 1.0);
    return clamp(fetch(37, 29), 0.0, 1.0);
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
             + vec3(1.0, 0.25, 0.12) * exp(-dot(uv - REF_PIN, uv - REF_PIN) * 1400.0)
             + vec3(0.15, 1.0, 0.45) * exp(-dot(uv - GND_PIN, uv - GND_PIN) * 1400.0)
             + vec3(0.78) * elGlow + vec3(0.55) * exp(-((r - 0.635) * (r - 0.635)) * 5500.0) * 0.25;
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
            if (lx > 0.985) col += vec3(0.35);  // Subtle NOW highlight at right edge of river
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
            float rowF = ly * 10.0; int rowI = clamp(int(rowF), 0, 9);
            if (fract(rowF) > 0.16 && fract(rowF) < 0.84) {
                vec3 bc = wmBarColor(rowI);
                col = (lx <= wmBarVal(rowI)) ? bc * 0.92 : bc * 0.11;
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
        rw, rh = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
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

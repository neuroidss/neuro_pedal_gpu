#!/usr/bin/env python3
"""100% GPU-Locked Pure-Phase Heterarchical WM & Multi-Style Psytrance Host (Compile-First Triton + CUDAGraph)."""

from __future__ import annotations
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
from collections import deque
import gc
import json
import select
import sys
import threading
import time
import numpy as np
import torch

from neuro_wm_core_universal import CanonicalJEPAWMCore, NUM_CHANNELS, NUM_PAIRS
from neuro_dsp_engine import GPUCoherentNeuroPedal, NUM_TELEMETRY

try:
    from neuro_vram_bus import HardwareVRAMBus, IPC_HANDLE_FILE
    HAS_VRAM_BUS = True
except ImportError:
    HAS_VRAM_BUS = False
    IPC_HANDLE_FILE = ""

HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"


def select_audio_output_device(sd, requested_dev: str | None) -> tuple[int | str | None, str]:
    devs = sd.query_devices()
    if requested_dev:
        if requested_dev.isdigit():
            idx = int(requested_dev)
            return idx, devs[idx]["name"]
        return requested_dev, requested_dev
    for pref in ("pipewire", "pulse", "default"):
        for idx, d in enumerate(devs):
            if d.get("max_output_channels", 0) >= 2 and pref in d.get("name", "").lower():
                return idx, f"#{idx} {d['name']}"
    for idx, d in enumerate(devs):
        if d.get("max_output_channels", 0) >= 2:
            return idx, f"#{idx} {d['name']}"
    return None, "system-default"


def start_eeg_io_thread(eeg_source, serial_port, baud_rate, raw_byte_queue, raw_float_queue, lsl_meta, stop_evt):
    if eeg_source == "serial":
        import serial
        def _loop():
            buf, ser = bytearray(), None
            while not stop_evt.is_set():
                if ser is None:
                    try:
                        ser = serial.Serial(serial_port, baud_rate, timeout=0.005)
                        print(f"[SERIAL] {serial_port}", flush=True)
                    except Exception:
                        time.sleep(0.5); continue
                try:
                    data = ser.read(256)
                    if not data: continue
                    buf.extend(data)
                    while len(buf) >= 51:
                        if buf[0] == 0xA0 and buf[50] == 0xC0:
                            raw_byte_queue.append(bytes(buf[2:50])); del buf[:51]
                        else:
                            buf.pop(0)
                except Exception:
                    ser = None; time.sleep(0.2)
        threading.Thread(target=_loop, daemon=True).start()
    elif eeg_source == "lsl":
        from pylsl import StreamInlet, resolve_streams, cf_int32
        def _loop():
            inlet = None
            last_rx_t = time.perf_counter()
            while not stop_evt.is_set():
                if inlet is None:
                    st = [s for s in resolve_streams(wait_time=0.5) if s.channel_count() == NUM_CHANNELS]
                    if st:
                        inlet = StreamInlet(st[0], max_buflen=1, max_chunklen=8, recover=True)
                        lsl_meta["is_int32"] = (inlet.info().channel_format() == cf_int32)
                        lsl_meta["connected"] = True
                        last_rx_t = time.perf_counter()
                        print(f"[LSL] Connected: {st[0].name()} ({inlet.info().nominal_srate():.0f} Hz)", flush=True)
                    else:
                        continue
                chunk, _ = inlet.pull_chunk(timeout=0.005, max_samples=8)
                if chunk:
                    last_rx_t = time.perf_counter()
                    lsl_meta["rx_samples"] += len(chunk)
                    for row in chunk:
                        raw_float_queue.append(row)
                elif (time.perf_counter() - last_rx_t) > 2.0:
                    print("[LSL] Stream idle >2s, re-resolving...", flush=True)
                    inlet = None
                    lsl_meta["connected"] = False
        threading.Thread(target=_loop, daemon=True).start()


def compile_and_lock_gpu_graphs(core, pedal, test_pluck: bool, enable_triton: bool, eeg_source: str, stream: torch.cuda.Stream):
    """
    Synchronous compile-first phase: compiles Triton GPU kernels + captures CUDAGraphs + verifies
    pure GPU latency BEFORE any EEG I/O, audio stream, or UI loop is allowed to start!
    """
    device = core.device
    sx_raw = torch.zeros(NUM_CHANNELS, device=device, dtype=torch.float32)
    scale_in_gpu = torch.tensor(1.0, device=device, dtype=torch.float32)

    def _wm(x_raw, sc):
        core.step_single_gpu(x_raw * sc)

    def _sim():
        core.step_single_gpu(core.synthesize_eeg_sample_gpu(1)[0])

    def _aud():
        if pedal.mode == "accompaniment" and test_pluck:
            pedal.static_x_aud.copy_(pedal.synth_test_guitar_pluck_gpu())
        pedal.process_block_gpu(pedal.static_x_aud, core)
        pedal.pack_telemetry_gpu(core)

    t0 = time.perf_counter()
    if enable_triton and hasattr(torch, "compile"):
        print("⏳ [GPU COMPILE] Compiling Triton kernels (full GPU lock, no CPU fallback)...", flush=True)
        inductor_opts = {"triton.cudagraphs": False, "max_autotune": False}
        f_wm = torch.compile(_wm, fullgraph=True, options=inductor_opts)
        f_sim = torch.compile(_sim, fullgraph=True, options=inductor_opts) if eeg_source == "sim" else None
        f_aud = torch.compile(_aud, fullgraph=True, options=inductor_opts)
    else:
        print("⏳ [GPU LOCK] Capturing CUDAGraphs...", flush=True)
        f_wm = _wm
        f_sim = _sim if eeg_source == "sim" else None
        f_aud = _aud

    # Warmup & Triton compilation synchronously on audio_stream
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(4):
            f_wm(sx_raw, scale_in_gpu)
            if f_sim is not None:
                f_sim()
            f_aud()
    stream.synchronize()

    # Capture locked CUDAGraphs
    g_wm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_wm, stream=stream), torch.no_grad():
        f_wm(sx_raw, scale_in_gpu)

    g_sim = None
    if f_sim is not None:
        g_sim = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sim, stream=stream), torch.no_grad():
            f_sim()

    g_aud = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_aud, stream=stream), torch.no_grad():
        f_aud()
    stream.synchronize()

    # Verify locked GPU execution speed over 100 replays
    tb = time.perf_counter()
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(100):
            g_wm.replay()
            g_aud.replay()
    stream.synchronize()
    us_per_step = ((time.perf_counter() - tb) / 100.0) * 1e6

    print(
        f"✅ [GPU LOCKED] {'Triton + ' if enable_triton else ''}CUDAGraph compiled in {time.perf_counter() - t0:.2f}s "
        f"| Verified pure GPU step (WM+Synth): {us_per_step:.0f} us",
        flush=True,
    )
    return sx_raw, scale_in_gpu, g_wm, g_sim, g_aud


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("❌ Strict GPU-only policy: CUDA GPU is required! CPU execution is disabled.")

    p = argparse.ArgumentParser(description="100% GPU-Locked Pure-Phase Heterarchical WM & Psytrance Synth")
    p.add_argument("--mode", type=str, default="psytrance", choices=["psytrance", "generator", "accompaniment"])
    p.add_argument("--eeg-mix", type=float, default=0.0)
    p.add_argument("--sim-capacity", type=float, default=0.70, help="Simulator WM breadth [0.05..1.0]")
    p.add_argument("--c-floor", type=float, default=1.5)
    p.add_argument("--no-auto-c", action="store_true", default=False)
    p.add_argument("--sign-ciplv", action="store_true", default=False, help="Enable 1-bit Sign-Matrix ciPLV (Bruña 2018)")
    p.add_argument("--stochastic", type=float, default=0.25)
    p.add_argument("--emu-bpm", type=float, default=138.0)
    p.add_argument("--eeg-source", type=str, default="sim", choices=["sim", "serial", "lsl"])
    p.add_argument("--serial-port", type=str, default="/dev/ttyACM0")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--eeg-fs", type=float, default=250.0)
    p.add_argument("--mains-hz", type=float, default=50.0)
    p.add_argument("--gain", type=float, default=32.0)
    p.add_argument("--audio-fs", type=int, default=48000)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--pa-blocksize", type=int, default=256)
    p.add_argument("--queue-blocks", type=int, default=12)
    p.add_argument("--audio-device", type=str, default=None)
    p.add_argument("--list-devices", action="store_true", default=False)
    p.add_argument("--wet", type=float, default=0.80)
    p.add_argument("--compile", action="store_true", default=True, help="Triton compile (ON by default)")
    p.add_argument("--no-compile", dest="compile", action="store_false", help="Skip Triton compile (CUDAGraph only)")
    p.add_argument("--debug-eeg", action="store_true", default=False)
    p.add_argument("--test-pluck", action="store_true", default=False)
    p.add_argument("--fpga-sim", action="store_true", default=False)
    p.add_argument("--publish-vram-bus", action="store_true", default=False)
    args = p.parse_args()

    import sounddevice as sd
    if args.list_devices:
        print(sd.query_devices()); return

    out_dev, out_dev_name = select_audio_output_device(sd, args.audio_device)

    init_gain, init_fs = float(args.gain), float(args.eeg_fs)
    if os.path.exists(HW_STATE_FILE):
        try:
            with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                hw_s = json.load(f)
            if time.time() - float(hw_s.get("ts", 0)) < 3600:
                init_gain = float(hw_s.get("gain", init_gain))
                init_fs = float(hw_s.get("sps", init_fs))
                print(f"🔗 [HW SYNC] PGA={init_gain:.0f}x SPS={init_fs:.0f}Hz from {HW_STATE_FILE}", flush=True)
        except Exception:
            pass

    # STEP 1: Allocate strictly on CUDA GPU & COMPILE SYNCHRONOUSLY BEFORE STARTING ANYTHING ELSE!
    device = torch.device("cuda:0")
    core = CanonicalJEPAWMCore(
        eeg_fs=init_fs, gain_pga=init_gain, fpga_sim_q15=args.fpga_sim,
        sign_matrix_ciplv=args.sign_ciplv, mains_hz=args.mains_hz, device=device,
    )
    pedal = GPUCoherentNeuroPedal(
        audio_fs=args.audio_fs, block_size=args.block_size, mode=args.mode,
        eeg_mix=args.eeg_mix, sim_capacity=args.sim_capacity,
        auto_complexity=(not args.no_auto_c), c_floor=args.c_floor,
        stochastic=args.stochastic, emu_bpm=args.emu_bpm, wet_mix=args.wet, device=device,
    )
    audio_stream = torch.cuda.Stream(device=device, priority=-1)
    sx_raw, scale_in_gpu, g_wm, g_sim, g_aud = compile_and_lock_gpu_graphs(
        core, pedal, args.test_pluck, args.compile, args.eeg_source, audio_stream
    )

    # STEP 2: Publish VRAM Bus AFTER compilation is complete
    vram_bus = HardwareVRAMBus() if (args.publish_vram_bus and HAS_VRAM_BUS) else None
    if vram_bus is not None:
        vram_bus.allocate_and_publish_vram_handle()
        try:
            if os.path.exists(IPC_HANDLE_FILE):
                os.chmod(IPC_HANDLE_FILE, 0o600)
        except Exception:
            pass
        vram_bus.meta_64[54].fill_(0.0 if args.no_auto_c else 1.0)
        vram_bus.meta_64[55].fill_(1.0 if args.sign_ciplv else 0.0)
        vram_bus.meta_64[57].zero_()
        vram_bus.meta_64[58].fill_(float(args.eeg_mix))
        vram_bus.meta_64[59].fill_(float(args.stochastic))
        vram_bus.meta_64[60].fill_(float(args.wet))
        vram_bus.meta_64[61].fill_(float(args.sim_capacity))
        vram_bus.meta_64[63].fill_(float(args.c_floor))

    # STEP 3: Start EEG I/O & Locked GPU Replay Worker
    raw_byte_q, raw_float_q = deque(maxlen=128), deque(maxlen=128)
    lsl_meta = {"is_int32": False, "connected": False, "rx_samples": 0}
    stop_evt = threading.Event()
    start_eeg_io_thread(args.eeg_source, args.serial_port, args.baud, raw_byte_q, raw_float_q, lsl_meta, stop_evt)

    N = pedal.block_size
    target_blocks = max(6, int(args.queue_blocks))
    need_live_duplex = (args.mode == "accompaniment") and (not args.test_pluck)
    in_audio_q, out_audio_q = deque(maxlen=target_blocks + 16), deque(maxlen=target_blocks + 16)
    gpu_wake_evt = threading.Event()
    shared = {
        "ticks": 0, "drained": 0, "xruns": 0, "gpu_us": 0.0,
        "stats": [0.0] * NUM_TELEMETRY, "ch_rms": [0.0] * NUM_CHANNELS,
        "mix": float(args.eeg_mix), "stoch": float(args.stochastic), "wet": float(args.wet),
        "sim_cap": float(args.sim_capacity), "c_floor": float(args.c_floor),
        "auto_c": (not args.no_auto_c), "sign_m": bool(args.sign_ciplv),
        "debug_eeg": bool(args.debug_eeg), "eeg_live_rx": 0, "hw_mtime": 0.0,
        "audio_mode": "callback",
    }

    host_eeg_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=True)
    host_eeg_np = host_eeg_pin.numpy()

    def _gpu_worker():
        sim_acc = 0.0
        gc.disable()
        try:
            while not stop_evt.is_set():
                if need_live_duplex:
                    if not in_audio_q:
                        gpu_wake_evt.wait(0.002); gpu_wake_evt.clear(); continue
                    in_chunk = in_audio_q.popleft()
                else:
                    if len(out_audio_q) >= target_blocks:
                        gpu_wake_evt.wait(0.002); gpu_wake_evt.clear(); continue
                    in_chunk = None

                t0 = time.perf_counter()
                with torch.cuda.stream(audio_stream), torch.no_grad():
                    if vram_bus is not None and (shared["ticks"] & 15) == 0:
                        if float(vram_bus.meta_64[57].item()) > 0.5:
                            pedal.auto_complexity_gpu.copy_(vram_bus.meta_64[54].clamp(0.0, 1.0), non_blocking=True)
                            core.sign_matrix_gpu.copy_(vram_bus.meta_64[55].clamp(0.0, 1.0), non_blocking=True)
                            pedal.eeg_mix_gpu.copy_(vram_bus.meta_64[58].clamp(0.0, 1.0), non_blocking=True)
                            pedal.stochastic_gpu.copy_(vram_bus.meta_64[59].clamp(0.0, 1.0), non_blocking=True)
                            pedal.wet_mix_gpu.copy_(vram_bus.meta_64[60].clamp(0.0, 1.0), non_blocking=True)
                            pedal.solver.sim_capacity_gpu.copy_(vram_bus.meta_64[61].clamp(0.05, 1.0), non_blocking=True)
                            pedal.c_floor_gpu.copy_(vram_bus.meta_64[63].clamp(0.4, 12.0), non_blocking=True)
                            shared["auto_c"] = float(vram_bus.meta_64[54].item()) > 0.5
                            shared["sign_m"] = float(vram_bus.meta_64[55].item()) > 0.5
                            shared["mix"] = float(vram_bus.meta_64[58].item())
                            shared["stoch"] = float(vram_bus.meta_64[59].item())
                            shared["wet"] = float(vram_bus.meta_64[60].item())
                            shared["sim_cap"] = float(vram_bus.meta_64[61].item())
                            shared["c_floor"] = float(vram_bus.meta_64[63].item())
                            vram_bus.meta_64[57].zero_()

                    # 100% Locked CUDAGraph replays (ZERO CPU math!)
                    max_pull = 2 if core.eeg_fs > 350.0 else 1
                    pulled = 0
                    if args.eeg_source == "serial":
                        scale_in_gpu.fill_(1.0)
                        while pulled < max_pull and raw_byte_q:
                            xe = core.unpack_freeeeg16_payload_gpu(torch.frombuffer(bytearray(raw_byte_q.popleft()), dtype=torch.uint8))[0]
                            shared["eeg_live_rx"] += 1
                            sx_raw.copy_(xe, non_blocking=True)
                            g_wm.replay()
                            pulled += 1
                    elif args.eeg_source == "lsl":
                        scale_in_gpu.fill_(core.uv_scale if lsl_meta["is_int32"] else 1.0)
                        while pulled < max_pull and raw_float_q:
                            host_eeg_np[:] = raw_float_q.popleft()
                            shared["eeg_live_rx"] += 1
                            sx_raw.copy_(host_eeg_pin, non_blocking=True)
                            g_wm.replay()
                            pulled += 1
                    elif args.eeg_source == "sim":
                        sim_acc += (core.eeg_fs * N) / float(args.audio_fs)
                        while sim_acc >= 1.0:
                            sim_acc -= 1.0
                            g_sim.replay()

                    if in_chunk is not None:
                        pedal.host_in_pin.copy_(torch.from_numpy(in_chunk))
                        pedal.static_x_aud.copy_(pedal.host_in_pin, non_blocking=True)
                    g_aud.replay()

                    if vram_bus is not None and (shared["ticks"] & 7) == 0:
                        vram_bus.wm_field_5x5x32x120[1, 3].copy_(pedal.M_agent_64x120.view(32, 2, NUM_PAIRS).mean(dim=1), non_blocking=True)
                        vram_bus.meta_64[0:38].copy_(pedal.static_stats_64[0:38], non_blocking=True)
                        vram_bus.meta_64[38:50].copy_(core.wave_vec_7x2[:6].reshape(12), non_blocking=True)
                        vram_bus.meta_64[50:54].copy_(pedal.static_stats_64[6:10], non_blocking=True)
                        vram_bus.ripple_dag_5x16x16[1].copy_(core.neural_rdm_16x16, non_blocking=True)
                        vram_bus.monty_l23_5x4096[0].copy_(core.eeg_ring_256x16.reshape(4096), non_blocking=True)
                        vram_bus.monty_l23_5x4096[1, 0:1536].copy_(core.band_ring_256x6.reshape(1536), non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 0:56].copy_(core.psd_56_ema, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 56:72].copy_(core.ch_rms_16, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 72:88].copy_(core.sat_mask_16, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 88:152].copy_(pedal.static_stats_64, non_blocking=True)

                    pedal.host_out_pin.copy_(pedal.static_out_stereo, non_blocking=True)
                    want_s = ((shared["ticks"] & 31) == 0)
                    if want_s:
                        pedal.host_stats_pin.copy_(pedal.static_stats_64, non_blocking=True)
                        pedal.host_ch_rms_pin.copy_(pedal.static_ch_rms_16, non_blocking=True)
                    audio_stream.synchronize()

                    out_audio_q.append(pedal.host_out_pin.numpy().copy())
                    if want_s:
                        shared["stats"] = pedal.host_stats_pin.tolist()
                        shared["ch_rms"] = pedal.host_ch_rms_pin.tolist()
                    shared["ticks"] += 1
                    shared["gpu_us"] = 0.90 * shared["gpu_us"] + 0.10 * ((time.perf_counter() - t0) * 1e6)
        finally:
            gc.enable()

    threading.Thread(target=_gpu_worker, daemon=True).start()

    # Pre-fill audio queue before opening PortAudio
    t_w = time.perf_counter()
    while (not need_live_duplex) and len(out_audio_q) < min(6, target_blocks) and (time.perf_counter() - t_w) < 2.0:
        time.sleep(0.002)

    out_carry = np.zeros((N, 2), dtype=np.float32)
    carry_len = 0
    in_ring = np.zeros(N * 4, dtype=np.float32)
    in_len = 0

    def _drain(outdata):
        nonlocal carry_len
        need, filled = outdata.shape[0], 0
        if carry_len > 0:
            take = min(need, carry_len)
            outdata[:take] = out_carry[:take]
            if take < carry_len:
                out_carry[:carry_len - take] = out_carry[take:carry_len]
            carry_len -= take; filled += take
        while filled < need and out_audio_q:
            blk = out_audio_q.popleft()
            shared["drained"] += 1
            take = min(need - filled, blk.shape[0])
            outdata[filled:filled + take] = blk[:take]
            if take < blk.shape[0]:
                rem = blk.shape[0] - take
                out_carry[:rem] = blk[take:]
                carry_len = rem
            filled += take
        if filled < need:
            outdata[filled:] = 0.0
        gpu_wake_evt.set()

    def _blocking_writer_fallback():
        shared["audio_mode"] = "blocking-write"
        print(f"⚡ [AUDIO SELF-HEAL] Switching to direct blocking stream.write() on {out_dev_name}...", flush=True)
        write_buf = np.zeros((N * 4, 2), dtype=np.float32)
        try:
            with sd.OutputStream(samplerate=args.audio_fs, device=out_dev, channels=2, dtype="float32", latency="low") as b_stream:
                while not stop_evt.is_set():
                    cnt = 0
                    while cnt < 4 and out_audio_q:
                        write_buf[cnt * N:(cnt + 1) * N] = out_audio_q.popleft()
                        shared["drained"] += 1
                        cnt += 1
                    gpu_wake_evt.set()
                    if cnt > 0:
                        b_stream.write(write_buf[:cnt * N])
                    else:
                        time.sleep(0.001)
        except Exception as e:
            print(f"⚠️ [AUDIO ERROR]: {e}", flush=True)

    print(
        f"🔊 [AUDIO OUT] {out_dev_name} | PGA={core.gain_pga:.0f}x | Fs={core.eeg_fs:.0f}SPS\n"
        f"🧬 [COHESIVE MULTI-STYLE PSYTRANCE] SimCap={args.sim_capacity*100:.0f}% | Mix={args.eeg_mix*100:.0f}% | Sign-ciPLV={args.sign_ciplv}\n"
        f"   Keys: [z/x] SimCap | [c/v] CFloor | [a] Auto-C | [s] Sign-ciPLV | [[/]] Mix | [,/] Stoch | [0/5/9] Presets | [d] 16-ch uV",
        flush=True,
    )

    old_tty = None
    try:
        import termios, tty
        if sys.stdin.isatty():
            old_tty = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
    except Exception:
        old_tty = None

    def _sync_hw_state_file():
        if not os.path.exists(HW_STATE_FILE): return
        try:
            mt = os.path.getmtime(HW_STATE_FILE)
            if mt != shared["hw_mtime"]:
                shared["hw_mtime"] = mt
                with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                    d = json.load(f)
                g = float(d.get("gain", core.gain_pga))
                sps = float(d.get("sps", core.eeg_fs))
                if abs(g - core.gain_pga) > 0.1:
                    core.set_gain_pga(g)
                    print(f"🔗 [HW SYNC] PGA -> {g:.0f}x", flush=True)
                if abs(sps - core.eeg_fs) > 1.0:
                    core.set_eeg_fs(sps)
                    print(f"🔗 [HW SYNC] SPS -> {sps:.0f} Hz (108-180Hz {'ON' if sps >= 450 else 'OFF'})", flush=True)
        except Exception:
            pass

    def _poll_keys():
        if old_tty is None: return
        while select.select([sys.stdin], [], [], 0.0)[0]:
            ch = sys.stdin.read(1)
            if ch in ("z", "Z"):
                shared["sim_cap"] = max(0.05, shared["sim_cap"] - 0.05)
                pedal.solver.sim_capacity_gpu.fill_(shared["sim_cap"])
            elif ch in ("x", "X"):
                shared["sim_cap"] = min(1.0, shared["sim_cap"] + 0.05)
                pedal.solver.sim_capacity_gpu.fill_(shared["sim_cap"])
            elif ch in ("c", "C"):
                shared["c_floor"] = max(0.4, shared["c_floor"] - 0.25)
                pedal.c_floor_gpu.fill_(shared["c_floor"])
            elif ch in ("v", "V"):
                shared["c_floor"] = min(12.0, shared["c_floor"] + 0.25)
                pedal.c_floor_gpu.fill_(shared["c_floor"])
            elif ch in ("a", "A"):
                shared["auto_c"] = not shared["auto_c"]
                pedal.auto_complexity_gpu.fill_(1.0 if shared["auto_c"] else 0.0)
            elif ch in ("s", "S"):
                shared["sign_m"] = not shared["sign_m"]
                core.set_sign_matrix_mode(shared["sign_m"])
            elif ch in ("[", "-"):
                shared["mix"] = max(0.0, shared["mix"] - 0.05); pedal.eeg_mix_gpu.fill_(shared["mix"])
            elif ch in ("]", "+", "="):
                shared["mix"] = min(1.0, shared["mix"] + 0.05); pedal.eeg_mix_gpu.fill_(shared["mix"])
            elif ch in (",", "<"):
                shared["stoch"] = max(0.0, shared["stoch"] - 0.05); pedal.stochastic_gpu.fill_(shared["stoch"])
            elif ch in (".", ">"):
                shared["stoch"] = min(1.0, shared["stoch"] + 0.05); pedal.stochastic_gpu.fill_(shared["stoch"])
            elif ch == "0":
                shared["mix"] = 0.0; pedal.eeg_mix_gpu.fill_(0.0)
            elif ch == "5":
                shared["mix"] = 0.5; pedal.eeg_mix_gpu.fill_(0.5)
            elif ch == "9":
                shared["mix"] = 1.0; shared["stoch"] = 0.0; pedal.eeg_mix_gpu.fill_(1.0); pedal.stochastic_gpu.fill_(0.0)
            elif ch in ("d", "D"):
                shared["debug_eeg"] = not shared["debug_eeg"]

    last_rx, last_t = 0, time.perf_counter()

    def _print_status():
        nonlocal last_rx, last_t
        _poll_keys(); _sync_hw_state_file()
        now = time.perf_counter()
        eeg_sps = (shared["eeg_live_rx"] - last_rx) / max(0.05, now - last_t)
        last_rx, last_t = shared["eeg_live_rx"], now
        s = shared["stats"]
        src = f"LIVE({eeg_sps:3.0f}SPS@{core.gain_pga:.0f}x)" if (args.eeg_source != "sim" and eeg_sps > 1.0) else ("WAIT_EEG" if args.eeg_source != "sim" else f"SIM({core.eeg_fs:.0f}SPS)")
        print(
            f"[{src}] Mix={s[30]*100:3.0f}% SimCap={s[24]*100:3.0f}% | "
            f"BPM={s[60]:5.1f} Brk={s[61]*100:2.0f}% Pat={int(round(s[62]))} Scale={int(round(s[63]))} | "
            f"R_WM={s[6]:4.2f} Note={s[22]:4.0f}Hz Fc={s[20]:4.0f}Hz | "
            f"{'1BIT' if s[19]>0.5 else 'F32 '} 180Hz={'ON' if s[18]>0.5 else '--'} GPU={shared['gpu_us']:3.0f}us ({shared['audio_mode']})",
            flush=True,
        )
        if shared["debug_eeg"]:
            ch = shared["ch_rms"]
            print("   [16-CH uV] " + " ".join(f"C{i+1:02d}:{ch[i]:5.1f}" for i in range(8)), flush=True)
            print("              " + " ".join(f"C{i+1:02d}:{ch[i]:5.1f}" for i in range(8, 16)), flush=True)

    try:
        if need_live_duplex:
            def cb_dup(indata, outdata, frames, time_info, status):
                nonlocal in_len
                if status: shared["xruns"] += 1
                n_in = indata.shape[0]
                if in_len + n_in <= in_ring.shape[0]:
                    in_ring[in_len:in_len + n_in] = indata[:, 0]; in_len += n_in
                while in_len >= N:
                    in_audio_q.append(in_ring[:N].copy())
                    in_ring[:in_len - N] = in_ring[N:in_len]; in_len -= N
                _drain(outdata)
            with sd.Stream(samplerate=args.audio_fs, device=out_dev, blocksize=args.pa_blocksize, channels=(1, 2), dtype="float32", latency="low", callback=cb_dup):
                while True: time.sleep(0.4); _print_status()
        else:
            def cb_out(outdata, frames, time_info, status):
                if status: shared["xruns"] += 1
                _drain(outdata)
            stream = sd.OutputStream(
                samplerate=args.audio_fs, device=out_dev, blocksize=args.pa_blocksize,
                channels=2, dtype="float32", latency="low", callback=cb_out,
            )
            stream.start()
            time.sleep(0.35)
            if shared["drained"] == 0:
                try:
                    stream.stop(); stream.close()
                except Exception:
                    pass
                threading.Thread(target=_blocking_writer_fallback, daemon=True).start()
            while True:
                time.sleep(0.4); _print_status()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if old_tty is not None:
            try:
                import termios
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
            except Exception:
                pass
        stop_evt.set(); gpu_wake_evt.set()


if __name__ == "__main__":
    main()

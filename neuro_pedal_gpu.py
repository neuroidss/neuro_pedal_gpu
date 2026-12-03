#!/usr/bin/env python3
"""
===================================================================================
neuro_pedal_gpu.py — Stable Runtime Runner, I/O, Triton Compiler & CUDAGraph Host
===================================================================================
"""

from __future__ import annotations
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
from collections import deque
import contextlib
import gc
import threading
import time
import numpy as np
import torch

from neuro_wm_core_universal import CanonicalJEPAWMCore, NUM_CHANNELS, NUM_PAIRS
from neuro_dsp_engine import GPUCoherentNeuroPedal

try:
    from neuro_vram_bus import HardwareVRAMBus
    HAS_VRAM_BUS = True
except ImportError:
    HAS_VRAM_BUS = False


def start_eeg_io_thread(eeg_source, serial_port, baud_rate, raw_byte_queue, raw_float_queue, lsl_meta, stop_evt):
    if eeg_source == "serial":
        import serial
        def _serial_loop():
            buf, ser = bytearray(), None
            while not stop_evt.is_set():
                if ser is None:
                    try:
                        ser = serial.Serial(serial_port, baud_rate, timeout=0.005)
                        print(f"[SERIAL EEG] Connected: {serial_port} @ {baud_rate}", flush=True)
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
        threading.Thread(target=_serial_loop, daemon=True).start()
    elif eeg_source == "lsl":
        from pylsl import StreamInlet, resolve_streams, cf_int32
        def _lsl_loop():
            inlet = None
            while not stop_evt.is_set():
                if inlet is None:
                    streams = [s for s in resolve_streams(wait_time=0.5) if s.channel_count() == NUM_CHANNELS]
                    if streams:
                        inlet = StreamInlet(streams[0], max_buflen=1, max_chunklen=8, recover=True)
                        lsl_meta["is_int32"] = (inlet.info().channel_format() == cf_int32)
                        print(f"[LSL EEG] Connected: {streams[0].name()}", flush=True)
                    else: continue
                chunk, _ = inlet.pull_chunk(timeout=0.005, max_samples=8)
                if chunk:
                    for row in chunk: raw_float_queue.append(row)
        threading.Thread(target=_lsl_loop, daemon=True).start()


def build_compiled_cuda_graphs(
    core: CanonicalJEPAWMCore,
    pedal: GPUCoherentNeuroPedal,
    test_pluck: bool,
    enable_compile: bool,
    stream: torch.cuda.Stream,
):
    static_x_eeg = torch.zeros(NUM_CHANNELS, device=core.device, dtype=torch.float32)

    def _raw_wm_step(x_16):
        core.step_single_gpu(x_16)

    def _raw_sim_wm_step():
        core.step_single_gpu(core.synthesize_eeg_sample_gpu(1)[0])

    def _raw_audio_step():
        if pedal.mode == "accompaniment" and test_pluck:
            pedal.static_x_aud.copy_(pedal.synth_test_guitar_pluck_gpu())
        pedal.process_block_gpu(pedal.static_x_aud, core)
        pedal.pack_telemetry_gpu(core)

    def _capture_triplet(fn_wm, fn_sim, fn_aud):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(6):
                fn_wm(static_x_eeg); fn_sim(); fn_aud()
        stream.synchronize()

        g_wm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_wm, stream=stream), torch.no_grad():
            fn_wm(static_x_eeg)

        g_sim = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sim, stream=stream), torch.no_grad():
            fn_sim()

        g_aud = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_aud, stream=stream), torch.no_grad():
            fn_aud()

        stream.synchronize()
        return g_wm, g_sim, g_aud

    if enable_compile and hasattr(torch, "compile"):
        try:
            print("[GPU COMPILE] Compiling fused Triton/CUDA kernels (torch.compile)...", flush=True)
            c_wm = torch.compile(_raw_wm_step, mode="default")
            c_sim = torch.compile(_raw_sim_wm_step, mode="default")
            c_aud = torch.compile(_raw_audio_step, mode="default")
            g_wm, g_sim_wm, g_audio = _capture_triplet(c_wm, c_sim, c_aud)
            return static_x_eeg, g_wm, g_sim_wm, g_audio, True
        except Exception as e:
            print(f"[GPU COMPILE] Triton+CUDAGraph fallback to pure CUDAGraph ({e})", flush=True)
            torch.cuda.synchronize()

    g_wm, g_sim_wm, g_audio = _capture_triplet(_raw_wm_step, _raw_sim_wm_step, _raw_audio_step)
    return static_x_eeg, g_wm, g_sim_wm, g_audio, False


def run_benchmark(core, pedal, test_pluck, enable_compile, n_iters=500):
    dev = core.device
    x_eeg = core.synthesize_eeg_sample_gpu(1)[0]
    x_aud = pedal.synth_test_guitar_pluck_gpu()
    for _ in range(25):
        core.step_single_gpu(x_eeg); pedal.process_block_gpu(x_aud, core)
    if dev.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters): core.step_single_gpu(x_eeg)
    if dev.type == "cuda": torch.cuda.synchronize()
    wm_us = (time.perf_counter() - t0) * 1e6 / n_iters
    t1 = time.perf_counter()
    for _ in range(n_iters): pedal.process_block_gpu(x_aud, core)
    if dev.type == "cuda": torch.cuda.synchronize()
    aud_us = (time.perf_counter() - t1) * 1e6 / n_iters

    graph_us, comp_flag = None, False
    if dev.type == "cuda":
        s_b = torch.cuda.Stream(device=dev, priority=-1)
        _, _, g_sim_wm, g_audio, comp_flag = build_compiled_cuda_graphs(core, pedal, test_pluck, enable_compile, s_b)
        with torch.cuda.stream(s_b):
            for _ in range(20): g_sim_wm.replay(); g_audio.replay()
        s_b.synchronize()
        tg0 = time.perf_counter()
        with torch.cuda.stream(s_b):
            for _ in range(n_iters): g_sim_wm.replay(); g_audio.replay()
        s_b.synchronize()
        graph_us = (time.perf_counter() - tg0) * 1e6 / n_iters

    block_ms = (pedal.block_size / float(pedal.audio_fs)) * 1000.0
    print("=" * 88)
    print(f"[GPU BENCHMARK] Device={dev} | Mode={pedal.mode}({pedal.style}, assist={pedal.style_assist}) | Q15={core.fpga_sim_q15} | Triton={comp_flag}")
    print(f"   1) 23,040-D 6-Band WM Pattern Core (Eager):  {wm_us:6.1f} us")
    print(f"   2) 32-Step x 120-Dipole Audio DSP (Eager):   {aud_us:6.1f} us")
    if graph_us is not None:
        print(f"   => CUDAGRAPH TOTAL:                          {graph_us:6.1f} us ({graph_us/1000.0:.3f} ms -> {(block_ms*1000.0)/max(1.0, graph_us):.1f}x faster than real-time!)")
    print("=" * 88, flush=True)


def main():
    parser = argparse.ArgumentParser(description="23,040-D Pattern-Driven Brain-Clocked NeuroPedal")
    parser.add_argument("--mode", type=str, default="psytrance", choices=["psytrance", "generator", "accompaniment"])
    parser.add_argument("--style", type=str, default="forest", choices=["psytrance", "forest", "goa", "techno", "breakbeat", "idm", "freeform"])
    parser.add_argument("--style-assist", type=float, default=0.55)
    parser.add_argument("--eeg-source", type=str, default="sim", choices=["sim", "serial", "lsl"])
    parser.add_argument("--serial-port", type=str, default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--eeg-fs", type=float, default=250.0)
    parser.add_argument("--gain", type=float, default=32.0)
    parser.add_argument("--region", type=str, default="FCz", choices=["Oz", "Pz", "Cz", "FCz", "F3", "F4", "AFz", "Fpz"])
    parser.add_argument("--audio-fs", type=int, default=48000)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--queue-blocks", type=int, default=3)
    parser.add_argument("--wet", type=float, default=0.74)
    parser.add_argument("--min-gate", type=float, default=0.15)
    parser.add_argument("--compile", action="store_true", default=False)
    parser.add_argument("--test-pluck", action="store_true", default=False)
    parser.add_argument("--fpga-sim", action="store_true", default=False)
    parser.add_argument("--publish-vram-bus", action="store_true", default=False)
    parser.add_argument("--export-onnx", type=str, default="")
    parser.add_argument("--bench", action="store_true", default=False)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core = CanonicalJEPAWMCore(
        eeg_fs=args.eeg_fs, gain_pga=args.gain, region=args.region, fpga_sim_q15=args.fpga_sim, device=device
    )
    pedal = GPUCoherentNeuroPedal(
        audio_fs=args.audio_fs, block_size=args.block_size, mode=args.mode,
        style=args.style, style_assist=args.style_assist,
        wet_mix=args.wet, min_gate=args.min_gate, fpga_sim_q15=args.fpga_sim, device=device
    )

    if args.export_onnx:
        core.export_npu_step_onnx(args.export_onnx)

    run_benchmark(core, pedal, args.test_pluck, args.compile)
    if args.bench:
        return

    import sounddevice as sd

    vram_bus = None
    if args.publish_vram_bus and HAS_VRAM_BUS:
        vram_bus = HardwareVRAMBus()
        vram_bus.allocate_and_publish_vram_handle()

    raw_byte_q, raw_float_q = deque(maxlen=64), deque(maxlen=64)
    lsl_meta = {"is_int32": False}
    stop_evt = threading.Event()
    start_eeg_io_thread(args.eeg_source, args.serial_port, args.baud, raw_byte_q, raw_float_q, lsl_meta, stop_evt)

    N = pedal.block_size
    target_blocks = max(2, int(args.queue_blocks))
    need_live_duplex = (args.mode == "accompaniment") and (not args.test_pluck)

    in_audio_q, out_audio_q = deque(maxlen=target_blocks + 4), deque(maxlen=target_blocks + 4)
    gpu_wake_evt = threading.Event()
    shared = {"ticks": 0, "xruns": 0, "empty_reads": 0, "gpu_us": 0.0, "stats": [0.0] * 10, "compiled": False}

    use_pin = (device.type == "cuda")
    host_eeg_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=use_pin)
    host_eeg_np = host_eeg_pin.numpy()

    def _gpu_worker_loop():
        audio_stream = torch.cuda.Stream(device=device, priority=-1) if use_pin else None
        use_graph = use_pin
        if use_graph:
            static_x_eeg, g_wm, g_sim_wm, g_audio, comp_ok = build_compiled_cuda_graphs(
                core, pedal, args.test_pluck, args.compile, audio_stream
            )
            shared["compiled"] = comp_ok
        else:
            static_x_eeg = g_wm = g_sim_wm = g_audio = None

        sim_accum = 0.0
        sim_step_ratio = (args.eeg_fs * N) / float(args.audio_fs)
        ctx_mgr = (lambda: torch.cuda.stream(audio_stream)) if audio_stream is not None else contextlib.nullcontext

        gc.disable()
        try:
            while not stop_evt.is_set():
                if need_live_duplex:
                    if not in_audio_q:
                        gpu_wake_evt.wait(timeout=0.005); gpu_wake_evt.clear(); continue
                    in_chunk = in_audio_q.popleft()
                else:
                    if len(out_audio_q) >= target_blocks:
                        gpu_wake_evt.wait(timeout=0.005); gpu_wake_evt.clear(); continue
                    in_chunk = None

                t_g0 = time.perf_counter()
                with ctx_mgr(), torch.no_grad():
                    # Process at most 1 LSL/Serial sample per 1.33 ms audio block (750 Hz > 250 Hz!)
                    # so BLE packet bursts drain smoothly over 3-4 audio blocks instead of jumping at once!
                    if args.eeg_source == "serial" and raw_byte_q:
                        raw_u8 = torch.frombuffer(bytearray(raw_byte_q.popleft()), dtype=torch.uint8)
                        x_eeg = core.unpack_freeeeg16_payload_gpu(raw_u8)[0]
                        if use_graph: static_x_eeg.copy_(x_eeg, non_blocking=True); g_wm.replay()
                        else: core.step_single_gpu(x_eeg)
                    elif args.eeg_source == "lsl" and raw_float_q:
                        host_eeg_np[:] = raw_float_q.popleft()
                        if lsl_meta["is_int32"]:
                            np.multiply(host_eeg_np, core.uv_scale, out=host_eeg_np)
                        if use_graph: static_x_eeg.copy_(host_eeg_pin, non_blocking=True); g_wm.replay()
                        else: core.step_single_gpu(host_eeg_pin.to(device))
                    elif args.eeg_source == "sim":
                        sim_accum += sim_step_ratio
                        if sim_accum >= 1.0:
                            sim_accum -= 1.0
                            if use_graph: g_sim_wm.replay()
                            else: core.step_single_gpu(core.synthesize_eeg_sample_gpu(1)[0])

                    if in_chunk is not None:
                        pedal.host_in_pin.copy_(torch.from_numpy(in_chunk))
                        pedal.static_x_aud.copy_(pedal.host_in_pin, non_blocking=True)

                    if use_graph:
                        g_audio.replay()
                    else:
                        if args.mode == "accompaniment" and args.test_pluck:
                            pedal.static_x_aud.copy_(pedal.synth_test_guitar_pluck_gpu())
                        pedal.process_block_gpu(pedal.static_x_aud, core)
                        pedal.pack_telemetry_gpu(core)

                    if vram_bus is not None and (shared["ticks"] & 7) == 0:
                        vram_bus.wm_field_5x5x32x120[1, 3].copy_(core.M_word_GxLx120.reshape(32, NUM_PAIRS), non_blocking=True)

                    pedal.host_out_pin.copy_(pedal.static_out_stereo, non_blocking=True)
                    want_stats = ((shared["ticks"] & 255) == 0)
                    if want_stats:
                        pedal.host_stats_pin.copy_(pedal.static_stats_10, non_blocking=True)

                    if audio_stream is not None:
                        audio_stream.synchronize()

                    out_audio_q.append(pedal.host_out_pin.numpy().copy())
                    if want_stats:
                        shared["stats"] = pedal.host_stats_pin.tolist()
                    shared["ticks"] += 1
                    shared["gpu_us"] = 0.90 * shared["gpu_us"] + 0.10 * ((time.perf_counter() - t_g0) * 1e6)
        finally:
            gc.enable()

    threading.Thread(target=_gpu_worker_loop, daemon=True).start()

    t_wait = time.perf_counter()
    while (not need_live_duplex) and len(out_audio_q) < target_blocks and (time.perf_counter() - t_wait) < 15.0:
        time.sleep(0.01)

    out_carry, in_carry = np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    def _drain_stereo_to(outdata: np.ndarray):
        nonlocal out_carry
        need, filled = outdata.shape[0], 0
        if out_carry.shape[0] > 0:
            take = min(need, out_carry.shape[0])
            outdata[:take] = out_carry[:take]; out_carry = out_carry[take:]; filled += take
        while filled < need and out_audio_q:
            blk = out_audio_q.popleft()
            take = min(need - filled, blk.shape[0])
            outdata[filled : filled + take] = blk[:take]
            if take < blk.shape[0]: out_carry = blk[take:]
            filled += take
        if filled < need:
            outdata[filled:] = 0.0; shared["empty_reads"] += 1
        gpu_wake_evt.set()

    print(
        f"[23,040-D PATTERN NEUROPEDAL] Mode={args.mode} | Style={args.style}(assist={args.style_assist}) | "
        f"Region={args.region} | EEG={args.eeg_source} | Block={N} | Triton={shared['compiled']} | Ctrl+C to stop",
        flush=True,
    )

    def _print_status():
        s = shared["stats"]
        bpm = s[2] * 60.0
        print(
            f"R_dl={s[0]:.2f}({s[2]:.2f}Hz/{bpm:5.1f}BPM) R_th={s[1]:.2f}({s[3]:.2f}Hz) Gate={s[4]:.2f} | "
            f"RMS={s[5]:5.1f}uV | Chord={s[6]:.2f} Sag={s[7]:.2f} Temp={s[8]:+.2f} | "
            f"Root={s[9]:4.1f}Hz | GPU={shared['gpu_us']:4.0f}us xruns={shared['xruns']} empty={shared['empty_reads']}",
            flush=True,
        )

    try:
        if need_live_duplex:
            def cb_duplex(indata, outdata, frames, time_info, status):
                nonlocal in_carry
                if status: shared["xruns"] += 1
                in_carry = np.concatenate((in_carry, indata[:, 0]))
                while in_carry.shape[0] >= N:
                    in_audio_q.append(in_carry[:N].copy()); in_carry = in_carry[N:]
                _drain_stereo_to(outdata)

            with sd.Stream(samplerate=args.audio_fs, blocksize=N, channels=(1, 2), dtype="float32", latency="low", callback=cb_duplex):
                while True: time.sleep(0.5); _print_status()
        else:
            def cb_out(outdata, frames, time_info, status):
                if status: shared["xruns"] += 1
                _drain_stereo_to(outdata)

            with sd.OutputStream(samplerate=args.audio_fs, blocksize=N, channels=2, dtype="float32", latency="low", callback=cb_out):
                while True: time.sleep(0.5); _print_status()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        stop_evt.set(); gpu_wake_evt.set()


if __name__ == "__main__":
    main()

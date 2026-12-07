#!/usr/bin/env python3
"""Zero-Reduction 23,040-D Pure-Phase & Feigenbaum 4.6692 Host + Zero-Copy GUI Control."""

from __future__ import annotations
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
from collections import deque
import contextlib
import gc
import json
import select
import sys
import threading
import time
import numpy as np
import torch

from neuro_wm_core_universal import CanonicalJEPAWMCore, NUM_CHANNELS, NUM_PAIRS, REGION_CLASS_NAMES
from neuro_dsp_engine import GPUCoherentNeuroPedal, NUM_TELEMETRY

try:
    from neuro_vram_bus import HardwareVRAMBus
    HAS_VRAM_BUS = True
except ImportError:
    HAS_VRAM_BUS = False

HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"


def select_audio_output_device(sd, requested_dev: str | None) -> tuple[int | str | None, str]:
    devs = sd.query_devices()
    if requested_dev is not None and requested_dev != "":
        if requested_dev.isdigit():
            idx = int(requested_dev)
            return idx, devs[idx]["name"]
        return requested_dev, requested_dev

    for pref in ("pipewire", "pulse", "default"):
        for idx, d in enumerate(devs):
            if d.get("max_output_channels", 0) >= 2 and pref in d.get("name", "").lower():
                return idx, f"#{idx} {d['name']}"

    try:
        def_out = sd.default.device[1]
        if def_out is not None and def_out >= 0 and devs[def_out].get("max_output_channels", 0) >= 2:
            return def_out, f"#{def_out} {devs[def_out]['name']}"
    except Exception:
        pass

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
                    if not data:
                        continue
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
            while not stop_evt.is_set():
                if inlet is None:
                    st = [s for s in resolve_streams(wait_time=0.5) if s.channel_count() == NUM_CHANNELS]
                    if st:
                        inlet = StreamInlet(st[0], max_buflen=1, max_chunklen=8, recover=True)
                        lsl_meta["is_int32"] = (inlet.info().channel_format() == cf_int32)
                        lsl_meta["connected"] = True
                        print(f"[LSL] Connected: {st[0].name()}", flush=True)
                    else:
                        continue
                chunk, _ = inlet.pull_chunk(timeout=0.005, max_samples=8)
                if chunk:
                    lsl_meta["rx_samples"] += len(chunk)
                    for row in chunk:
                        raw_float_queue.append(row)
        threading.Thread(target=_loop, daemon=True).start()


def build_compiled_cuda_graphs(core, pedal, test_pluck, enable_compile, stream):
    sx = torch.zeros(NUM_CHANNELS, device=core.device, dtype=torch.float32)
    sv = torch.zeros((), device=core.device, dtype=torch.float32)

    def _wm(x16):
        core.step_single_gpu(x16, ping_trigger=pedal.ping_pulse_gpu, aud_tag=pedal.audio_onset_gpu, vis_tag=sv)

    def _sim():
        core.step_single_gpu(core.synthesize_eeg_sample_gpu(1)[0], ping_trigger=pedal.ping_pulse_gpu, aud_tag=pedal.audio_onset_gpu, vis_tag=sv)

    def _aud():
        if pedal.mode == "accompaniment" and test_pluck:
            pedal.static_x_aud.copy_(pedal.synth_test_guitar_pluck_gpu())
        pedal.process_block_gpu(pedal.static_x_aud, core)
        pedal.pack_telemetry_gpu(core)

    def _cap(f1, f2, f3):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(6):
                f1(sx); f2(); f3()
        stream.synchronize()
        g1, g2, g3 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, stream=stream), torch.no_grad():
            f1(sx)
        with torch.cuda.graph(g2, stream=stream), torch.no_grad():
            f2()
        with torch.cuda.graph(g3, stream=stream), torch.no_grad():
            f3()
        stream.synchronize()
        return g1, g2, g3

    if enable_compile and hasattr(torch, "compile"):
        try:
            g1, g2, g3 = _cap(torch.compile(_wm), torch.compile(_sim), torch.compile(_aud))
            return sx, sv, g1, g2, g3, True
        except Exception as e:
            print(f"[GPU COMPILE] Fallback to CUDAGraph ({e})", flush=True)
            torch.cuda.synchronize()
    g1, g2, g3 = _cap(_wm, _sim, _aud)
    return sx, sv, g1, g2, g3, False


def main():
    p = argparse.ArgumentParser(description="Zero-Reduction 23,040-D Pure-Phase & Feigenbaum 4.6692 Synth")
    p.add_argument("--mode", type=str, default="psytrance", choices=["psytrance", "generator", "accompaniment"])
    p.add_argument("--style", type=str, default="forest")
    p.add_argument("--eeg-mix", type=float, default=0.0)
    p.add_argument("--stochastic", type=float, default=0.50)
    p.add_argument("--complexity", type=float, default=0.35, help="Feigenbaum 4.6692 Fractal Complexity Phi in [0.0..1.0]")
    p.add_argument("--emu-bpm", type=float, default=138.0)
    p.add_argument("--eeg-source", type=str, default="sim", choices=["sim", "serial", "lsl"])
    p.add_argument("--serial-port", type=str, default="/dev/ttyACM0")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--eeg-fs", type=float, default=250.0)
    p.add_argument("--mains-hz", type=float, default=50.0)
    p.add_argument("--gain", type=float, default=32.0)
    p.add_argument("--region", type=str, default="FCz", choices=["Oz", "Pz", "Cz", "FCz", "F3", "F4", "AFz", "Fpz"])
    p.add_argument("--audio-fs", type=int, default=48000)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--pa-blocksize", type=int, default=256)
    p.add_argument("--queue-blocks", type=int, default=16)
    p.add_argument("--audio-device", type=str, default=None)
    p.add_argument("--list-devices", action="store_true", default=False)
    p.add_argument("--wet", type=float, default=0.78)
    p.add_argument("--min-gate", type=float, default=0.15)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--debug-eeg", action="store_true", default=False)
    p.add_argument("--test-pluck", action="store_true", default=False)
    p.add_argument("--fpga-sim", action="store_true", default=False)
    p.add_argument("--publish-vram-bus", action="store_true", default=False)
    p.add_argument("--export-onnx", type=str, default="")
    args = p.parse_args()

    import sounddevice as sd
    if args.list_devices:
        print(sd.query_devices())
        return

    out_dev, out_dev_name = select_audio_output_device(sd, args.audio_device)

    init_gain = float(args.gain)
    if os.path.exists(HW_STATE_FILE):
        try:
            with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                hw_s = json.load(f)
            if time.time() - float(hw_s.get("ts", 0)) < 3600:
                init_gain = float(hw_s.get("gain", init_gain))
                print(f"🔗 [HW SYNC] Synced PGA Gain={init_gain:.0f}x from {HW_STATE_FILE}", flush=True)
        except Exception:
            pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core = CanonicalJEPAWMCore(
        eeg_fs=args.eeg_fs, gain_pga=init_gain, region=args.region,
        fpga_sim_q15=args.fpga_sim, mains_hz=args.mains_hz, device=device,
    )
    pedal = GPUCoherentNeuroPedal(
        audio_fs=args.audio_fs, block_size=args.block_size, mode=args.mode, style=args.style,
        eeg_mix=args.eeg_mix, stochastic=args.stochastic, complexity=args.complexity, emu_bpm=args.emu_bpm,
        wet_mix=args.wet, min_gate=args.min_gate, fpga_sim_q15=args.fpga_sim, device=device,
    )

    vram_bus = HardwareVRAMBus() if (args.publish_vram_bus and HAS_VRAM_BUS) else None
    if vram_bus is not None:
        vram_bus.allocate_and_publish_vram_handle()
        vram_bus.meta_64[57].zero_()
        vram_bus.meta_64[58].fill_(float(args.eeg_mix))
        vram_bus.meta_64[59].fill_(float(args.stochastic))
        vram_bus.meta_64[60].fill_(float(args.wet))
        vram_bus.meta_64[61].fill_(float(init_gain))
        vram_bus.meta_64[63].fill_(float(args.complexity))

    raw_byte_q, raw_float_q = deque(maxlen=64), deque(maxlen=64)
    lsl_meta = {"is_int32": False, "connected": False, "rx_samples": 0}
    stop_evt = threading.Event()
    start_eeg_io_thread(args.eeg_source, args.serial_port, args.baud, raw_byte_q, raw_float_q, lsl_meta, stop_evt)

    N = pedal.block_size
    target_blocks = max(8, int(args.queue_blocks))
    need_live_duplex = (args.mode == "accompaniment") and (not args.test_pluck)
    in_audio_q, out_audio_q = deque(maxlen=target_blocks + 16), deque(maxlen=target_blocks + 16)
    gpu_wake_evt = threading.Event()
    shared = {
        "ticks": 0, "drained": 0, "xruns": 0, "gpu_us": 0.0,
        "stats": [0.0] * NUM_TELEMETRY,
        "ch_rms": [0.0] * NUM_CHANNELS,
        "mix": float(args.eeg_mix), "stoch": float(args.stochastic),
        "comp": float(args.complexity),
        "mastery": float(args.eeg_mix), "debug_eeg": bool(args.debug_eeg),
        "audio_mode": "callback", "eeg_live_rx": 0, "hw_mtime": 0.0,
    }

    use_pin = (device.type == "cuda")
    host_eeg_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=use_pin)
    host_eeg_np = host_eeg_pin.numpy()

    def _gpu_worker():
        audio_stream = torch.cuda.Stream(device=device, priority=-1) if use_pin else None
        if use_pin:
            sx, sv, g_wm, g_sim, g_aud, _ = build_compiled_cuda_graphs(core, pedal, args.test_pluck, args.compile, audio_stream)
        else:
            sx = g_wm = g_sim = g_aud = None
            sv = torch.zeros((), device=device)
        sim_acc, sim_ratio = 0.0, (args.eeg_fs * N) / float(args.audio_fs)
        ctx = (lambda: torch.cuda.stream(audio_stream)) if audio_stream else contextlib.nullcontext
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
                with ctx(), torch.no_grad():
                    if vram_bus is not None:
                        sv.copy_(vram_bus.meta_64[62], non_blocking=True)
                        if (shared["ticks"] & 15) == 0:
                            ctrl_flag = float(vram_bus.meta_64[57].item())
                            if ctrl_flag > 0.5:
                                pedal.eeg_mix_gpu.copy_(vram_bus.meta_64[58].clamp(0.0, 1.0), non_blocking=True)
                                pedal.stochastic_gpu.copy_(vram_bus.meta_64[59].clamp(0.0, 1.0), non_blocking=True)
                                pedal.wet_mix = float(vram_bus.meta_64[60].clamp(0.0, 1.0).item())
                                c_val = vram_bus.meta_64[63].clamp(0.0, 1.0)
                                pedal.complexity_gpu.copy_(c_val, non_blocking=True)
                                pedal.emulator.complexity_gpu.copy_(c_val, non_blocking=True)
                                shared["mix"] = float(vram_bus.meta_64[58].item())
                                shared["stoch"] = float(vram_bus.meta_64[59].item())
                                shared["comp"] = float(c_val.item())
                                shared["mastery"] = shared["mix"]
                                vram_bus.meta_64[57].zero_()

                    if args.eeg_source == "serial" and raw_byte_q:
                        xe = core.unpack_freeeeg16_payload_gpu(torch.frombuffer(bytearray(raw_byte_q.popleft()), dtype=torch.uint8))[0]
                        shared["eeg_live_rx"] += 1
                        if use_pin:
                            sx.copy_(xe, non_blocking=True); g_wm.replay()
                        else:
                            core.step_single_gpu(xe, ping_trigger=pedal.ping_pulse_gpu, aud_tag=pedal.audio_onset_gpu, vis_tag=sv)
                    elif args.eeg_source == "lsl" and raw_float_q:
                        host_eeg_np[:] = raw_float_q.popleft()
                        shared["eeg_live_rx"] += 1
                        if lsl_meta["is_int32"]:
                            np.multiply(host_eeg_np, core.uv_scale, out=host_eeg_np)
                        if use_pin:
                            sx.copy_(host_eeg_pin, non_blocking=True); g_wm.replay()
                        else:
                            core.step_single_gpu(host_eeg_pin.to(device), ping_trigger=pedal.ping_pulse_gpu, aud_tag=pedal.audio_onset_gpu, vis_tag=sv)
                    elif args.eeg_source == "sim":
                        sim_acc += sim_ratio
                        if sim_acc >= 1.0:
                            sim_acc -= 1.0
                            if use_pin:
                                g_sim.replay()
                            else:
                                core.step_single_gpu(core.synthesize_eeg_sample_gpu(1)[0], ping_trigger=pedal.ping_pulse_gpu, aud_tag=pedal.audio_onset_gpu, vis_tag=sv)

                    if in_chunk is not None:
                        pedal.host_in_pin.copy_(torch.from_numpy(in_chunk))
                        pedal.static_x_aud.copy_(pedal.host_in_pin, non_blocking=True)
                    if use_pin:
                        g_aud.replay()
                    else:
                        if args.mode == "accompaniment" and args.test_pluck:
                            pedal.static_x_aud.copy_(pedal.synth_test_guitar_pluck_gpu())
                        pedal.process_block_gpu(pedal.static_x_aud, core)
                        pedal.pack_telemetry_gpu(core)

                    if vram_bus is not None and (shared["ticks"] & 7) == 0:
                        vram_bus.wm_field_5x5x32x120[1, 3].copy_(pedal.mix_word_4x8x120.reshape(32, NUM_PAIRS), non_blocking=True)
                        vram_bus.meta_64[0:38].copy_(pedal.static_stats_64[0:38], non_blocking=True)
                        vram_bus.meta_64[38:50].copy_(core.wave_vec_6x2.reshape(12), non_blocking=True)
                        vram_bus.meta_64[50:54].copy_(core.slot_route_4, non_blocking=True)
                        vram_bus.meta_64[54:57].copy_(pedal.static_stats_64[38:41], non_blocking=True)
                        vram_bus.ripple_dag_5x16x16[1].copy_(core.neural_rdm_16x16, non_blocking=True)
                        vram_bus.monty_l23_5x4096[0].copy_(core.eeg_ring_256x16.reshape(4096), non_blocking=True)
                        vram_bus.monty_l23_5x4096[1, 0:1536].copy_(core.band_ring_256x6.reshape(1536), non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 0:48].copy_(core.psd_48_ema, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 48:64].copy_(core.ch_rms_16, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 64:80].copy_(core.sat_mask_16, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 80:95].copy_(pedal.last_g_now_15, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 95:159].copy_(pedal.static_stats_64, non_blocking=True)

                    pedal.host_out_pin.copy_(pedal.static_out_stereo, non_blocking=True)
                    want_s = ((shared["ticks"] & 31) == 0)
                    if want_s:
                        pedal.host_stats_pin.copy_(pedal.static_stats_64, non_blocking=True)
                        pedal.host_ch_rms_pin.copy_(pedal.static_ch_rms_16, non_blocking=True)
                    if audio_stream:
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
    t_w = time.perf_counter()
    while (not need_live_duplex) and len(out_audio_q) < target_blocks and (time.perf_counter() - t_w) < 15.0:
        time.sleep(0.01)

    out_carry, in_carry = np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    def _drain(outdata):
        nonlocal out_carry
        need, filled = outdata.shape[0], 0
        if out_carry.shape[0] > 0:
            take = min(need, out_carry.shape[0])
            outdata[:take] = out_carry[:take]; out_carry = out_carry[take:]; filled += take
        while filled < need and out_audio_q:
            blk = out_audio_q.popleft()
            shared["drained"] += 1
            take = min(need - filled, blk.shape[0])
            outdata[filled:filled + take] = blk[:take]
            if take < blk.shape[0]:
                out_carry = blk[take:]
            filled += take
        if filled < need:
            outdata[filled:] = 0.0
        gpu_wake_evt.set()

    def _blocking_writer_fallback():
        shared["audio_mode"] = "blocking-write"
        print(f"⚡ [AUDIO SELF-HEAL] Switching to direct blocking stream.write() on {out_dev_name}...", flush=True)
        try:
            with sd.OutputStream(samplerate=args.audio_fs, device=out_dev, channels=2, dtype="float32", latency="high") as b_stream:
                while not stop_evt.is_set():
                    if out_audio_q:
                        blk = out_audio_q.popleft()
                        shared["drained"] += 1
                        gpu_wake_evt.set()
                        b_stream.write(np.ascontiguousarray(blk))
                    else:
                        gpu_wake_evt.set()
                        time.sleep(0.001)
        except Exception as e:
            print(f"⚠️ [AUDIO ERROR]: {e}", flush=True)

    print(
        f"🔊 [AUDIO OUT] Device: {out_dev_name} | PGA={core.gain_pga:.0f}x | Notch={args.mains_hz:.0f}Hz\n"
        f"🌀 [PURE-PHASE FEIGENBAUM 4.6692] SimWM<->Brain={args.eeg_mix*100:.0f}% | Stoch={args.stochastic:.2f} | Fractal Φ={args.complexity*100:.0f}%\n"
        f"   Hotkeys: [z/x] Sim<->Brain | [c/v] Fractal 4.669 Φ | [[/]] Mix | [,/] Stoch | [0/5/9] Presets | [d] 16-ch uV",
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
        if not os.path.exists(HW_STATE_FILE):
            return
        try:
            mt = os.path.getmtime(HW_STATE_FILE)
            if mt != shared["hw_mtime"]:
                shared["hw_mtime"] = mt
                with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                    d = json.load(f)
                g = float(d.get("gain", core.gain_pga))
                if abs(g - core.gain_pga) > 0.1:
                    core.set_gain_pga(g)
                    if vram_bus is not None:
                        vram_bus.meta_64[61].fill_(g)
                    print(f"🔗 [HW AUTO-SYNC] Updated core PGA Gain -> {g:.0f}x (uv_scale synced!)", flush=True)
        except Exception:
            pass

    def _poll_keys():
        if old_tty is None:
            return
        while select.select([sys.stdin], [], [], 0.0)[0]:
            ch = sys.stdin.read(1)
            if ch in ("z", "Z"):
                shared["mastery"] = max(0.0, shared["mastery"] - 0.05)
                shared["mix"], shared["stoch"] = pedal.set_mastery_slider(shared["mastery"])
            elif ch in ("x", "X"):
                shared["mastery"] = min(1.0, shared["mastery"] + 0.05)
                shared["mix"], shared["stoch"] = pedal.set_mastery_slider(shared["mastery"])
            elif ch in ("c", "C"):
                shared["comp"] = pedal.set_complexity(shared["comp"] - 0.05)
            elif ch in ("v", "V"):
                shared["comp"] = pedal.set_complexity(shared["comp"] + 0.05)
            elif ch in ("[", "-"):
                shared["mix"] = pedal.set_eeg_mix(shared["mix"] - 0.05); shared["mastery"] = shared["mix"]
            elif ch in ("]", "+", "="):
                shared["mix"] = pedal.set_eeg_mix(shared["mix"] + 0.05); shared["mastery"] = shared["mix"]
            elif ch in (",", "<"):
                shared["stoch"] = pedal.set_stochastic(shared["stoch"] - 0.05)
            elif ch in (".", ">"):
                shared["stoch"] = pedal.set_stochastic(shared["stoch"] + 0.05)
            elif ch == "0":
                shared["mastery"] = 0.0; shared["mix"], shared["stoch"] = pedal.set_mastery_slider(0.0)
            elif ch == "5":
                shared["mastery"] = 0.5; shared["mix"] = pedal.set_eeg_mix(0.5); shared["stoch"] = pedal.set_stochastic(0.25)
            elif ch == "9":
                shared["mastery"] = 1.0; shared["mix"], shared["stoch"] = pedal.set_mastery_slider(1.0)
            elif ch in ("d", "D"):
                shared["debug_eeg"] = not shared["debug_eeg"]

    last_ticks, last_rx, last_t = 0, 0, time.perf_counter()

    def _print_status():
        nonlocal last_ticks, last_rx, last_t
        _poll_keys()
        _sync_hw_state_file()
        now = time.perf_counter()
        dt = max(0.05, now - last_t)
        eeg_sps = (shared["eeg_live_rx"] - last_rx) / dt
        last_ticks, last_rx, last_t = shared["ticks"], shared["eeg_live_rx"], now
        s = shared["stats"]
        probs = s[32:38]
        order = sorted(range(6), key=lambda k: probs[k], reverse=True)
        r1 = f"{REGION_CLASS_NAMES[order[0]]}({probs[order[0]]*100:2.0f}%)"
        src_tag = f"LIVE({eeg_sps:3.0f}SPS@{core.gain_pga:.0f}x)" if (args.eeg_source != "sim" and eeg_sps > 1.0) else (
            "WAIT_EEG(0SPS!)" if args.eeg_source != "sim" else "SIM_EEG"
        )
        print(
            f"[{src_tag}] Sim<->Brain={s[38]*100:3.0f}% Stoch={s[40]:.2f} Φ={s[62]*100:3.0f}% | "
            f"EEG: Δ={s[2]:.2f}Hz(R={s[0]:.2f}) θ={s[3]:.2f}Hz(R={s[1]:.2f}) θ/Δ={s[63]:.2f}x | "
            f"Synth={max(0.5, s[41])*60:5.1f}BPM Fc={s[57]:4.0f}Hz Note={s[59]:4.0f}Hz(acc={s[60]:.2f}) | GPU={shared['gpu_us']:3.0f}us\n"
            f"   [HW/WM] RMS={s[43]:5.1f}->{s[5]:5.1f}uV 50Hz={s[42]*100:2.0f}% Sat={int(s[23])}/16 | "
            f"1/f={s[10]:.2f} LGA={s[14]:3.0f}° FitR={s[16]:.2f} WM_SNR={s[56]:4.1f} D_eff={s[39]:4.1f} REG={r1}",
            flush=True,
        )
        if shared["debug_eeg"]:
            ch = shared["ch_rms"]
            line1 = " ".join(f"C{i+1:02d}:{ch[i]:5.1f}" for i in range(8))
            line2 = " ".join(f"C{i+1:02d}:{ch[i]:5.1f}" for i in range(8, 16))
            print(f"   [16-CH uV] {line1}\n              {line2}", flush=True)

    try:
        if need_live_duplex:
            def cb_dup(indata, outdata, frames, time_info, status):
                nonlocal in_carry
                if status:
                    shared["xruns"] += 1
                in_carry = np.concatenate((in_carry, indata[:, 0]))
                while in_carry.shape[0] >= N:
                    in_audio_q.append(in_carry[:N].copy()); in_carry = in_carry[N:]
                _drain(outdata)
            with sd.Stream(samplerate=args.audio_fs, device=out_dev, blocksize=args.pa_blocksize, channels=(1, 2), dtype="float32", latency="low", callback=cb_dup):
                while True:
                    time.sleep(0.4); _print_status()
        else:
            def cb_out(outdata, frames, time_info, status):
                if status:
                    shared["xruns"] += 1
                _drain(outdata)
            stream = sd.OutputStream(
                samplerate=args.audio_fs, device=out_dev, blocksize=args.pa_blocksize,
                channels=2, dtype="float32", latency="low", callback=cb_out,
            )
            stream.start()
            time.sleep(0.25)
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

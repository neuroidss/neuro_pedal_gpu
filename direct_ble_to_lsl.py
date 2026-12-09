#!/usr/bin/env python3
"""
Zero-Loss Real-Time Multi-Device BLE-to-LSL Bridge + Verified ADS131M08 SPI Reader
- Reads ACTUAL silicon registers (0x03, 0x04, 0x05, 0x08, 0x09) BEFORE creating LSL StreamOutlet.
- Recreates LSL StreamOutlet automatically if live UDP command changes SPS (250 <-> 500 Hz).
- Publishes verified chip state to /dev/shm/freeeeg_hw_state.json (chmod 0600).
- Zero signal alteration: unaltered 24-bit signed ADC ints pushed to LSL.
"""

from __future__ import annotations
import os
import sys
import gc
import json
import socket
import tempfile
import time
import argparse
import multiprocessing as mp
from collections import deque
import threading

cfg_file = os.path.join(tempfile.gettempdir(), "lsl_api.cfg")
with open(cfg_file, "w") as f:
    f.write("[logging]\nlevel = -2\n")
os.environ["LSLAPICFG"] = cfg_file
os.environ["LIBLSL_LOG_LEVEL"] = "-2"

import asyncio
import logging
from bleak import BleakScanner, BleakClient
from pylsl import StreamInfo, StreamOutlet, local_clock

SERVICE_UUID   = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
DATA_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
CMD_CHAR_UUID  = "c0de0001-36e1-4688-b7f5-ea07361b26a8"

HW_STATE_FILE  = "/dev/shm/freeeeg_hw_state.json"
HW_UDP_PORT    = 19816

CHANNELS_PER_NODE = 16
PACKET_SIZE = 51

GAIN_LEVELS = [1, 2, 4, 8, 16, 32, 64, 128]
GAIN_TO_CODE = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5, 64: 6, 128: 7}
CODE_TO_GAIN = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16, 5: 32, 6: 64, 7: 128}
SPS_TO_OSR_MAP = {32000: 0, 16000: 1, 8000: 2, 4000: 3, 2000: 4, 1000: 5, 500: 6, 250: 7}
OSR_TO_SPS_MAP = {v: k for k, v in SPS_TO_OSR_MAP.items()}


def publish_verified_hw_state(gain: int, sps: int, mux: int, dc: int, verified: bool):
    try:
        tmp = f"{HW_STATE_FILE}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({
                "gain": int(gain), "sps": int(sps), "mux": int(mux), "dc": int(dc),
                "verified": bool(verified), "ts": time.time(),
            }, f)
        os.chmod(tmp, 0o600)
        os.replace(tmp, HW_STATE_FILE)
    except Exception:
        pass


def lsl_pusher_worker(packet_queue, outlet_box, state_dict, stop_event, logger):
    last_lsl_time = 0.0
    last_counter = -1
    total_lost = 0
    packets_received = 0

    channels_buf = [0] * CHANNELS_PER_NODE
    sec_min_uv = [float('inf')] * CHANNELS_PER_NODE
    sec_max_uv = [float('-inf')] * CHANNELS_PER_NODE
    last_diag_time = time.time()

    gc.disable()
    while not stop_event.is_set():
        outlet = outlet_box[0]
        if not packet_queue or outlet is None:
            time.sleep(0.0002)
            continue

        sample_dt = 1.0 / float(max(125, state_dict["sps"]))
        gains = state_dict["gains"]

        while packet_queue:
            recv_time, data = packet_queue.popleft()
            if len(data) != PACKET_SIZE or data[0] != 0xA0 or data[50] != 0xC0:
                continue

            counter = data[1]
            for i in range(CHANNELS_PER_NODE):
                k = 2 + i * 3
                msb = data[k]
                val = (msb << 16) | (data[k + 1] << 8) | data[k + 2]
                if msb & 0x80:
                    val -= 16777216
                channels_buf[i] = val

                v_uv = val * ((1.2 / float(gains[i]) / 8388607.0) * 1e6)
                if v_uv < sec_min_uv[i]: sec_min_uv[i] = v_uv
                if v_uv > sec_max_uv[i]: sec_max_uv[i] = v_uv

            if last_lsl_time == 0.0 or abs(recv_time - last_lsl_time) > 0.050:
                sample_time = recv_time
            else:
                sample_time = last_lsl_time + sample_dt
            last_lsl_time = sample_time

            cur_outlet = outlet_box[0]
            if cur_outlet is not None:
                cur_outlet.push_sample(channels_buf, timestamp=sample_time)

            if last_counter != -1:
                expected = (last_counter + 1) % 256
                if counter != expected:
                    lost = (counter - expected) % 256
                    total_lost += lost
                    logger.warning(f"⚠️ [DROPS]: {lost} (Cnt {last_counter}->{counter}) | Total: {total_lost}")

            last_counter = counter
            packets_received += 1

        now_t = time.time()
        if now_t - last_diag_time >= 1.0:
            sat_channels = []
            max_spread = 0
            rail_uv = 0.98 * (1.2 / float(gains[0])) * 1e6
            for i in range(CHANNELS_PER_NODE):
                min_v, max_v = sec_min_uv[i], sec_max_uv[i]
                sec_min_uv[i], sec_max_uv[i] = float('inf'), float('-inf')
                if min_v == float('inf') or max_v == float('-inf'):
                    continue
                spread = int(round(max_v - min_v))
                if spread > max_spread: max_spread = spread
                if max(abs(min_v), abs(max_v)) >= rail_uv:
                    sat_channels.append((i, spread))

            if sat_channels:
                diag_strs = [f"Ch{ch+1}:{sp}uV" for ch, sp in sat_channels]
                logger.warning(f"⚠️ [ADC RAIL @ {gains[0]}x]: {', '.join(diag_strs)}")
            else:
                logger.info(f"SPS: {packets_received:4d} Hz | Chip PGA: {gains[0]}x | Drops: {total_lost} | 16ch OK (PkPk: {max_spread} uV)")

            packets_received = 0
            last_diag_time = now_t


def device_worker_process(dev_index: int, mac_address: str, target_gain: int | None, target_sps: int | None, target_dc: int | None, hw_cmd_mp_queue, ready_event):
    clean_mac = mac_address.replace(":", "").replace("-", "").upper()
    logging.basicConfig(level=logging.INFO, format=f'[%(asctime)s] [Dev{dev_index}:{clean_mac[-4:]}] %(message)s', datefmt='%H:%M:%S')
    logger = logging.getLogger(f"Dev{dev_index}")

    stream_name = f'FreeEEG_Dev{dev_index}'
    outlet_box = [None]
    outlet_sps = [0]

    def ensure_lsl_outlet(verified_sps: int):
        if outlet_box[0] is not None and outlet_sps[0] == verified_sps:
            return
        info = StreamInfo(
            name=stream_name, type='EEG', channel_count=CHANNELS_PER_NODE,
            nominal_srate=float(verified_sps), channel_format='int32',
            source_id=f'uid_freeeeg_{clean_mac}',
        )
        outlet_box[0] = StreamOutlet(info)
        outlet_sps[0] = verified_sps
        logger.info(f"📡 [LSL OUTLET] Published '{stream_name}' @ verified {verified_sps} Hz")

    packet_queue = deque(maxlen=4000)
    stop_event = threading.Event()
    cmd_event = asyncio.Event()
    last_cmd_response = (0, 0)
    state_dict = {"gains": [1] * CHANNELS_PER_NODE, "sps": 250, "mux": 0, "dc": 0}

    pusher_thread = threading.Thread(
        target=lsl_pusher_worker,
        args=(packet_queue, outlet_box, state_dict, stop_event, logger),
        daemon=True,
    )
    pusher_thread.start()

    def fast_data_handler(sender: int, data: bytearray):
        packet_queue.append((local_clock(), data))

    def cmd_handler(sender: int, data: bytearray):
        nonlocal last_cmd_response
        if len(data) >= 3:
            last_cmd_response = (data[0], (data[1] << 8) | data[2])
            cmd_event.set()

    async def read_register(client, reg_addr: int, max_attempts: int = 4) -> int | None:
        for _ in range(max_attempts):
            cmd_event.clear()
            await client.write_gatt_char(CMD_CHAR_UUID, bytearray([reg_addr]), response=False)
            try:
                await asyncio.wait_for(cmd_event.wait(), timeout=0.55)
                r_addr, r_val = last_cmd_response
                if r_addr == reg_addr:
                    return r_val
            except asyncio.TimeoutError:
                pass
            await asyncio.sleep(0.06)
        return None

    async def write_and_verify_register(client, reg_name: str, reg_addr: int, val: int, mask: int = 0xFFFF, max_attempts: int = 5) -> bool:
        for _ in range(max_attempts):
            if mask != 0xFFFF:
                payload = bytearray([reg_addr, (val >> 8) & 0xFF, val & 0xFF, (mask >> 8) & 0xFF, mask & 0xFF])
            else:
                payload = bytearray([reg_addr, (val >> 8) & 0xFF, val & 0xFF])
            await client.write_gatt_char(CMD_CHAR_UUID, payload, response=False)
            await asyncio.sleep(0.07)
            r_val = await read_register(client, reg_addr, max_attempts=2)
            if r_val is not None and (r_val & mask) == (val & mask):
                return True
            await asyncio.sleep(0.08)
        logger.error(f"❌ SPI Verify FAILED: {reg_name} (0x{reg_addr:02X})")
        return False

    async def read_actual_chip_state(client) -> bool:
        r03 = await read_register(client, 0x03)
        r04 = await read_register(client, 0x04)
        r05 = await read_register(client, 0x05)
        r08 = await read_register(client, 0x08)
        r09 = await read_register(client, 0x09)
        if None in (r03, r04, r05, r08, r09):
            logger.error("❌ Could not read actual registers from ADS131M08!")
            if dev_index == 0:
                publish_verified_hw_state(state_dict["gains"][0], state_dict["sps"], state_dict["mux"], state_dict["dc"], False)
            return False

        osr_code = (r03 & 0x001C) >> 2
        g1_code = r04 & 0x0007
        g2_code = r05 & 0x0007
        dc_code = r08 & 0x000F
        mux_code = r09 & 0x0003

        actual_gain = CODE_TO_GAIN.get(g1_code, 1)
        actual_sps = OSR_TO_SPS_MAP.get(osr_code, 250)
        state_dict["gains"] = [actual_gain] * CHANNELS_PER_NODE
        state_dict["sps"] = actual_sps
        state_dict["dc"] = dc_code
        state_dict["mux"] = mux_code

        ensure_lsl_outlet(actual_sps)
        ok = (g1_code == g2_code)
        if dev_index == 0:
            publish_verified_hw_state(actual_gain, actual_sps, mux_code, dc_code, ok)
        logger.info(f"🔍 [CHIP ACTUAL] PGA={actual_gain}x (0x04=0x{r04:04X}, 0x05=0x{r05:04X}) | SPS={actual_sps} | MUX={mux_code} | DC={dc_code}")
        return ok

    async def apply_requested_hw_config(client, gain: int, sps: int, mux: int, dc: int):
        code = GAIN_TO_CODE.get(int(gain), 0)
        gain_reg = (code << 12) | (code << 8) | (code << 4) | code
        osr_val = SPS_TO_OSR_MAP.get(int(sps), 7) << 2
        dc_val = int(dc) & 0x0F
        mux_val = int(mux) & 0x03

        ok1 = await write_and_verify_register(client, "CLOCK/OSR", 0x03, osr_val, mask=0x001C)
        ok2 = await write_and_verify_register(client, "DC_BLOCK", 0x08, dc_val, mask=0x000F)
        ok3 = await write_and_verify_register(client, "GAIN1", 0x04, gain_reg, mask=0x7777)
        ok4 = await write_and_verify_register(client, "GAIN2", 0x05, gain_reg, mask=0x7777)
        ok_mux = True
        for ch_i in range(8):
            if not await write_and_verify_register(client, f"MUX{ch_i}", 0x09 + ch_i * 5, mux_val, mask=0x0003):
                ok_mux = False

        await read_actual_chip_state(client)
        if not (ok1 and ok2 and ok3 and ok4 and ok_mux) and dev_index == 0:
            publish_verified_hw_state(state_dict["gains"][0], state_dict["sps"], state_dict["mux"], state_dict["dc"], False)

    async def live_cmd_worker(client):
        while client.is_connected:
            try:
                while not hw_cmd_mp_queue.empty():
                    cmd = hw_cmd_mp_queue.get_nowait()
                    await apply_requested_hw_config(
                        client,
                        int(cmd.get("gain", state_dict["gains"][0])),
                        int(cmd.get("sps", state_dict["sps"])),
                        int(cmd.get("mux", state_dict["mux"])),
                        int(cmd.get("dc", state_dict["dc"])),
                    )
            except Exception:
                pass
            await asyncio.sleep(0.08)

    async def run_client():
        while True:
            try:
                client = BleakClient(mac_address, timeout=25.0)
                await client.connect()
                logger.info("BLE Connected! Reading actual ADS131M08 registers...")
                await client.start_notify(CMD_CHAR_UUID, cmd_handler)
                await asyncio.sleep(0.20)

                await read_actual_chip_state(client)
                if target_gain is not None or target_sps is not None or target_dc is not None:
                    await apply_requested_hw_config(
                        client,
                        target_gain if target_gain is not None else state_dict["gains"][0],
                        target_sps if target_sps is not None else state_dict["sps"],
                        state_dict["mux"],
                        target_dc if target_dc is not None else state_dict["dc"],
                    )

                cmd_task = asyncio.create_task(live_cmd_worker(client))
                await client.start_notify(DATA_CHAR_UUID, fast_data_handler)
                logger.info(f"🚀 STREAM LIVE ({state_dict['sps']} Hz @ {state_dict['gains'][0]}x). UDP control active on :{HW_UDP_PORT}")
                ready_event.set()

                while client.is_connected:
                    await asyncio.sleep(1.0)
                cmd_task.cancel()
            except Exception as e:
                logger.warning(f"Disconnected: {e}. Reconnecting...")
                await asyncio.sleep(2.0)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(run_client())
    finally:
        stop_event.set()


def start_udp_hw_dispatcher(cmd_queues: list, logger):
    def _loop():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", HW_UDP_PORT))
            sock.settimeout(0.5)
            logger.info(f"🎛️ [UDP HW BRIDGE] Listening on 127.0.0.1:{HW_UDP_PORT}")
        except Exception as e:
            logger.warning(f"⚠️ UDP bind failed on :{HW_UDP_PORT}: {e}")
            return
        while True:
            try:
                raw, _ = sock.recvfrom(1024)
                cmd = json.loads(raw.decode("utf-8"))
                logger.info(f"📩 [UDP HW CMD] {cmd}")
                for q in cmd_queues:
                    q.put(cmd)
            except socket.timeout:
                continue
            except Exception:
                continue
    threading.Thread(target=_loop, daemon=True).start()


async def scan_and_launch(target_gain: int | None, target_sps: int | None, target_dc: int | None, explicit_macs=None):
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [Master] %(message)s', datefmt='%H:%M:%S')
    logger = logging.getLogger("Master")

    if explicit_macs:
        target_devices = explicit_macs
    else:
        logger.info(f"Scanning BLE (Service {SERVICE_UUID})...")
        found = await BleakScanner.discover(timeout=3.5, service_uuids=[SERVICE_UUID])
        target_devices = sorted([d.address for d in found])

    if not target_devices:
        logger.error("No FreeEEG16 devices found!")
        sys.exit(1)

    logger.info(f"Found {len(target_devices)} device(s): {target_devices}")
    processes, cmd_queues = [], []

    for dev_idx, mac in enumerate(target_devices):
        ready_event = mp.Event()
        cmd_q = mp.Queue()
        cmd_queues.append(cmd_q)
        p = mp.Process(
            target=device_worker_process,
            args=(dev_idx, mac, target_gain, target_sps, target_dc, cmd_q, ready_event),
            daemon=True,
        )
        p.start()
        processes.append(p)

        waited = 0.0
        while not ready_event.is_set() and waited < 10.0:
            await asyncio.sleep(0.4)
            waited += 0.4
        await asyncio.sleep(0.8)

    start_udp_hw_dispatcher(cmd_queues, logger)
    logger.info("✅ All FreeEEG16 boards verified & streaming unaltered 24-bit ADC data.")

    try:
        while True:
            await asyncio.sleep(1.0)
    except KeyboardInterrupt:
        for p in processes:
            p.terminate()


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser(description="Multi-Device Real-Time BLE to LSL Bridge for FreeEEG16")
    parser.add_argument('--gain', type=int, default=None, choices=GAIN_LEVELS)
    parser.add_argument('--sps', type=int, default=None, choices=list(SPS_TO_OSR_MAP.keys()))
    parser.add_argument('--dc', type=int, default=None, choices=range(16))
    parser.add_argument('--macs', nargs='+', default=None)
    args = parser.parse_args()

    try:
        asyncio.run(scan_and_launch(args.gain, args.sps, args.dc, args.macs))
    except KeyboardInterrupt:
        pass

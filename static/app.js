(function () {
  const SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b";
  const DATA_UUID    = "beb5483e-36e1-4688-b7f5-ea07361b26a8";
  const CMD_UUID     = "c0de0001-36e1-4688-b7f5-ea07361b26a8";

  let audioCtx = null;
  let workletNode = null;
  let micStream = null;
  let bleDataChar = null;
  let bleCmdChar = null;
  let bleConnected = false;
  let isConfiguring = false;
  let isSim = false;
  let currentPGA = 32;
  let currentSPS = 250;
  let lastPacketId = -1;
  let droppedPackets = 0;
  let pendingReadResolve = null;

  const logEl = document.getElementById('logLine');
  function log(msg) {
    logEl.textContent = msg;
  }

  function setHwControlsDisabled(disabled) {
    document.getElementById('selPGA').disabled = disabled;
    document.getElementById('selSPS').disabled = disabled;
  }

  async function ensureAudioEngine() {
    if (audioCtx) {
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }
      return;
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx({
      sampleRate: 48000,
      latencyHint: 'interactive'
    });
    await audioCtx.audioWorklet.addModule('worklet.js');
    workletNode = new AudioWorkletNode(audioCtx, 'neuro-pedal-worklet', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2]
    });
    workletNode.connect(audioCtx.destination);

    workletNode.port.onmessage = function (e) {
      const d = e.data;
      if (d.type !== 'vis') return;
      document.getElementById('vRdl').textContent = d.rDl.toFixed(2);
      document.getElementById('vBpm').textContent = (d.dlHz * 60).toFixed(1);
      document.getElementById('vRth').textContent = d.rTh.toFixed(2);
      document.getElementById('vGate').textContent = d.gate.toFixed(2);
      document.getElementById('vRms').textContent = d.rms.toFixed(1);
      document.getElementById('vChord').textContent = d.chordNorm.toFixed(2);
      document.getElementById('vSag').textContent = d.sagNorm.toFixed(2);
      document.getElementById('vTemp').textContent = (d.tempMean >= 0 ? '+' : '') + d.tempMean.toFixed(2);

      if (window.NeuroVis) {
        window.NeuroVis.updateFromWorklet(d);
      }
    };
    syncConfig();
  }

  function syncConfig() {
    if (!workletNode) return;
    workletNode.port.postMessage({
      type: 'cfg',
      mode: document.getElementById('selMode').value,
      style: document.getElementById('selStyle').value,
      styleAssist: parseFloat(document.getElementById('rngAssist').value),
      wetMix: parseFloat(document.getElementById('rngWet').value),
      useSim: isSim,
      eegFs: currentSPS
    });
  }

  async function readReg(addr) {
    if (!bleCmdChar) return null;
    return new Promise(async function (resolve) {
      pendingReadResolve = resolve;
      try {
        await bleCmdChar.writeValue(new Uint8Array([addr]));
        setTimeout(function () {
          if (pendingReadResolve === resolve) {
            pendingReadResolve = null;
            resolve(null);
          }
        }, 400);
      } catch (e) {
        resolve(null);
      }
    });
  }

  async function writeRegVerified(addr, val, mask) {
    if (mask === undefined) mask = null;
    if (!bleCmdChar) return false;
    for (let attempt = 1; attempt <= 3; attempt++) {
      const data = mask !== null
        ? new Uint8Array([addr, (val >> 8) & 0xFF, val & 0xFF, (mask >> 8) & 0xFF, mask & 0xFF])
        : new Uint8Array([addr, (val >> 8) & 0xFF, val & 0xFF]);
      try {
        await bleCmdChar.writeValue(data);
        await new Promise(function (r) { setTimeout(r, 70); });
        const readVal = await readReg(addr);
        if (readVal === null) throw new Error('Timeout');
        const expected = mask !== null ? (val & mask) : val;
        const actual = mask !== null ? (readVal & mask) : readVal;
        if (actual === expected) return true;
      } catch (e) {}
      await new Promise(function (r) { setTimeout(r, 80); });
    }
    return false;
  }

  async function applyHardwareRegisters(applyAll) {
    if (!bleConnected || !bleCmdChar || isConfiguring) return;
    isConfiguring = true;
    setHwControlsDisabled(true);

    const pgaCode = parseInt(document.getElementById('selPGA').value, 10);
    const spsCode = parseInt(document.getElementById('selSPS').value, 10);
    const newPGA = [1, 2, 4, 8, 16, 32, 64, 128][pgaCode];
    const newSPS = spsCode === 6 ? 500 : 250;

    lastPacketId = -1;
    droppedPackets = 0;
    document.getElementById('vDrops').textContent = '0';

    if (applyAll || newSPS !== currentSPS) {
      log('Writing SPS=' + newSPS + ' Hz (reg 0x03)...');
      await writeRegVerified(0x03, spsCode << 2, 0x001C);
      currentSPS = newSPS;
    }

    if (applyAll) {
      await writeRegVerified(0x08, 15, 0x000F);
    }

    if (applyAll || newPGA !== currentPGA) {
      log('Writing PGA=' + newPGA + 'x (regs 0x04, 0x05)...');
      const pgaVal = (pgaCode << 12) | (pgaCode << 8) | (pgaCode << 4) | pgaCode;
      await writeRegVerified(0x04, pgaVal);
      await writeRegVerified(0x05, pgaVal);
      currentPGA = newPGA;
    }

    syncConfig();
    document.getElementById('btnBle').textContent = 'BLE ' + currentPGA + 'x@' + currentSPS;
    log('LIVE: 16CH @ ' + currentSPS + ' SPS | PGA ' + currentPGA + 'x -> 23,040-D WM');

    isConfiguring = false;
    setHwControlsDisabled(false);
  }

  document.getElementById('btnBle').onclick = async function () {
    try {
      await ensureAudioEngine();
      isSim = false;
      document.getElementById('btnSim').classList.remove('active');
      log('Scanning Web-BLE for FreeEEG16...');

      const device = await navigator.bluetooth.requestDevice({
        filters: [{ services: [SERVICE_UUID] }]
      });
      const server = await device.gatt.connect();
      const service = await server.getPrimaryService(SERVICE_UUID);
      bleDataChar = await service.getCharacteristic(DATA_UUID);
      bleCmdChar = await service.getCharacteristic(CMD_UUID);

      await bleCmdChar.startNotifications();
      bleCmdChar.addEventListener('characteristicvaluechanged', function (e) {
        const v = new DataView(e.target.value.buffer);
        if (v.byteLength === 3 && pendingReadResolve) {
          pendingReadResolve(v.getUint16(1, false));
          pendingReadResolve = null;
        }
      });

      bleConnected = true;
      await applyHardwareRegisters(true);

      await bleDataChar.startNotifications();
      bleDataChar.addEventListener('characteristicvaluechanged', function (e) {
        const buf = new Uint8Array(e.target.value.buffer);
        if (buf[0] !== 0xA0) return;

        const pktId = buf[1];
        if (lastPacketId !== -1) {
          const diff = (pktId - lastPacketId) & 0xFF;
          if (diff > 1 && diff < 100) {
            droppedPackets += (diff - 1);
            document.getElementById('vDrops').textContent = droppedPackets;
          }
        }
        lastPacketId = pktId;

        let chCount = 0;
        if (buf.length === 51 && buf[50] === 0xC0) chCount = 16;
        else if (buf.length === 33 && buf[32] === 0xC0) chCount = 8;
        else return;

        const scale = (1.2 / currentPGA / 8388607.0) * 1e6;
        const sample16 = new Float32Array(16);
        for (let i = 0; i < chCount; i++) {
          const start = i < 8 ? (2 + i * 3) : (26 + (i - 8) * 3);
          let val = (buf[start] << 16) | (buf[start + 1] << 8) | buf[start + 2];
          if (val & 0x800000) val -= 0x1000000;
          sample16[i] = val * scale;
        }
        if (workletNode) {
          workletNode.port.postMessage({ type: 'eeg', sample: sample16 });
        }
      });

      document.getElementById('btnBle').classList.add('active');
    } catch (err) {
      bleConnected = false;
      isConfiguring = false;
      setHwControlsDisabled(false);
      log('BLE Error: ' + err.message);
    }
  };

  document.getElementById('selPGA').onchange = function () {
    const pgaCode = parseInt(document.getElementById('selPGA').value, 10);
    currentPGA = [1, 2, 4, 8, 16, 32, 64, 128][pgaCode];
    if (bleConnected) applyHardwareRegisters(false);
  };

  document.getElementById('selSPS').onchange = function () {
    const spsCode = parseInt(document.getElementById('selSPS').value, 10);
    currentSPS = spsCode === 6 ? 500 : 250;
    if (bleConnected) applyHardwareRegisters(false);
    else syncConfig();
  };

  document.getElementById('btnSim').onclick = async function () {
    try {
      await ensureAudioEngine();
      isSim = !isSim;
      document.getElementById('btnSim').classList.toggle('active', isSim);
      if (window.NeuroVis) window.NeuroVis.setLive(isSim || bleConnected);
      syncConfig();
      log(isSim ? 'DEMO SIM ACTIVE (' + currentSPS + ' SPS): 6-band + Ripple EEG -> 120-D Audio' : 'DEMO SIM PAUSED');
    } catch (err) {
      log('Audio Error: ' + err.message);
    }
  };

  document.getElementById('btnPalette').onclick = function () {
    if (!window.NeuroVis) return;
    const p = window.NeuroVis.cyclePalette();
    document.getElementById('btnPalette').textContent = 'PALETTE ' + p;
  };

  document.getElementById('btnToggleHud').onclick = function () {
    document.getElementById('hudPanel').classList.toggle('hidden');
  };

  document.getElementById('selMode').onchange = async function () {
    const mode = document.getElementById('selMode').value;
    if (mode === 'accompaniment' && !micStream) {
      try {
        await ensureAudioEngine();
        micStream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
        });
        const src = audioCtx.createMediaStreamSource(micStream);
        src.connect(workletNode);
        log('Microphone connected for 120-D Semantic Accompaniment!');
      } catch (e) {
        log('Mic access denied: ' + e.message);
      }
    }
    syncConfig();
  };

document.getElementById('selStyle').onchange = syncConfig;
document.getElementById('rngAssist').oninput = function (e) {
document.getElementById('lblAssist').textContent = parseFloat(e.target.value).toFixed(2);
syncConfig();
};
document.getElementById('rngWet').oninput = function (e) {
document.getElementById('lblWet').textContent = parseFloat(e.target.value).toFixed(2);
syncConfig();
};
})();

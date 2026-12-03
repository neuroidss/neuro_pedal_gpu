const NUM_CH = 16;
const NUM_PAIRS = 120;
const NUM_BANDS = 6;
const BINS_PER_GROUP = 8;
const NUM_FREQS = 48;
const G_SLOTS = 4;
const L_SLOTS = 8;
const TWO_PI = 2.0 * Math.PI;

class NeuroPedalWorklet extends AudioWorkletProcessor {
  constructor() {
    super();
    this.fs = sampleRate;
    this.eegFs = 250.0;
    this.mode = 'psytrance';
    this.style = 'forest';
    this.styleAssist = 0.55;
    this.wetMix = 0.74;
    this.minGate = 0.15;
    this.useSim = false;
    this.simStep = 0;

    this.eegQueue = [];
    this.qHead = 0;

    this.pairI = new Uint8Array(NUM_PAIRS);
    this.pairJ = new Uint8Array(NUM_PAIRS);
    let p = 0;
    for (let i = 0; i < NUM_CH; i++) {
      for (let j = i + 1; j < NUM_CH; j++) {
        this.pairI[p] = i;
        this.pairJ[p] = j;
        p++;
      }
    }

    this._initCarriers();
    this._initResonators();

    this.dcState = new Float32Array(NUM_CH);
    this.rmsUv = 0.0;
    this.C_6x120 = new Float32Array(NUM_BANDS * NUM_PAIRS);
    this.M_bar = new Float32Array(NUM_BANDS * G_SLOTS * L_SLOTS * NUM_PAIRS);
    this.M_word = new Float32Array(G_SLOTS * L_SLOTS * NUM_PAIRS);
    this.S_cur = new Float32Array(L_SLOTS * NUM_PAIRS);

    this.sState = new Float32Array(NUM_PAIRS).fill(1.0 / Math.sqrt(NUM_PAIRS));
    this.vChord = new Float32Array(NUM_PAIRS);
    this.vChordBase = new Float32Array(NUM_PAIRS);
    this.vSagitta = new Float32Array(NUM_PAIRS);
    this.vTemp = new Float32Array(NUM_PAIRS);
    this.pBeta = new Float32Array(NUM_PAIRS).fill(1.0 / Math.sqrt(NUM_PAIRS));
    this.burstMean = new Float32Array(NUM_PAIRS).fill(0.12);
    this.burstVar = new Float32Array(NUM_PAIRS).fill(0.02);
    this.burstZ = new Float32Array(NUM_PAIRS);

    this.freqs120 = new Float32Array(NUM_PAIRS);
    this.wModes120 = new Float32Array(NUM_PAIRS);
    this.oscPhases = new Float32Array(NUM_PAIRS);
    this.oscEnv = new Float32Array(NUM_PAIRS);

    this.micRe = new Float32Array(NUM_PAIRS);
    this.micIm = new Float32Array(NUM_PAIRS);
    this.micCRot = new Float32Array(NUM_PAIRS);
    this.micSRot = new Float32Array(NUM_PAIRS);
    this.micGIn = new Float32Array(NUM_PAIRS);
    this.micSpecEma = new Float32Array(NUM_PAIRS);
    this.micEnergyEma = 0.01;
    this.micOnset = 0.0;

    for (let m = 0; m < NUM_PAIRS; m++) {
      const f = 50.0 * Math.pow(2.0, m * (7.0 / NUM_PAIRS));
      this.freqs120[m] = f;
      this.wModes120[m] = TWO_PI * f / this.fs;
      const bw = f * 0.038 + 4.5;
      const r = Math.min(0.9993, Math.max(0.5, Math.exp(-Math.PI * bw / this.fs)));
      this.micCRot[m] = r * Math.cos(this.wModes120[m]);
      this.micSRot[m] = r * Math.sin(this.wModes120[m]);
      this.micGIn[m] = (1.0 - r) * 0.72;
    }

    this.audS = new Float32Array(this.sState);
    this.audSCur = new Float32Array(L_SLOTS * NUM_PAIRS);
    this.audChord = new Float32Array(NUM_PAIRS);
    this.audSag = new Float32Array(NUM_PAIRS);
    this.audTemp = new Float32Array(NUM_PAIRS);
    this.audBurst = new Float32Array(NUM_PAIRS);

    this.priorKick32 = new Float32Array(32);
    this.priorBass32 = new Float32Array(32);
    this._buildStylePriors(this.style);

    this.audBarPhase4 = 0.0;
    this.audThPhase = 0.0;
    this.smoothDlHz = 2.28;
    this.smoothThHz = 4.56;
    this.smoothKMain = 1.0;
    this.smoothBVel = 0.95;
    this.smoothBMult = 1.0;
    this.bassPhase = 0.0;
    this.fRootSmooth = 52.0;
    this.bassIntervals = [1.0, 1.0, 1.05946, 1.33484, 1.49831, 2.0];

    this.delayLen = Math.floor(this.fs * 2);
    this.delayL = new Float32Array(this.delayLen);
    this.delayR = new Float32Array(this.delayLen);
    this.delayPtr = 0;
    this.tap1 = Math.floor(this.fs * 0.3375);
    this.tap2 = Math.floor(this.fs * 0.2250);

    this.tickCounter = 0;
    this.port.onmessage = (e) => {
      const d = e.data;
      if (d.type === 'eeg') {
        if (this.eegQueue.length - this.qHead > 96) {
          this.eegQueue = this.eegQueue.slice(this.qHead);
          this.qHead = 0;
        }
        this.eegQueue.push(d.sample);
      } else if (d.type === 'cfg') {
        if (d.mode !== undefined) this.mode = d.mode;
        if (d.style !== undefined) {
          this.style = d.style;
          this._buildStylePriors(this.style);
        }
        if (d.styleAssist !== undefined) this.styleAssist = d.styleAssist;
        if (d.wetMix !== undefined) this.wetMix = d.wetMix;
        if (d.useSim !== undefined) this.useSim = d.useSim;
        if (d.eegFs !== undefined && d.eegFs !== this.eegFs) {
          this.eegFs = d.eegFs;
          this.eegQueue = [];
          this.qHead = 0;
          this._initCarriers();
          this._initResonators();
        }
      }
    };
  }

  _initCarriers() {
    const mk = (f, bw) => {
      const w = TWO_PI * f / this.eegFs;
      const r = Math.min(0.9993, Math.max(0.5, Math.exp(-Math.PI * bw / this.eegFs)));
      return { c: r * Math.cos(w), s: r * Math.sin(w), g: 1.0 - r };
    };
    const dl = mk(2.1, 1.8);
    const th = mk(5.2, 3.0);
    this.dlC = dl.c;
    this.dlS = dl.s;
    this.dlG = dl.g;
    this.thC = th.c;
    this.thS = th.s;
    this.thG = th.g;

    this.zDlRe = new Float32Array(NUM_CH);
    this.zDlIm = new Float32Array(NUM_CH);
    this.zThRe = new Float32Array(NUM_CH);
    this.zThIm = new Float32Array(NUM_CH);
    this.prevPDlRe = 1.0;
    this.prevPDlIm = 0.0;
    this.prevPThRe = 1.0;
    this.prevPThIm = 0.0;
    this.R_delta = 0.0;
    this.R_theta = 0.0;
    this.coherenceGate = 0.0;
    this.dlFreqHz = 2.2;
    this.thFreqHz = 4.5;
    this.dlPhase01 = 0.0;
    this.thPhase01 = 0.0;

    this.cosMu = new Float32Array(G_SLOTS);
    this.sinMu = new Float32Array(G_SLOTS);
    for (let g = 0; g < G_SLOTS; g++) {
      const a = TWO_PI * g / G_SLOTS;
      this.cosMu[g] = Math.cos(a);
      this.sinMu[g] = Math.sin(a);
    }
    this.cosNu = new Float32Array(L_SLOTS);
    this.sinNu = new Float32Array(L_SLOTS);
    for (let l = 0; l < L_SLOTS; l++) {
      const a = TWO_PI * l / L_SLOTS;
      this.cosNu[l] = Math.cos(a);
      this.sinNu[l] = Math.sin(a);
    }
    this.wDelta = new Float32Array(G_SLOTS).fill(0.25);
    this.wTheta = new Float32Array(L_SLOTS).fill(0.125);
    this.alphaDc = 1.0 - Math.exp(-TWO_PI * 0.5 / this.eegFs);
    this.etaWrite = Math.min(0.45, 1.0 - Math.exp(-1.0 / Math.max(1.0, this.eegFs * 0.025)));
  }

  _initResonators() {
    const freqs = new Float32Array(NUM_FREQS);
    const bws = new Float32Array(NUM_FREQS);
    const slowG = [31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 53.0, 55.0];
    for (let i = 0; i < 8; i++) {
      freqs[i] = 1.1 + (3.4 - 1.1) * (i / 7);
      bws[i] = 0.8;
      freqs[8 + i] = 3.8 + (8.4 - 3.8) * (i / 7);
      bws[8 + i] = 1.5;
      freqs[16 + i] = 14.0 + (29.0 - 14.0) * (i / 7);
      bws[16 + i] = 3.0;
      freqs[24 + i] = slowG[i];
      bws[24 + i] = 4.5;
      freqs[32 + i] = 58.0 + (94.0 - 58.0) * (i / 7);
      bws[32 + i] = 6.0;
      freqs[40 + i] = 76.0 + (99.0 - 76.0) * (i / 7);
      bws[40 + i] = 4.5;
    }
    this.cRot = new Float32Array(NUM_FREQS);
    this.sRot = new Float32Array(NUM_FREQS);
    this.gIn = new Float32Array(NUM_FREQS);
    this.alphaPsi = new Float32Array(NUM_FREQS);
    const taus = [0.110, 0.060, 0.040, 0.025, 0.020, 0.018];
    for (let f = 0; f < NUM_FREQS; f++) {
      const w = TWO_PI * freqs[f] / this.eegFs;
      const r = Math.min(0.9993, Math.max(0.5, Math.exp(-Math.PI * bws[f] / this.eegFs)));
      this.cRot[f] = r * Math.cos(w);
      this.sRot[f] = r * Math.sin(w);
      this.gIn[f] = 1.0 - r;
      const tau = taus[Math.floor(f / 8)];
      this.alphaPsi[f] = Math.min(0.65, Math.max(0.015, 1.0 - Math.exp(-1.0 / Math.max(1.0, this.eegFs * tau))));
    }
    this.zRe = new Float32Array(NUM_FREQS * NUM_CH);
    this.zIm = new Float32Array(NUM_FREQS * NUM_CH);
    this.pRe = new Float32Array(NUM_FREQS * NUM_CH);
    this.pIm = new Float32Array(NUM_FREQS * NUM_CH);
    this.psiRe = new Float32Array(NUM_FREQS * NUM_PAIRS);
    this.psiIm = new Float32Array(NUM_FREQS * NUM_PAIRS);
  }

  _buildStylePriors(st) {
    this.priorKick32.fill(0);
    this.priorBass32.fill(0);
    if (st === 'psytrance' || st === 'forest' || st === 'goa') {
      for (let g = 0; g < 4; g++) {
        this.priorKick32[g * 8] = 1.0;
        this.priorBass32[g * 8 + 2] = 0.95;
        this.priorBass32[g * 8 + 4] = 0.90;
        this.priorBass32[g * 8 + 6] = 1.00;
        if (st === 'goa') {
          this.priorBass32[g * 8 + 3] = 0.60;
          this.priorBass32[g * 8 + 7] = 0.70;
        }
      }
      if (st === 'forest') {
        this.priorBass32[15] = 0.65;
        this.priorBass32[29] = 0.75;
        this.priorBass32[31] = 0.80;
      }
    } else if (st === 'techno') {
      for (let g = 0; g < 4; g++) {
        this.priorKick32[g * 8] = 1.0;
        this.priorBass32[g * 8 + 2] = 0.75;
        this.priorBass32[g * 8 + 4] = 1.0;
        this.priorBass32[g * 8 + 6] = 0.75;
      }
      this.priorKick32[30] = 0.45;
    } else if (st === 'breakbeat') {
      this.priorKick32[0] = 1.0;
      this.priorKick32[13] = 0.9;
      this.priorKick32[18] = 0.85;
      this.priorKick32[30] = 0.65;
      this.priorBass32[3] = 0.95;
      this.priorBass32[10] = 0.85;
      this.priorBass32[21] = 1.0;
      this.priorBass32[27] = 0.9;
    } else if (st === 'idm') {
      this.priorKick32[0] = 1.0;
      this.priorKick32[11] = 0.85;
      this.priorKick32[22] = 0.9;
      this.priorKick32[25] = 0.75;
      this.priorBass32[2] = 0.85;
      this.priorBass32[5] = 0.9;
      this.priorBass32[15] = 1.0;
      this.priorBass32[19] = 0.85;
      this.priorBass32[29] = 0.95;
    } else {
      this.priorKick32[0] = 0.45;
      for (let g = 0; g < 4; g++) {
        this.priorBass32[g * 8 + 4] = 0.35;
      }
    }
  }

  _synthSimEeg() {
    const t = (this.simStep++) / this.eegFs;
    const drift = 0.08 * Math.sin(TWO_PI * 0.05 * t);
    const phiDl = TWO_PI * (2.28 * t + drift);
    const phiTh = 2.0 * phiDl;

const fgEnv = Math.max(0, Math.cos(phiTh));
const sgEnv = Math.max(0, Math.sin(phiTh));
const rot = Math.sin(TWO_PI * 0.11 * t);
const ripBurst = Math.pow(Math.max(0, Math.sin(TWO_PI * 1.15 * t)), 14.0);
const out = new Float32Array(NUM_CH);
for (let c = 0; c < NUM_CH; c++) {
const spot = Math.exp(-0.5 * Math.pow((c - (7.5 + 5.5 * rot)) / 2.6, 2));
out[c] =
26.0 * Math.sin(phiDl + c * 0.14 * rot) +
26.0 * Math.sin(phiTh + c * 0.22 * Math.cos(TWO_PI * 0.07 * t)) +
20.0 * Math.cos(TWO_PI * 20.0 * t + c * 0.35 * rot) +
22.0 * fgEnv * Math.sin(TWO_PI * 74.0 * t - c * 0.40) +
22.0 * sgEnv * Math.sin(TWO_PI * 40.0 * t + c * 0.45 * rot) +
28.0 * ripBurst * spot * Math.sin(TWO_PI * 89.5 * t + c * 0.70);
}
return out;
}
_stepWMCore(x16) {
let meanAc = 0.0, sqSum = 0.0;
const xAc = new Float32Array(NUM_CH);
for (let c = 0; c < NUM_CH; c++) {
this.dcState[c] += (x16[c] - this.dcState[c]) * this.alphaDc;
const ac = x16[c] - this.dcState[c];
xAc[c] = ac;
meanAc += ac;
sqSum += ac * ac;
}
meanAc /= NUM_CH;
this.rmsUv += (Math.sqrt(sqSum / NUM_CH + 1e-6) - this.rmsUv) * 0.02;
let dlKRe = 0, dlKIm = 0, thKRe = 0, thKIm = 0;
for (let c = 0; c < NUM_CH; c++) {
const xg = Math.tanh(xAc[c] * 0.015);
const ndr = this.dlC * this.zDlRe[c] - this.dlS * this.zDlIm[c] + this.dlG * xg;
const ndi = this.dlS * this.zDlRe[c] + this.dlC * this.zDlIm[c];
this.zDlRe[c] = ndr;
this.zDlIm[c] = ndi;
const invDl = 1.0 / Math.sqrt(ndr * ndr + ndi * ndi + 1e-8);
dlKRe += ndr * invDl;
dlKIm += ndi * invDl;
const ntr = this.thC * this.zThRe[c] - this.thS * this.zThIm[c] + this.thG * xg;
const nti = this.thS * this.zThRe[c] + this.thC * this.zThIm[c];
this.zThRe[c] = ntr;
this.zThIm[c] = nti;
const invTh = 1.0 / Math.sqrt(ntr * ntr + nti * nti + 1e-8);
thKRe += ntr * invTh;
thKIm += nti * invTh;
}
dlKRe /= NUM_CH;
dlKIm /= NUM_CH;
thKRe /= NUM_CH;
thKIm /= NUM_CH;
const rDlNow = Math.min(1.0, Math.sqrt(dlKRe * dlKRe + dlKIm * dlKIm + 1e-8));
const rThNow = Math.min(1.0, Math.sqrt(thKRe * thKRe + thKIm * thKIm + 1e-8));
const pDlRe = dlKRe / (rDlNow + 1e-6);
const pDlIm = dlKIm / (rDlNow + 1e-6);
const pThRe = thKRe / (rThNow + 1e-6);
const pThIm = thKIm / (rThNow + 1e-6);
this.R_delta += (rDlNow - this.R_delta) * 0.05;
this.R_theta += (rThNow - this.R_theta) * 0.05;
const sigPresent = Math.tanh(this.rmsUv * 0.15);
const rawGate = Math.min(1.0, Math.max(0.0, Math.sqrt(this.R_delta * this.R_theta + 1e-6) * 1.45 - 0.18)) * sigPresent;
this.coherenceGate += (rawGate - this.coherenceGate) * 0.08;
const sinDDl = Math.max(-0.5, Math.min(0.5, pDlIm * this.prevPDlRe - pDlRe * this.prevPDlIm));
const sinDTh = Math.max(-0.5, Math.min(0.5, pThIm * this.prevPThRe - pThRe * this.prevPThIm));
this.prevPDlRe = pDlRe;
this.prevPDlIm = pDlIm;
this.prevPThRe = pThRe;
this.prevPThIm = pThIm;
const instFDl = Math.max(1.1, Math.min(3.2, sinDDl * (this.eegFs / TWO_PI)));
const instFTh = Math.max(3.5, Math.min(8.8, sinDTh * (this.eegFs / TWO_PI)));
this.dlFreqHz += (instFDl - this.dlFreqHz) * (0.015 * this.R_delta);
this.thFreqHz += (instFTh - this.thFreqHz) * (0.020 * this.R_theta);
const dlAng = this.dlPhase01 * TWO_PI;
const dlErr = pDlIm * Math.cos(dlAng) - pDlRe * Math.sin(dlAng);
this.dlPhase01 = (this.dlPhase01 + (this.dlFreqHz / this.eegFs) + 0.045 * this.R_delta * dlErr) % 1.0;
if (this.dlPhase01 < 0) this.dlPhase01 += 1.0;
const thAng = this.thPhase01 * TWO_PI;
const thErr = pThIm * Math.cos(thAng) - pThRe * Math.sin(thAng);
this.thPhase01 = (this.thPhase01 + (this.thFreqHz / this.eegFs) + 0.060 * this.R_theta * thErr) % 1.0;
if (this.thPhase01 < 0) this.thPhase01 += 1.0;
const dcPll = Math.cos(this.dlPhase01 * TWO_PI);
const dsPll = Math.sin(this.dlPhase01 * TWO_PI);
const tcPll = Math.cos(this.thPhase01 * TWO_PI);
const tsPll = Math.sin(this.thPhase01 * TWO_PI);
let sumWDel = 0, sumWTh = 0;
for (let g = 0; g < G_SLOTS; g++) {
this.wDelta[g] = Math.exp(3.5 * (dcPll * this.cosMu[g] + dsPll * this.sinMu[g]));
sumWDel += this.wDelta[g];
}
for (let g = 0; g < G_SLOTS; g++) this.wDelta[g] /= sumWDel;
for (let l = 0; l < L_SLOTS; l++) {
this.wTheta[l] = Math.exp(4.0 * (tcPll * this.cosNu[l] + tsPll * this.sinNu[l]));
sumWTh += this.wTheta[l];
}
for (let l = 0; l < L_SLOTS; l++) this.wTheta[l] /= sumWTh;
for (let c = 0; c < NUM_CH; c++) {
const xin = Math.tanh((xAc[c] - meanAc) * 0.015);
for (let f = 0; f < NUM_FREQS; f++) {
const idx = f * NUM_CH + c;
const nr = this.cRot[f] * this.zRe[idx] - this.sRot[f] * this.zIm[idx] + this.gIn[f] * xin;
const ni = this.sRot[f] * this.zRe[idx] + this.cRot[f] * this.zIm[idx];
this.zRe[idx] = nr;
this.zIm[idx] = ni;
const inv = 1.0 / Math.sqrt(nr * nr + ni * ni + 1e-8);
this.pRe[idx] = nr * inv;
this.pIm[idx] = ni * inv;
}
}
for (let d = 0; d < NUM_PAIRS; d++) {
const ci = this.pairI[d];
const cj = this.pairJ[d];
for (let b = 0; b < NUM_BANDS; b++) {
let bestVal = 0.0;
let bestAbs = -1.0;
for (let k = 0; k < BINS_PER_GROUP; k++) {
const f = b * BINS_PER_GROUP + k;
const idxI = f * NUM_CH + ci;
const idxJ = f * NUM_CH + cj;
const pIdx = f * NUM_PAIRS + d;
const instRe = this.pRe[idxI] * this.pRe[idxJ] + this.pIm[idxI] * this.pIm[idxJ];
const instIm = this.pIm[idxI] * this.pRe[idxJ] - this.pRe[idxI] * this.pIm[idxJ];
this.psiRe[pIdx] += (instRe - this.psiRe[pIdx]) * this.alphaPsi[f];
this.psiIm[pIdx] += (instIm - this.psiIm[pIdx]) * this.alphaPsi[f];
const reC = Math.max(-0.995, Math.min(0.995, this.psiRe[pIdx]));
const ciplv = Math.max(-1.0, Math.min(1.0, this.psiIm[pIdx] / Math.sqrt(1.0 - reC * reC + 0.04)));
const a = Math.abs(ciplv);
if (a > bestAbs) {
bestAbs = a;
bestVal = ciplv;
}
}
this.C_6x120[b * NUM_PAIRS + d] = bestVal;
}
}
let betaNormSq = 1e-6, fastGNormSq = 1e-6;
for (let d = 0; d < NUM_PAIRS; d++) {
const vb = this.C_6x120[2 * NUM_PAIRS + d];
const vfg = this.C_6x120[4 * NUM_PAIRS + d];
betaNormSq += vb * vb;
fastGNormSq += vfg * vfg;
}
const invBeta = 1.0 / Math.sqrt(betaNormSq);
const invFastG = 1.0 / Math.sqrt(fastGNormSq);
let errSq = 1e-6;
for (let d = 0; d < NUM_PAIRS; d++) {
const pb = this.C_6x120[2 * NUM_PAIRS + d] * invBeta;
this.pBeta[d] = pb;
const err = this.C_6x120[4 * NUM_PAIRS + d] * invFastG - pb;
errSq += err * err;
}
const errMag = Math.max(0.15, Math.min(1.5, Math.sqrt(errSq / NUM_PAIRS)));
for (let g = 0; g < G_SLOTS; g++) {
const wg = this.wDelta[g];
for (let l = 0; l < L_SLOTS; l++) {
const w2d = wg * this.wTheta[l] * this.etaWrite * errMag;
if (w2d < 1e-5) continue;
const prosp = l / (L_SLOTS - 1);
const wordBase = (g * L_SLOTS + l) * NUM_PAIRS;
for (let d = 0; d < NUM_PAIRS; d++) {
for (let b = 0; b < NUM_BANDS; b++) {
const mIdx = ((b * G_SLOTS + g) * L_SLOTS + l) * NUM_PAIRS + d;
this.M_bar[mIdx] += w2d * (this.C_6x120[b * NUM_PAIRS + d] - this.M_bar[mIdx]);
}
const cSlot = (1.0 - prosp) * this.C_6x120[4 * NUM_PAIRS + d] + prosp * this.C_6x120[3 * NUM_PAIRS + d];
this.M_word[wordBase + d] += w2d * (cSlot - this.M_word[wordBase + d]);
}
}
}
for (let l = 0; l < L_SLOTS; l++) {
for (let d = 0; d < NUM_PAIRS; d++) {
let acc = 0.0;
for (let g = 0; g < G_SLOTS; g++) {
acc += this.wDelta[g] * this.M_word[(g * L_SLOTS + l) * NUM_PAIRS + d];
}
this.S_cur[l * NUM_PAIRS + d] = acc;
}
}
let rawChordNormSq = 1e-5, dotMidChord = 0.0;
const rawChord = new Float32Array(NUM_PAIRS);
const relMid = new Float32Array(NUM_PAIRS);
for (let d = 0; d < NUM_PAIRS; d++) {
const zp = 0.5 * (this.S_cur[d] + this.S_cur[NUM_PAIRS + d]);
const zn = 0.5 * (this.S_cur[3 * NUM_PAIRS + d] + this.S_cur[4 * NUM_PAIRS + d]);
const zf = 0.5 * (this.S_cur[6 * NUM_PAIRS + d] + this.S_cur[7 * NUM_PAIRS + d]);
const rc = zf - zp;
const rm = zn - zp;
rawChord[d] = rc;
relMid[d] = rm;
rawChordNormSq += rc * rc;
dotMidChord += rm * rc;
const sp = Math.abs(zn - zp);
const sf = Math.abs(zf - zn);
this.vTemp[d] = (sf - sp) / (sf + sp + 1e-4);
}
const projC = dotMidChord / rawChordNormSq;
let sNormSq = 1e-6;
for (let d = 0; d < NUM_PAIRS; d++) {
this.vChordBase[d] += (rawChord[d] - this.vChordBase[d]) * 0.005;
this.vChord[d] = rawChord[d] - this.vChordBase[d];
this.vSagitta[d] = relMid[d] - projC * rawChord[d];
const sn = this.sState[d] + 0.22 * this.vChord[d] + 0.08 * (this.pBeta[d] - this.sState[d]);
this.sState[d] = sn;
sNormSq += sn * sn;
const rAbs = Math.abs(this.C_6x120[5 * NUM_PAIRS + d]);
const db = rAbs - this.burstMean[d];
this.burstMean[d] += db * 0.015;
this.burstVar[d] += (db * db - this.burstVar[d]) * 0.015;
const zb = db / Math.sqrt(this.burstVar[d] + 2e-3);
this.burstZ[d] = Math.min(3.0, Math.max(0.0, zb - 0.9));
}
const invS = 1.0 / Math.sqrt(sNormSq);
for (let d = 0; d < NUM_PAIRS; d++) this.sState[d] *= invS;
}
process(inputs, outputs) {
const out = outputs[0];
const outL = out[0];
const outR = out[1];
const N = outL.length;
const maxPull = this.eegFs > 350 ? 2 : 1;
let pulled = 0;
while (pulled < maxPull && this.qHead < this.eegQueue.length) {
this._stepWMCore(this.eegQueue[this.qHead++]);
pulled++;
}
if (pulled === 0 && this.useSim) {
this.simAccum = (this.simAccum || 0) + (this.eegFs * N) / this.fs;
while (this.simAccum >= 1.0) {
this.simAccum -= 1.0;
this._stepWMCore(this._synthSimEeg());
}
}
for (let d = 0; d < NUM_PAIRS; d++) {
this.audS[d] += (this.sState[d] - this.audS[d]) * 0.12;
this.audChord[d] += (this.vChord[d] - this.audChord[d]) * 0.12;
this.audSag[d] += (this.vSagitta[d] - this.audSag[d]) * 0.12;
this.audTemp[d] += (this.vTemp[d] - this.audTemp[d]) * 0.12;
this.audBurst[d] += (this.burstZ[d] - this.audBurst[d]) * 0.16;
for (let l = 0; l < L_SLOTS; l++) {
const idx = l * NUM_PAIRS + d;
this.audSCur[idx] += (this.S_cur[idx] - this.audSCur[idx]) * 0.12;
}
}
const clampDl = Math.max(1.75, Math.min(2.75, this.dlFreqHz));
const clampTh = Math.max(3.50, Math.min(8.50, this.thFreqHz));
this.smoothDlHz += (clampDl - this.smoothDlHz) * (0.005 * this.R_delta);
this.smoothThHz += (clampTh - this.smoothThHz) * (0.008 * this.R_theta);
const curDl01 = this.audBarPhase4 % 1.0;
const errDl = ((this.dlPhase01 - curDl01 + 1.5) % 1.0) - 0.5;
const errTh = ((this.thPhase01 - this.audThPhase + 1.5) % 1.0) - 0.5;
const baseDlStep = this.smoothDlHz / this.fs;
const baseThStep = this.smoothThHz / this.fs;
const effDlStep = Math.max(baseDlStep * 0.85, Math.min(baseDlStep * 1.18, baseDlStep * (1.0 + 0.08 * this.R_delta * errDl)));
const effThStep = Math.max(baseThStep * 0.85, Math.min(baseThStep * 1.18, baseThStep * (1.0 + 0.10 * this.R_theta * errTh)));
const gate = Math.max(this.minGate, this.coherenceGate);
const barP = this.audBarPhase4;
const gIdx = Math.min(3, Math.floor(barP));
const lIdx = Math.min(7, Math.floor((barP % 1.0) * 8));
const step32 = gIdx * 8 + lIdx;
let bkRaw = 0, bbRaw = 0;
for (let d = 0; d < 24; d++) {
bkRaw += 0.55 * Math.abs(this.M_bar[step32 * NUM_PAIRS + d]) + 0.45 * Math.abs(this.M_bar[(32 + step32) * NUM_PAIRS + d]);
}
bkRaw /= 24.0;
for (let d = 0; d < 48; d++) {
bbRaw += 0.45 * Math.abs(this.M_bar[(32 + step32) * NUM_PAIRS + d]) +
0.30 * Math.abs(this.M_bar[(64 + step32) * NUM_PAIRS + d]) +
0.25 * Math.abs(this.M_bar[(96 + step32) * NUM_PAIRS + d]);
}
bbRaw /= 48.0;
const effKick = this.styleAssist * this.priorKick32[gIdx * 8] + (1.0 - this.styleAssist) * Math.min(1.35, Math.max(0.0, bkRaw * 3.5));
const effBass = this.styleAssist * this.priorBass32[step32] + (1.0 - this.styleAssist) * Math.min(1.35, Math.max(0.0, bbRaw * 4.0));
this.smoothKMain += (Math.max(0.35, Math.min(1.25, effKick)) - this.smoothKMain) * 0.12;
this.smoothBVel += (Math.max(0.25, Math.min(1.25, effBass)) - this.smoothBVel) * 0.14;
let wSum = 0, fTarget = 0;
for (let d = 0; d < 14; d++) {
const w = Math.exp(Math.abs(this.pBeta[d]) * 5.0);
wSum += w;
fTarget += w * this.freqs120[d];
}
this.fRootSmooth += (Math.max(46, Math.min(64, fTarget / wSum)) - this.fRootSmooth) * 0.015;
const beatPeriod = 1.0 / Math.max(1.5, Math.min(3.0, this.smoothDlHz));
let bestInt = 0, bestScore = -1;
for (let k = 0; k < 6; k++) {
let sc = 0;
for (let j = 0; j < 6; j++) sc += Math.abs(this.M_bar[(64 + step32) * NUM_PAIRS + k * 6 + j]);
if (k === 0) sc += 3.2 * this.styleAssist;
if (sc > bestScore) {
bestScore = sc;
bestInt = k;
}
}
const targetMult = (barP % 1.0) > 0.72 ? this.bassIntervals[bestInt] : 1.0;
this.smoothBMult += (targetMult - this.smoothBMult) * 0.10;
const activeOsc = [];
const thMid = (this.audThPhase + effThStep * (N * 0.5)) % 1.0;
let slotWSum = 0;
const slotW = new Float32Array(L_SLOTS);
for (let l = 0; l < L_SLOTS; l++) {
const sc = (l + 0.5) / L_SLOTS;
const ds = ((thMid - sc + 1.5) % 1.0) - 0.5;
slotW[l] = Math.exp(-42.0 * ds * ds);
slotWSum += slotW[l];
}
for (let l = 0; l < L_SLOTS; l++) slotW[l] /= slotWSum;
const raw120 = new Float32Array(NUM_PAIRS);
let rawMean = 1e-4;
for (let d = 0; d < NUM_PAIRS; d++) {
if (this.mode === 'psytrance' && d < 28) continue;
let seq = 0;
for (let l = 0; l < L_SLOTS; l++) seq += Math.abs(this.audSCur[l * NUM_PAIRS + d]) * slotW[l];
const r = seq * 0.70 + Math.abs(this.audS[d]) * 0.30 + this.audBurst[d] * 0.35;
raw120[d] = r;
rawMean += r;
}
rawMean /= (this.mode === 'psytrance' ? (NUM_PAIRS - 28) : NUM_PAIRS);
let envNormSq = 0.55;
for (let d = 0; d < NUM_PAIRS; d++) {
const sp = Math.min(5.0, Math.pow(Math.max(0.0, raw120[d] / rawMean - 1.32), 2.6));
this.oscEnv[d] += (sp - this.oscEnv[d]) * 0.18;
envNormSq += this.oscEnv[d] * this.oscEnv[d];
if (this.oscEnv[d] > 0.015) {
const pan = Math.max(-1.0, Math.min(1.0, this.audS[d] * 4.5 + this.audChord[d] * 2.5));
const inc = this.wModes120[d] * (1.0 + Math.max(-0.1, Math.min(0.1, this.audChord[d] * 0.065)));
const sag = Math.max(0.2, Math.min(1.4, 0.25 + 1.5 * Math.abs(this.audSag[d])));
const pFrac = Math.max(0.0, Math.min(1.0, 0.5 * (1.0 + this.audTemp[d])));
activeOsc.push({
d: d,
inc: inc,
sag: sag,
pFrac: pFrac,
gL: this.oscEnv[d] * 0.5 * (1.0 - pan),
gR: this.oscEnv[d] * 0.5 * (1.0 + pan)
});
}
}
const leadNorm = (0.32 * gate) / Math.sqrt(envNormSq);
const micIn = (inputs[0] && inputs[0][0]) ? inputs[0][0] : null;
if (this.mode === 'accompaniment' && micIn) {
let eBlk = 0;
for (let m = 0; m < NUM_PAIRS; m++) {
let re = this.micRe[m], im = this.micIm[m], magSq = 0;
const c = this.micCRot[m], s = this.micSRot[m], g = this.micGIn[m];
for (let n = 0; n < N; n++) {
const nr = c * re - s * im + g * micIn[n];
const ni = s * re + c * im;
re = nr;
im = ni;
magSq += nr * nr + ni * ni;
}
this.micRe[m] = re;
this.micIm[m] = im;
const mg = Math.sqrt(magSq / N + 1e-8);
this.micSpecEma[m] += (mg - this.micSpecEma[m]) * 0.25;
eBlk += mg;
}
eBlk /= NUM_PAIRS;
const onsetNow = Math.min(3.0, Math.max(0.0, (eBlk - this.micEnergyEma) / (this.micEnergyEma + 5e-4)));
this.micEnergyEma += (eBlk - this.micEnergyEma) * 0.04;
this.micOnset = Math.max(this.micOnset * 0.90, onsetNow);
}
const bInc = this.fRootSmooth * this.smoothBMult * TWO_PI / this.fs;
const hold = 0.5 * (Math.max(0, Math.min(1, this.R_theta)) + gate);
const fb = Math.max(0.10, Math.min(0.65, (0.20 + 0.42 * hold) * gate));
for (let n = 0; n < N; n++) {
const bp = (this.audBarPhase4 + effDlStep * n) % 4.0;
const dlp = bp % 1.0;
const thp = (this.audThPhase + effThStep * n) % 1.0;
const sub8 = (thp * 8.0) % 1.0;
const softAtt = (1.0 - Math.exp(-sub8 * 48.0)) * Math.pow(Math.max(0, Math.sin(Math.PI * sub8)), 0.25);
const stacEnv = softAtt * Math.exp(-sub8 * 6.0);
const swellEnv = Math.sin(Math.PI * sub8) * Math.exp(-sub8 * 1.8);
let wmL = 0.0, wmR = 0.0;
for (let k = 0; k < activeOsc.length; k++) {
const o = activeOsc[k];
this.oscPhases[o.d] = (this.oscPhases[o.d] + o.inc) % TWO_PI;
const ph = this.oscPhases[o.d];
const env = (1.0 - o.pFrac) * stacEnv + o.pFrac * swellEnv;
const sb = o.sag * env;
const w = (Math.sin(ph) * 0.60 + Math.sin(2 * ph) * (0.42 * sb) + Math.sin(3 * ph) * (0.26 * sb * sb)) * env;
wmL += w * o.gL;
wmR += w * o.gR;
}
wmL *= leadNorm;
wmR *= leadNorm;
let foundation = 0.0;
if (this.mode === 'psytrance') {
const isOff = dlp >= 0.235 ? 1.0 : 0.0;
const sc = 0.15 + 0.85 * isOff;
wmL *= sc;
wmR *= sc;
const tk = dlp * beatPeriod;
const phiK = TWO_PI * (this.fRootSmooth * tk + (205.0 / 52.0) * (1.0 - Math.exp(-52.0 * tk)));
const kEnv = Math.exp(-tk * 16.5) * (dlp < 0.24 ? 1.0 : 0.0) * this.smoothKMain;
const kick = Math.tanh(Math.sin(phiK) * kEnv * 2.4) * (0.86 * gate);
const sub4 = (dlp * 4.0) % 1.0;
const tSub = sub4 * (beatPeriod * 0.25);
const bEnv = (1.0 - Math.exp(-sub4 * 55.0)) * Math.exp(-tSub * 32.0) * (sub4 < 0.84 ? 1.0 : 0.0) * isOff * this.smoothBVel;
this.bassPhase = (this.bassPhase + bInc) % TWO_PI;
const fEnv = Math.exp(-tSub * 40.0) * 0.85;
const bWave = Math.sin(this.bassPhase) * 0.58 + Math.sin(2 * this.bassPhase) * (0.42 * (0.35 + fEnv)) + Math.sin(3 * this.bassPhase) * (0.30 * fEnv);
const bass = Math.tanh(bWave * bEnv * 2.3) * (0.76 * gate);
foundation = (kick + bass) * 0.78;
} else if (this.mode === 'accompaniment' && micIn) {
foundation = micIn[n] * (1.0 - this.wetMix * 0.45);
wmL *= (1.0 + 1.5 * this.micOnset);
wmR *= (1.0 + 1.5 * this.micOnset);
}
const r1 = (this.delayPtr - this.tap1 + this.delayLen) % this.delayLen;
const r2 = (this.delayPtr - this.tap2 + this.delayLen) % this.delayLen;
const e1L = this.delayL[r1], e1R = this.delayR[r1];
const e2L = this.delayL[r2], e2R = this.delayR[r2];
this.delayL[this.delayPtr] = Math.tanh(wmL + e1R * fb * 0.65 + e2L * fb * 0.35);
this.delayR[this.delayPtr] = Math.tanh(wmR + e1L * fb * 0.65 + e2R * fb * 0.35);
this.delayPtr = (this.delayPtr + 1) % this.delayLen;
const echoL = e1L * 0.36 + e2L * 0.20;
const echoR = e1R * 0.36 + e2R * 0.20;
const wetScale = this.mode === 'generator' ? 0.85 : this.wetMix;
outL[n] = Math.tanh((foundation + (wmL + echoL) * wetScale) * 1.05) * 0.92;
outR[n] = Math.tanh((foundation + (wmR + echoR) * wetScale) * 1.05) * 0.92;
}
this.audBarPhase4 = (this.audBarPhase4 + effDlStep * N) % 4.0;
this.audThPhase = (this.audThPhase + effThStep * N) % 1.0;
if ((this.tickCounter++ & 7) === 0) {
let chordNorm = 0, sagNorm = 0, tempMean = 0;
const zPast = new Float32Array(NUM_PAIRS);
const zNow = new Float32Array(NUM_PAIRS);
const zFut = new Float32Array(NUM_PAIRS);
for (let d = 0; d < NUM_PAIRS; d++) {
chordNorm += this.audChord[d] * this.audChord[d];
sagNorm += this.audSag[d] * this.audSag[d];
tempMean += this.audTemp[d];
zPast[d] = 0.5 * (this.audSCur[d] + this.audSCur[NUM_PAIRS + d]);
zNow[d] = 0.5 * (this.audSCur[3 * NUM_PAIRS + d] + this.audSCur[4 * NUM_PAIRS + d]);
zFut[d] = 0.5 * (this.audSCur[6 * NUM_PAIRS + d] + this.audSCur[7 * NUM_PAIRS + d]);
}
this.port.postMessage({
type: 'vis',
rDl: this.R_delta,
rTh: this.R_theta,
dlHz: this.smoothDlHz,
gate: this.coherenceGate,
rms: this.rmsUv,
chordNorm: Math.sqrt(chordNorm),
sagNorm: Math.sqrt(sagNorm),
tempMean: tempMean / NUM_PAIRS,
amp120: new Float32Array(this.oscEnv),
temp120: new Float32Array(this.audTemp),
sag120: new Float32Array(this.audSag),
s120: new Float32Array(this.audS),
zPast: zPast,
zNow: zNow,
zFut: zFut
});
}
return true;
}
}
registerProcessor('neuro-pedal-worklet', NeuroPedalWorklet);

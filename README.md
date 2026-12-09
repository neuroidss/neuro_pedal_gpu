# 🧠 NeuroPedal GPU — 100% GPU-Locked Pure-Phase Working Memory & Multi-Style Psytrance Engine

### Compile-First Triton + `CUDAGraph` Pure-Phase `ciPLV` Core (`64 Continuous FIFO Slots × 120 Dipoles × 7 Bands up to 180 Hz @ 500 SPS`), 1-Bit Sign-Matrix `ciPLV` (Bruña 2018), 4 Orthogonal Multiscale Haar Horizons, Zero-cuSOLVER Newton–Schulz Intrinsic Manifold Aligner (Sadtler 2014), 100% Symmetric `Human ↔ Simulator` Control, Cohesive Multi-Style Psytrance (`112–170 BPM`), Verified Live `ADS131M08` SPI Bridge, and Modular Zero-Copy CUDA–OpenGL PBO Visualizer

[![PyTorch](https://img.shields.io/badge/PyTorch-Compile--First_Triton_%7C_CUDAGraph_%7C_CUDA--GL_Interop-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![Policy](https://img.shields.io/badge/Compute-100%25_GPU--Locked_(Zero_CPU_Fallback)-00b4d8.svg)](#1-core-engineering--scientific-invariants)
[![DOI:10.1088/1741-2552/aacfe4](https://img.shields.io/badge/DOI-10.1088%2F1741--2552%2Faacfe4-yellow.svg)](https://doi.org/10.1088/1741-2552/aacfe4)
[![DOI:10.1038/nature13665](https://img.shields.io/badge/DOI-10.1038%2Fnature13665-brightgreen.svg)](https://doi.org/10.1038/nature13665)
[![DOI:10.1016/j.neuron.2013.03.007](https://img.shields.io/badge/DOI-10.1016%2Fj.neuron.2013.03.007-blue.svg)](https://doi.org/10.1016/j.neuron.2013.03.007)
[![DOI:10.1016/j.neuron.2018.09.023](https://img.shields.io/badge/DOI-10.1016%2Fj.neuron.2018.09.023-purple.svg)](https://doi.org/10.1016/j.neuron.2018.09.023)
[![DOI:10.1038/s41562-024-02047-8](https://img.shields.io/badge/DOI-10.1038%2Fs41562--024--02047--8-teal.svg)](https://doi.org/10.1038/s41562-024-02047-8)
[![DOI:10.1523/JNEUROSCI.2220-24.2025](https://img.shields.io/badge/DOI-10.1523%2FJNEUROSCI.2220--24.2025-cyan.svg)](https://doi.org/10.1523/JNEUROSCI.2220-24.2025)
[![DOI:10.1016/j.neuroimage.2025.121437](https://img.shields.io/badge/DOI-10.1016%2Fj.neuroimage.2025.121437-ff6b6b.svg)](https://doi.org/10.1016/j.neuroimage.2025.121437)

---

## 📑 Table of Contents
1. [Core Engineering & Scientific Invariants](#1-core-engineering--scientific-invariants)
2. [Modular Repository Architecture](#2-modular-repository-architecture)
3. [Mathematical Pipeline: Continuous 64-Slot FIFO River, 7 Bands (`1.1–180 Hz`), Sign-Matrix `ciPLV` & 4 Haar Horizons](#3-mathematical-pipeline-continuous-64-slot-fifo-river-7-bands-11180-hz-sign-matrix-ciplv--4-haar-horizons)
4. [Cohesive Multi-Style Psytrance Engine (`112–170 BPM`, 5 Exotic Scales, 4 Bass Grids, Sidechained Pad & Dub Glue)](#4-cohesive-multi-style-psytrance-engine-112170-bpm-5-exotic-scales-4-bass-grids-sidechained-pad--dub-glue)
5. [Modular Zero-Copy CUDA–OpenGL PBO Visualizer, Live Dock & `[D]` Debug Bench](#5-modular-zero-copy-cudaopengl-pbo-visualizer-live-dock--d-debug-bench)
6. [Verified `FreeEEG16-alpha2` BLE-to-LSL Bridge & Live SPI Control](#6-verified-freeeeg16-alpha2-ble-to-lsl-bridge--live-spi-control)
7. [Quick-Start CLI, Hotkeys & Multi-Process Workflow](#7-quick-start-cli-hotkeys--multi-process-workflow)
8. [Scientific Bibliography & Verified DOIs](#8-scientific-bibliography--verified-dois)

---

## 1. Core Engineering & Scientific Invariants

1. **100% GPU-Locked Compile-First Execution (Zero CPU Fallback):**
   `neuro_pedal_gpu.py` strictly requires a CUDA GPU and compiles all fused Triton kernels (`torch.compile(..., fullgraph=True)`) + captures all `torch.cuda.CUDAGraph`s + verifies GPU execution latency (`~150–250 µs` per 64-sample audio quantum) **synchronously before** opening LSL, PortAudio, or the telemetry loop. Even `int32 → µV` ADC scaling runs inside the locked GPU graph.
2. **100% Pure-Phase Coherence (`ciPLV`) & Working Memory Embeddings Only:**
   All resonator outputs are normalized strictly onto the unit circle $P = Z/|Z|$ (or 1-bit quadrant signs in `Sign-ciPLV` mode). Zero amplitude ($\mu\text{V}$) or scalar band-power gating is used anywhere in the control or synthesis path.
3. **Single Universal Currency (`Human Brain ↔ Simulator` Symmetry):**
   Both live EEG (`CanonicalJEPAWMCore`) and the autonomous simulator (`BlindHeterarchySolver`) emit the **exact same `[64 × 120]` continuous pure-phase FIFO river** on $\mathbb{S}^{119}$, decoded through the **exact same 12-axis Newton–Schulz Intrinsic Manifold aligner** (*Sadtler et al., 2014*) with zero simulator cheats and zero handicaps on the user.
4. **Strict Scientific Data Integrity & Verified Silicon Truth:**
   Raw 24-bit ADC samples from `FreeEEG16-alpha2` are **never clipped, clamped, or altered** in ingestion or the oscilloscope. `direct_ble_to_lsl.py` reads back actual `ADS131M08` silicon registers (`0x03`, `0x04`, `0x05`, `0x08`, `0x09`) before publishing the LSL `StreamOutlet` and writes verified hardware truth to `/dev/shm/freeeeg_hw_state.json` (`chmod 0600`), with live `PGA` and `250 ↔ 500 SPS` auto-sync inside the GPU engine without restarting.
5. **Cohesive Musical Output (No Artificial Audio Mangling):**
   Cognitive narrowness or breadth is reflected musically through **compositional breadth and structural evolution**, never through broken pitch or ugly audio distortion. The synthesizer always plays cohesive, in-key, studio-glued Psytrance.

---

## 2. Modular Repository Architecture

| File | Responsibility |
| :--- | :--- |
| **`neuro_wm_geometry.py`** | Physical 26-mm `FreeEEG16-alpha2` coordinates (`16 active + REF + GND` → 136 dipoles), Discrete Hodge Decomposition (`15 Gradient + 105 Curl`), 7-band / 56-resonator / 64-slot constants, causal Notch biquad builder, Toroidal RDM bank, and per-slot SLERP `sblend_norm_preserving`. |
| **`neuro_wm_core_universal.py`** | **`CanonicalJEPAWMCore`**: Unaltered raw ADC preservation, live CUDAGraph-safe `set_eeg_fs(250/500)` and `set_sign_matrix_mode()`, 7-band pure-phase `ciPLV` (including Band 6 `108–180 Hz` gated by pure-phase Theta-locking at `500 SPS`), crisp **64-slot continuous FIFO river (`32 slots/s = 2.0 s`)**, and pure-phase velocity-consistency $R_{\text{WM}}$. |
| **`neuro_wm_emulator.py`** | **`BlindHeterarchySolver`** & **`PsytranceHeterarchyWorld`**: Symmetric multiscale pure-phase `[64 × 120]` FIFO river navigator (`12` incommensurate timescales from `48 s` down to `0.19 s`) matching `CanonicalJEPAWMCore` 1-to-1. |
| **`neuro_noise_basis.py`** | **`SpectralStochasticBasisGPU`**: 32 disjoint orthonormal spectral noise strips (`2.4–16.5 kHz`) + spherical `Stochastic ↔ 120-D WM` replacer (`0%` PRNG at `stochastic = 0.0`). |
| **`neuro_dsp_engine.py`** | **`GPUCoherentNeuroPedal`**: 4 orthogonal Haar horizons, zero-cuSOLVER **1-step Newton–Schulz Intrinsic Manifold aligner (`W_4x3x120`)**, adaptive per-axis variance normalization, and cohesive multi-style Psytrance synthesizer (Kick, 4-pattern Bass, 3-voice Sidechained Psy-Pad, In-Key 303 Acid, Hocket Forest FM, Tempo-Synced Dotted-8th Stereo Dub Delay). |
| **`neuro_pedal_gpu.py`** | Compile-first 100% GPU-locked host: synchronous Triton + `CUDAGraph` build & latency benchmark, LSL/Serial I/O with auto-reconnect on `250 ↔ 500 SPS` switches, live `/dev/shm/freeeeg_hw_state.json` `PGA + SPS` sync, self-healing Linux PipeWire blocking-write audio fallback, live hotkeys, and VRAM CUDA-IPC bus publisher. |
| **`neuro_vis_gl.py`** | 100% GPU GLSL 330 Core Zero-Copy CUDA–OpenGL PBO bridge (`_TinyCudaGLBridge`), smooth 60 FPS continuous-river `TinyVRAMStatePacker` (no teleporting cursor), and `ZeroCopyGLWidget`. |
| **`neuro_vis_debug.py`** | **`EEGDebugBenchWidget`** (`[D]`): Unclipped 16-channel raw oscilloscope, live `1–180 Hz` Log-PSD spectrum, 6 pure-phase unit-circle band waves, and 8 live Intrinsic Manifold axis bars. |
| **`neuro_wm_visualizer.py`** | Main PyQt6 window combining `ZeroCopyGLWidget`, `EEGDebugBenchWidget`, and the live control dock (`SimCap`, `C-Floor`, `Sim↔Brain`, `Stoch`, `Wet`, `Auto-C`, `Sign-ciPLV`, and verified hardware SPI controls over UDP `:19816`). |
| **`direct_ble_to_lsl.py`** | Multi-device BLE-to-LSL bridge for `FreeEEG16-alpha2`: verifies `ADS131M08` silicon registers before creating/updating LSL `StreamOutlet` with exact verified `SPS`, listens on UDP `127.0.0.1:19816`. |
| **`neuro_vram_bus.py` & `neuro_style_priors.py`** | Zero-copy VRAM CUDA-IPC shared bus and 7-octave modal resonator bank for guitar/mic accompaniment mode. |
| **`sim_freeeeg16_columns.py`** | Biophysical 26-mm forward model & SVD spatial rank / Hodge decomposition / $SO(2)$ rotation-invariance audit. |

---

## 3. Mathematical Pipeline: Continuous 64-Slot FIFO River, 7 Bands (`1.1–180 Hz`), Sign-Matrix `ciPLV` & 4 Haar Horizons

1. **Continuous 64-Slot FIFO River (Zero 4-Block Walls, Zero Diffusion):**
   All active pure-phase `ciPLV` bands merge into one unit-sphere embedding $\mathbf{u}_{\text{now}} \in \mathbb{S}^{119}$ which advances smoothly through a **64-slot FIFO river at `32 slots/sec` (`2.0 s` full bar)** using CUDAGraph-safe integer shifts (zero numerical blurring, zero artificial 4-slot Theta bottleneck).
2. **Live `250 ↔ 500 SPS` Switching & Band 6 (`108–180 Hz`):**
   Switching the chip to `500 SPS` automatically updates all GPU resonator/notch buffers in-place (without recapturing `CUDAGraph`) and enables **Band 6 (`108–180 Hz`, `22 ms` short burst window)** gated strictly by **pure-phase Theta-locking** (*Canolty et al., 2006*) to isolate neural high-gamma from uncorrelated EMG.
3. **Toggleable 1-Bit Sign-Matrix `ciPLV` (*Bruña et al., 2018*):**
   Press `[s]` (or click `Sign-ciPLV` in the GUI) to switch live inside the running `CUDAGraph` between exact `float32 ciPLV` and **1-bit quadrant sign-matrix `ciPLV`** ($\mathbf{S} = (\operatorname{sgn}(\text{Re}) + i\operatorname{sgn}(\text{Im}))/\sqrt{2}$, zero multipliers for `Tang 20K FPGA` parity).
4. **4 Orthogonal Multiscale Haar Horizons → 12 Intrinsic Axes:**
   From the single continuous river `M_agent_64x120`, the synthesizer extracts 4 mutually orthogonal temporal scales (`h0`: `2.0 s` bar macro; `h1`: `1.0 s` half-bar velocity; `h2`: `0.5 s` beat motif; `h3`: `~100 ms` micro-innovation) and projects them through a **1-step Newton–Schulz orthonormal Oja aligner** (`W_4x3x120`, 5 µs, zero cuSOLVER/QR freeze!) into 12 variance-normalized coordinates `z_12`.

---

## 4. Cohesive Multi-Style Psytrance Engine (`112–170 BPM`, 5 Exotic Scales, 4 Bass Grids, Sidechained Pad & Dub Glue)

Every musical element is co-steered by the 12 pure-phase Intrinsic Manifold coordinates `z[0..11]`:
* **`z[0]` — Subgenre & Tempo (`112–170 BPM`):** Continuous DJ pitch-fader glide across **Psybient (`112–124`)**, **Progressive (`128–136`)**, **Goa / Full-On (`138–146`)**, **Forest / DarkPsy (`148–158`)**, and **Hi-Tech (`160–170`)**.
* **`z[1]` — Breakdowns & Drops:** Smoothly pulls out kick & bass while swelling a **3-voice detuned, sidechained Psy-Pad** locked to the active chord.
* **`z[2]` — 4 Authentic Psytrance Bass Grids:** Rolling 16th (`K-B-B-B`), Progressive Offbeat, Tribal Gallop, and Syncopated Dark/Hi-Tech switched cleanly on bar boundaries.
* **`z[3], z[4]` — Unified Root (`F#1..B1`) & 5 Exotic Scales:** `Hijaz / Phrygian Dominant`, `Phrygian Dark`, `Hungarian Minor`, `Hirajoshi`, and `Dorian` shared simultaneously by Kick fundamental, Bass, Pad, 303 Acid, and Forest FM (100% harmonic glue).
* **`z[5..10]` — In-Key 303 Acid & Hocket Forest Call-and-Response:** Step-latched to exact scale degrees with real musical rests, legato 303 slides, octave harmonic FM on 303, and consonant 5th FM on the Forest counter-voice firing strictly in the 303's gaps.
* **`z[11]` — Tempo-Synced Dotted-8th Stereo Ping-Pong Dub Delay (`0.75 * beat`):** High-passed (`>185 Hz`) and kick-sidechained stereo delay fusing all leads, pads, and 32-band spectral hats into one cohesive psychedelic space.

---

## 5. Modular Zero-Copy CUDA–OpenGL PBO Visualizer, Live Dock & `[D]` Debug Bench

* **Default View (`neuro_vis_gl.py`):** Copies the `[42 × 120]` VRAM state texture Device-to-Device (`cuMemcpyDtoDAsync_v2`) into OpenGL `GL_R32F`, rendering the 26-mm `FreeEEG16-alpha2` patch (`16 active + REF + GND`), 120-dipole web, 120 polar rays, smooth 60 FPS Bezier arc, anti-aliased `32 × 120` continuous WM river, `16 × 16` RDM, and `4 × 4` temporal Gram matrix.
* **`[D]` Debug Bench (`neuro_vis_debug.py`):** Unclipped 16-channel raw EEG oscilloscope, live `1–180 Hz` Log-PSD spectrum (highlighting `108–180 Hz` at `500 SPS`), 6 pure-phase unit-circle band waves, and **8 live Intrinsic Manifold axis bars**.
* **Control Dock (`[C]`):** Live VRAM-bus sliders (`SimCap`, `C-Floor`, `Sim↔Brain`, `Stoch`, `Wet`), toggles (`Auto-C`, `Sign-ciPLV`), presets, and live hardware SPI selectors (`PGA`, `250/500 SPS`, `MUX`, `DCBlk`).

---

## 6. Verified `FreeEEG16-alpha2` BLE-to-LSL Bridge & Live SPI Control

`direct_ble_to_lsl.py` connects over BLE, verifies actual `ADS131M08` silicon registers before creating the LSL `StreamOutlet` with the true `SPS`, listens for live GUI hardware commands on UDP `127.0.0.1:19816`, recreates the LSL outlet cleanly if `SPS` changes (with automatic reconnect in `neuro_pedal_gpu.py`), and publishes verified chip state to `/dev/shm/freeeeg_hw_state.json` (`0600`).

---

## 7. Quick-Start CLI, Hotkeys & Multi-Process Workflow

```bash
# Terminal 1 (Optional with FreeEEG16 hardware) — Verified BLE-to-LSL Bridge:
python3 direct_ble_to_lsl.py

# Terminal 2 — 100% GPU-Locked Compile-First Psytrance Engine (with live EEG via LSL, or --eeg-source sim):
python3 neuro_pedal_gpu.py --mode psytrance --eeg-source lsl --publish-vram-bus
# Tip: --compile is ON by default (compiles Triton + CUDAGraph first before starting audio).
#      Pass --no-compile for <1s CUDAGraph-only startup, or --sign-ciplv for 1-bit Sign-Matrix ciPLV.

# Live Keyboard Hotkeys in Terminal 2:
#   z / x     : Simulator WM Breadth (SimCap ±5%)
#   c / v     : Complexity Floor (C-Floor ±0.25)
#   a         : Toggle Auto-Complexity (ON / LOCK)
#   s         : Toggle 1-Bit Sign-Matrix ciPLV vs float32 ciPLV (live inside CUDAGraph!)
#   [ / ]     : Sim <-> Brain Mix (±5%)
#   , / .     : Stochastic <-> Deterministic WM (±0.05)
#   0 / 5 / 9 : Presets (0% Sim | 50% Co-Pilot | 100% Pure Brain, 0% PRNG)
#   d         : Toggle live 16-channel per-electrode µV RMS printout

# Terminal 3 — Modular 60 FPS Zero-Copy GPU Visualizer + Live Control Dock + [D] Debug Bench:
python3 neuro_wm_visualizer.py --fps 60
# Keys in Visualizer: [D] Debug Bench | [C] Control Dock | [H] HUD | [1/2/3] Palettes | [F] Fullscreen
```

---

## 8. Scientific Bibliography & Verified DOIs

1. **Bruña, R., Maestú, F., & Pereda, E. (2018).** *Phase Locking Value revisited: teaching new tricks to an old dog.* J. Neural Eng., 15(5), 056011. https://doi.org/10.1088/1741-2552/aacfe4
2. **Sadtler, P. T., Quick, K. M., Golub, M. D., Chase, S. M., Ryu, S. I., Tyler-Kabara, E. C., Yu, B. M., & Batista, A. P. (2014).** *Neural constraints on learning.* Nature, 512, 423–426. https://doi.org/10.1038/nature13665
3. **Lisman, J. E., & Jensen, O. (2013).** *The θ–γ neural code.* Neuron, 77(6), 1002–1016. https://doi.org/10.1016/j.neuron.2013.03.007
4. **Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018).** *Working Memory 2.0.* Neuron, 100(2), 463–475. https://doi.org/10.1016/j.neuron.2018.09.023
5. **Hawkins, J., Leadholm, N., & Clay, V. (2025/2026).** *The Thousand Brains Theory 2.0: An Extension for the Long-Range Connections of the Neocortical Heterarchy.* arXiv:2507.05888. https://doi.org/10.48550/arXiv.2507.05888
6. **Ding, N., Melloni, L., Zhang, H., Tian, X., & Poeppel, D. (2016).** *Cortical tracking of hierarchical linguistic structures in connected speech.* Nature Neuroscience, 19(1), 158–164. https://doi.org/10.1038/nn.4186
7. **Fan, Y., Wang, M., Ding, N., & Luo, H. (2024).** *Two-dimensional neural geometry underpins hierarchical organization of sequence in human working memory.* Nature Human Behaviour, 8, 2150–2163. https://doi.org/10.1038/s41562-024-02047-8
8. **Chen, J., Zhang, C., Hu, P., Min, B., & Wang, L. (2024).** *Flexible control of sequence working memory in the macaque frontal cortex.* Neuron, 112(20), 3502–3514. https://doi.org/10.1016/j.neuron.2024.07.024
9. **Yang, B., & Yu, S. (2026).** *Orthogonal-rotational dynamics supports efficient encoding and updating for streaming information in working memory.* J. Neurosci., 46(3), e2220242025. https://doi.org/10.1523/JNEUROSCI.2220-24.2025
10. **Canolty, R. T., et al. (2006).** *High gamma power is phase-locked to theta oscillations in human neocortex.* Science, 313(5793), 1626–1628. https://doi.org/10.1126/science.1128115
11. **Palva, J. M., Monto, S., Kulashekhar, S., & Palva, S. (2010).** *Neuronal synchrony reveals working memory networks and predicts individual memory capacity.* PNAS, 107(16), 7580–7585. https://doi.org/10.1073/pnas.0913113107
12. **Makarova, M., Fedosov, N., Nekrasova, J., & Ossadtchi, A. (2025).** *Hardware-enabled low latency rhythmic brain state tracking for brain stimulation applications (HarPULL).* NeuroImage, 319, 121437. https://doi.org/10.1016/j.neuroimage.2025.121437
13. **Luo, C., & Ester, E. F. (2025).** *Traveling waves link human visual and frontal cortex during working memory–guided behavior.* PNAS, 122(30), e2415573122. https://doi.org/10.1073/pnas.2415573122
14. **Han, H.-B., Brincat, S. L., Buschman, T. J., & Miller, E. K. (2026).** *Working memory readout varies with frontal theta rhythms.* Neuron, 114, 1–8. https://doi.org/10.1016/j.neuron.2025.09.031
15. **Gao, R., van den Brink, R. L., Pfeffer, T., & Voytek, B. (2020).** *Neuronal timescales are functionally dynamic and shaped by cortical microarchitecture.* eLife, 9, e61277. https://doi.org/10.7554/eLife.61277
16. **Capilla, A., et al. (2022).** *The natural frequencies of the resting human brain: An MEG-based atlas.* NeuroImage, 258, 119373. https://doi.org/10.1016/j.neuroimage.2022.119373
17. **Dickey, C. W., et al. (2022).** *Widespread ripples synchronize human cortical activity during sleep, waking, and memory recall.* PNAS, 119(28), e2107797119. https://doi.org/10.1073/pnas.2107797119
18. **Bieri, K. W., Bobbitt, K. N., & Colgin, L. L. (2014).** *Slow and fast gamma rhythms coordinate different spatial coding modes in hippocampal place cells.* Neuron, 82(3), 670–681. https://doi.org/10.1016/j.neuron.2014.03.013


# EdgeSentinel — UDCAT

An Uncertainty-Driven Compute-Adaptive Tracking (UDCAT) reference implementation for continuous visual tracking on resource-constrained MCUs. The system targets the OpenMV H7 Plus / STM32H743 (Cortex-M7 @ 480MHz, no NPU) and performs high-frequency continuous target tracking with purely classical CV plus Kalman filtering, emitting a frozen UART triplet `(cx_offset, detected, area)`.

[中文版](README.md)

---

## Table of Contents

- [1. Core Problem](#1-core-problem)
- [2. Method: the UDCAT Closed Loop](#2-method-the-udcat-closed-loop)
- [3. System Architecture and Data Flow](#3-system-architecture-and-data-flow)
- [4. Repository Layout](#4-repository-layout)
- [5. Quick Start](#5-quick-start)
- [6. OpenMV Device Tools](#6-openmv-device-tools)
- [7. Configuration](#7-configuration)
- [8. Datasets](#8-datasets)
- [9. Experiments and Results](#9-experiments-and-results)
- [10. Academic Integrity](#10-academic-integrity)
- [11. License](#11-license)

---

## 1. Core Problem

An MCU does not have enough compute to run expensive visual processing every frame: a deep detector measures about 1.5FPS (664ms/frame) on the target platform, far below the frame rate required for continuous tracking. Meanwhile, target-state uncertainty changes over time — an occluded, fast-manoeuvring, or out-of-view target needs more search effort, while a stably visible target can be served by a cheap small-window track.

UDCAT models continuous tracking as a closed loop **`State → Uncertainty → Compute → Observation → State`**: state uncertainty drives an adaptive allocation of visual compute, and observations write back to the state. The system is a closed-loop controller, not a fixed visual pipeline.

Design points:

- **Zero deep-learning inference**: the real-time chain is pure classical CV plus Kalman filtering — no NPU, no model inference, satisfying the high-frequency real-time constraint.
- **Compute is a budget**: each frame selects the visual action with the highest benefit per unit cost within a fixed budget.
- **Robust and self-recovering**: multi-candidate association resists background clutter; progressive reacquisition lets the system recover its trajectory after brief failures.
- **Fully calibratable offline**: the core has zero training cost; the benefit/cost decision table is calibrated offline from real-device data, and the board only needs table lookup and light arithmetic.
- **Frozen output contract**: a fixed triplet `(cx_offset, detected, area)` emitted as a 7-byte UART frame for a downstream STM32 control loop.

## 2. Method: the UDCAT Closed Loop

```text
State → Uncertainty → Compute → Observation → State
```

| Stage | Definition |
|---|---|
| State | Target state `s_t = (cx, cy, vx, vy, area, signature)` maintained by an adaptive Kalman filter |
| Uncertainty | Target uncertainty `U_t ∈ [0,1]` from position covariance, motion abruptness, observation confidence, and consecutive no-observation extent |
| Compute | Visual action `a_t ∈ {local, expanded, enhanced, global}` selected by benefit per unit cost |
| Observation | Candidate observations `z_t` generated inside the predicted ROI and associated back into the state |

### Core formulas

- State uncertainty: `U_t = 0.5·(1 − sharpness) + 0.5·entropy`
- Compute-action selection: `a* = argmax E[ΔU(a | U_t)] / C(a)`, subject to `C(a) ≤ B_t`
- Adaptive measurement noise: `R_t = R_base·(1 + k_R·U_t)`
- Progressive-reacquisition search radius: `r_t = k·√tr(P) + λ_v·‖v‖ + λ_l·N_lost`

### Three contributions

1. **Uncertainty-driven compute-adaptive tracking framework**: a closed loop between state uncertainty, visual search complexity, and compute budget, selecting the visual processing level by a benefit/cost criterion ([compute/action_selector.py](src/udcat/compute/action_selector.py)).
2. **Uncertainty-aware multi-candidate association**: fuses motion prediction, NIS, color, scale, and shape evidence into state estimation, with observation-source weights adapted to the current state ([association/multi_candidate.py](src/udcat/association/multi_candidate.py)).
3. **Prediction-uncertainty-driven progressive reacquisition**: progressively expands the search region by covariance, motion, and no-observation time, recovering from short-term degradation before global reacquisition ([reacquisition/progressive.py](src/udcat/reacquisition/progressive.py)).

## 3. System Architecture and Data Flow

```text
Camera capture → CV candidates in predicted ROI (HSV segmentation/contours/area)
→ multi-feature association (NIS gating + dynamic position/motion/scale/appearance weights + identity)
→ adaptive Kalman state update → output (cx_offset, detected, area) → UART → STM32
→ progressive reacquisition on loss (search radius grows with covariance/velocity/lost time)
```

Module dependencies form a DAG: `perception → association → tracking → symbolic → decision → output`, with `compute` and `reacquisition` attached to the loop.

## 4. Repository Layout

### PC-side algorithm core (`src/udcat/`)

| Subpackage | Responsibility | Key symbols |
|---|---|---|
| `core` | types/constants/config/logging/state/uncertainty/data collection | `TrackEstimate`, `Uncertainty`, `config.py`, `types.py` |
| `perception` | classical-CV candidate generation (HSV/morphology/contours/area/scoring) | `area_estimator`, `color_score`, `shape_score`, `cv_fallback` |
| `association` | multi-candidate association: NIS gating + dynamic weights + identity | `Candidate`, `MultiCandidateAssociator` |
| `tracking` | adaptive Kalman (NSA-KF) + gating + occlusion extrapolation | `AdaptiveKalmanFilter`, `gating.py`, `nsa_gating.py` |
| `compute` | compute-action selector (contribution 1) | `ComputeAction`, `ComputeActionSelector` |
| `reacquisition` | progressive reacquisition (contribution 3) | `ReacquisitionStage`, `ProgressiveReacquisition` |
| `symbolic` | five-dimension discretization + STL rules R1-R7 + fusion | `rules.py`, `fusion.py`, `target_switch.py`, `discretize*.py` |
| `decision` | five-layer filtering + FSM + APF avoidance | `five_layer_filter.py`, `fsm.py`, `apf.py` |
| `output` | UART output (frozen protocol) | `UARTProtocol`, `FrameEncoder` |
| `calibration` | red-ball HSV/rule-threshold calibration + NIS consistency + KF params | `calibrate_red_hsv.py`, `calibrate_r.py`, `nis_consistency.py` |
| `pipeline.py` | UDCAT top-level orchestration | `UDCATPipeline`, `PipelineConfig`, `ACTION_MAX_RADIUS` |

### Firmware (`firmware/openmv/`, MicroPython, no numpy)

| File | Responsibility |
|---|---|
| `main.py` | entry point (RUN_MODE/SCENARIO/MODE config) |
| `mini_pipeline.py` | numpy-free embedded pipeline: `MiniKF` (4-state CV KF) / `MiniKF_CA` (6-state second-order KF) / `MiniRules` (R1-R7) / `fuse` |
| `hybrid_tracker.py` | CV tracker (ROI blob + dynamic identity signature) |
| `data_collector.py` | data-collection framework (CV-only measurements) |
| `camera.py` / `board_config.py` / `uart_protocol.py` | camera / board config (incl. HSV thresholds) / frozen UART protocol |
| `scenarios.py` / `heartbeat.py` / `real_main.py` | scenarios and GT / heartbeat / CV-only prototype |
| `record_sequence.py` / `calib_collect.py` / `visualize_main.py` | sequence recording / calibration collection / visualization |

### Tools and experiments

| Directory | Responsibility |
|---|---|
| `tools/device/` | device ops: `openmv_repl.py` (probe/ls/cmd/run/deploy), `openmv_mcp.py` |
| `tools/capture/` | capture and visualization: `openmv_capture.py` (VCP), `openmv_live.py` (web recording), `grab_frame.py`, `openmv_frame/video.py` |
| `tools/parsing/` | parsing: `sd_parser.py` (frame.bin → CSV/JSONL), `read_sd_frames.py` |
| `tools/deployment/` | deployment: `deploy_modules.py`, `deploy_firmware.py`, `build_bundle.py` |
| `tools/validation/` | cross-platform smoke test `cross_platform_test.py` |
| `experiments/` | experiments: `runner.py` (grid), `realdata.py` (real-trajectory replay), `storage.py` (atomic 6-file contract), `analyze_grid.py`, `plot_paper.py` + `plot_style.py` (9 paper figures) |
| `configs/` | `thresholds.yaml` (versioned runtime parameters), `experiments.yaml` |
| `figures/` | paper figure set (vector PDF + 300dpi PNG) |
| `tests/` | 182 unit/integration/compatibility/regression tests |

## 5. Quick Start

Requirements: Python 3.11+; a conda environment is recommended (the project dev env is `torchenv`).

```bash
# Install the PC-side development package (including the plotting extra)
python -m pip install -e ".[dev,vision,plot]"

# Full test suite
python -m pytest -q

# Render the 9 paper figures (output to figures/)
PYTHONPATH=src python -m experiments.plot_paper

# Run the real-trajectory replay ablation grid (B0-B6/Full)
PYTHONPATH=src python -m experiments.realdata --data-dir data/ball_video \
  --experiments b0_blob,b1_blob_kalman,b2_association,b3_identity,b4_adaptive_roi,b5_progressive_reacquisition,full_udcat \
  --budgets 20.0 --scenarios smooth,occlusion,mixed --seeds 42
```

## 6. OpenMV Device Tools

Override the default serial port with the `OPENMV_PORT` environment variable (COM9 on the real device).

```bash
# probe / list / run arbitrary code / run a script / stop
OPENMV_PORT=COM9 python tools/device/openmv_repl.py probe
OPENMV_PORT=COM9 python tools/device/openmv_repl.py ls [/flash]
OPENMV_PORT=COM9 python tools/device/openmv_repl.py cmd '<code>'
OPENMV_PORT=COM9 python tools/device/openmv_repl.py run <script.py> [seconds]
OPENMV_PORT=COM9 python tools/device/openmv_repl.py stop

# Deploy firmware modules to /flash/lib/
OPENMV_PORT=COM9 python tools/deployment/deploy_modules.py
# Build a deployable /flash layout (main.py + lib/)
python tools/deployment/deploy_firmware.py --board <OpenMV drive letter>

# Data capture: SD-card recording (RUN_MODE=collect) → sd_parser to CSV/JSONL
# Data capture: VCP direct transfer (board prints hex, PC decodes)
python tools/capture/openmv_capture.py <out.bin> [seconds] <module...> <entry.py>

# Sequence recording + live visualization (web acquisition platform)
python tools/capture/openmv_live.py [port] [res] [host]
```

On-device runtime config (`firmware/openmv/main.py` header): `RUN_MODE` (heartbeat/debug/collect), `SCENARIO` (smooth/occlusion/noise/switch/mixed), `MODE` (synthetic/real), `RUN_ID`, `PRINT_EVERY`.

## 7. Configuration

`configs/thresholds.yaml` is the single source of truth (native OpenCV scales, 0-255/0-180). Main sections:

| Section | Key keys (example) | Description |
|---|---|---|
| `cv_supplement` | `hsv_s_min: 40`, `hsv_v_min: 40`, `roi_size: 40` | red-ball HSV thresholds (calibrated), morphology kernels, edge-fallback thresholds |
| `tracking` | `R_base: 32.0`, `k_R: 2.0`, `tau_g: 15.0` | adaptive measurement noise, NIS gate (real-device calibrated) |
| `symbolic` | `J_max: 60`, `W_max: 20`, `eps_reacq: 150` | max inter-frame jump, occlusion window, reacquisition tolerance (calibrated) |
| `udcat.compute` | `budget_ms: 20.0`, `costs_ms: {local:1, expanded:3, enhanced:8, global:15}` | compute budget and action costs |
| `udcat.reacquisition` | `radius_gain: 2.5`, `velocity_gain: 1.0`, `lost_gain: 6.0` | progressive-reacquisition radius gains |
| `decision` / `apf` | `conf_threshold_low/mid`, `attractive/repulsive_gain` | confidence tiers and avoidance gains |

Annotated dead keys (editing config has no effect, see in-file comments): `Q_diag`, `P_initial_diag` (hard-coded in state_model), `W_confirm` (no implementation), `delta_a_grow/delta_a_shrink` (stable/burst only).

## 8. Datasets

| Dataset | Location | Size | Use |
|---|---|---|---|
| Red-ball static images | `data/ball_dataset/` | 1000 images (3072×4096, 6 scenarios) | HSV calibration, perception robustness |
| Real-device sequences | `data/ball_video/` | 1033 frames (5 runs, rolling-ball GT trajectories) | tracking rate, recovery time, ablations |

Static-image scenarios: `p1_occlusion`(400) / `p2_red_clutter`(200) / `p3_motion_blur`(200) / `p4_scale_edge`(120) / `p5_multi_light`(60) / `p6_static_ref`(20).

Datasets are local research assets and are not distributed with the repository (see `.gitignore`).

## 9. Experiments and Results

All figures live in [figures/](figures/) (vector PDF + 300dpi PNG); the rendering script is `experiments/plot_paper.py`, and the data contract is `experiments/storage.py`. The headline numbers below can be reproduced from the stdout audit printed by `python -m experiments.plot_paper`.

### 9.1 Ablation (B=20ms design budget, 60 runs per stage)

| Stage | Track retention | RMSE (px) | Mean uncertainty |
|---|---|---|---|
| B0 max blob | 0.947 | 54.2 | 0.500 |
| B1 +KF | 0.947 | 55.5 | 0.500 |
| B2 +association | 0.388 | 13.95 | 0.249 |
| B3 +identity | 0.372 | 11.00 | 0.274 |
| B4 +adaptive ROI | 0.820 | 6.37 | 0.158 |
| B5 +progressive reacq. | 0.884 | 5.62 | 0.150 |
| Full UDCAT | 0.869 | 5.77 | 0.151 |

B0/B1 retain well but with huge error — they lock onto a background distractor rather than the target. UDCAT components successively fix this: association drops the error to 11-14px but loses the track; identity and progressive reacquisition restore retention to 0.87-0.88 while keeping the low error. Paired Wilcoxon on RMSE between B0 and Full gives p=5.3e-14.

### 9.2 Budget sensitivity (contribution 1)

| Budget | RMSE (px) | Retention | Lost frames | Compute cost (ms) |
|---|---|---|---|---|
| 5 ms | 8.60 | 0.715 | 70.5 | 2.0 |
| 10 ms | 5.77 | 0.869 | 27.9 | 2.15 |
| 15 ms | 5.77 | 0.869 | 27.9 | 2.15 |
| 20 ms | 5.77 | 0.869 | 27.9 | 2.15 |

At B=5 the budget starves the selector, the search radius is capped by `ACTION_MAX_RADIUS`, and reacquisition fails; at B≥10 the selector reaches value-optimality with the cheapest action (local, 2ms) and metrics saturate. Mechanism-level evidence is in fig8/fig9 (same occluded trajectory: B=5 never recovers, B=10 grows its radius from 15px to 30px and recaptures).

### 9.3 Scenario robustness (Full UDCAT @ B=20)

| Scenario | Track retention | RMSE (px) |
|---|---|---|
| Smooth | 0.991 | 4.34 |
| Switch | 0.959 | 4.35 |
| Occlusion | 0.893 | 5.05 |
| Mixed | 0.861 | 5.27 |
| Noise | 0.642 | 9.84 |

### 9.4 NIS calibration and Kalman parameters

On 1312 real-device rolling-ball frames (`data/real_collect/calib_000809.jsonl`): the constant-velocity model has NIS p95 ≈ 15, so the gate is relaxed from the theoretical `χ²₀.₉₅(2)=5.991` to 15, and `R_base` is calibrated from 8 to 32. Under pushed-ball dynamics the χ² consistency rate plateaus around 0.73 (honestly reported: the 0.9 target is unattainable because a push is a velocity impulse, not a stationary process).

The second-order model `MiniKF_CA` (6-state CA-KF) is implemented and tested (after fixing F·P·F^T and the covariance unpacking): gate-pass rate 0.767 vs 0.757 for CV, median |estimate−measurement| 2.02 vs 8.65px — CA is no worse and better on the headline metrics, but the PC-side ablation grid keeps CV as the default; CA is available for smoother motion (real-car straight segments).

### 9.5 Perception benchmark

On the 6 red-ball static scenarios (20-30 images each): mean candidates 2.9-6.8; only the multi-light scenario (p5) has an empty-frame rate of 13% (a physical limit of HSV color segmentation); all other scenarios have 0%.

## 10. Academic Integrity

- **Zero NN inference in the real-time chain**: neural networks (ST-YOLOXn etc.) never enter the real-time loop (archived to `archive/`).
- **Frozen output interface**: `(cx_offset, detected, area)` + 7-byte UART frame; `output/uart.py` is marked FROZEN.
- **Experiment honesty**: the replay experiments in `realdata.py` use scripted proxy trajectories (proxy labels, not human GT) but with measurement statistics from real-device data; papers must label this honestly. NIS consistency and calibration numbers are reported as measured, with no conclusions beyond the evidence.
- **No data leakage**: calibration and evaluation sets are kept separate (enforced by the `storage.py` contract).
- Full engineering conventions: `docs/project-management.md`; method design: `docs/udcat-method.md`.

## 11. License

[MIT License](LICENSE), Copyright (c) 2026 [Lycorius03](https://github.com/Lycorius03).

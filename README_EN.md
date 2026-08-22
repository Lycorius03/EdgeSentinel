# EdgeSentinel — UDCAT

**Uncertainty-Driven Compute-Adaptive Tracking (UDCAT)**: a reference implementation for high-frequency continuous visual target tracking on a 480MHz MCU without an NPU, using **zero deep-learning inference**.

> Core loop: `State → Uncertainty → Compute → Observation → State`. Treat compute as a budget and target uncertainty as the signal — each frame picks the visual action with the highest uncertainty reduction per unit cost within a fixed budget.

[中文版](README.md)

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-OpenMV_H7_Plus%20%2F%20STM32H743-important?style=flat-square)
![Inference](https://img.shields.io/badge/Inference-Zero_NN%20(CV%20only)-green?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-182%20passing-success?style=flat-square)

---

## Table of Contents

- [Overview](#overview)
- [1. Background and Motivation](#1-background-and-motivation)
- [2. Problem Statement](#2-problem-statement)
- [3. Method](#3-method)
- [4. System and Implementation](#4-system-and-implementation)
- [5. Experiments](#5-experiments)
- [6. Parameter Calibration](#6-parameter-calibration)
- [7. Reproducibility](#7-reproducibility)
- [8. Limitations and Honesty](#8-limitations-and-honesty)
- [9. Repository Layout](#9-repository-layout)
- [10. Quick Start](#10-quick-start)
- [11. Citation](#11-citation)
- [12. License](#12-license)

---

## Overview

Real-time continuous visual target tracking on a resource-constrained MCU (OpenMV H7 Plus / STM32H743, Cortex-M7 @ 480MHz, no NPU, ~1MB SRAM) has long been bottlenecked by the compute cost of deep detectors: ST-YOLOXn runs at ≈1.5FPS (664ms/frame) on the target platform, far below the frame rate continuous tracking requires, and its weights do not fit the MCU's memory and compute budget.

This project proposes **UDCAT (Uncertainty-Driven Compute-Adaptive Tracking)**, which models target tracking as a closed-loop controller `State → Uncertainty → Compute → Observation → State`: uncertainty is the signal, compute is the budget, and each frame selects the visual action with the highest uncertainty reduction per unit cost, falling back to low compute once information is recovered. UDCAT is built from three mechanisms:

1. **Uncertainty-driven compute-adaptive action selection** — selecting the visual processing level (local window / expanded multi-candidate / enhanced features / global reacquisition) by the benefit/cost criterion $a^* = \mathrm{argmax}_{a}\, \mathrm{E}[\Delta U]/C(a)$ under the budget $B_t$;
2. **Uncertainty-aware multi-candidate association with identity verification** — fusing motion prediction, NIS, color, scale and shape evidence into state estimation, with observation-source weights adapted to the current state;
3. **Prediction-uncertainty-driven progressive reacquisition** — progressively expanding the search region by covariance, motion and lost-observation time, recovering from short-term degradation before global reacquisition.

Across **2100** real-trajectory replay experiments (4 device trajectories × 5 scenarios × 5 budgets × 7 ablation stages × 3 seeds), UDCAT reduces tracking error from 54.2px (naive baseline) to **5.8px (−89%)**, keeps ≥0.86 track retention on challenging occlusion/switch scenarios, and is fully calibrated offline from real-device data — all with **zero deep-learning inference and zero network training** in the real-time chain.

> **Hardware scope**: all calibrated parameters, experimental data and results in this project are based on the local hardware environment (OpenMV H7 Plus / STM32H743, Cortex-M7 @ 480MHz, firmware v5.0.0, OV5640 csi camera). When porting to other MCUs, cameras or software stacks, re-tune the HSV thresholds, Kalman noise and rule thresholds to your actual hardware and software, and re-calibrate; do not reuse the defaults blindly.

---

## 1. Background and Motivation

Continuous visual target tracking is a core perception capability for robotics and autonomous systems, but deploying it on a resource-constrained MCU faces a fundamental tension: **high-frequency feedback demands low-latency perception, while expensive visual processing cannot meet the latency budget**.

**Status quo and bottleneck.** A deep detector measures ≈1.5FPS on the target platform (ST-YOLOXn int8, 664ms/frame); even with reduced resolution or quantization, latency and memory exceed the budget. Hand-crafted visual features (color, shape, edges) are cheap but fragile under background clutter, illumination change and target deformation, causing drift or loss.

**Observation.** Tracking difficulty is not constant: a stably visible target can be served by a cheap local search, while an occluded, fast-manoeuvring or out-of-view target needs a more expensive global search. Compute should therefore be allocated adaptively to target-state uncertainty rather than fixed.

**Core idea.** UDCAT models continuous tracking as a closed-loop controller: the uncertainty of the state estimate drives the adaptive allocation of visual compute, and observations write back to the state. The system is a closed-loop controller with compute as a budget, not a fixed pipeline.

**Contributions:**

1. **Uncertainty-driven compute-adaptive tracking framework** — a closed loop between state uncertainty, visual search complexity and compute budget, selecting the visual processing level by a benefit/cost criterion (§3.3, Fig. 1).
2. **Uncertainty-aware multi-candidate association** — fusing motion prediction, NIS, color, scale and shape evidence into state estimation, with weights adapted to the current state (§3.4).
3. **Prediction-uncertainty-driven progressive reacquisition** — progressively expanding the search region by covariance, motion and lost-observation time (§3.5).
4. **Real-device evidence** — a 2100-run replay ablation grid plus real-device calibration, with zero NN inference (§5).

---

## 2. Problem Statement

### 2.1 Platform constraints

| Constraint | Value |
|---|---|
| MCU | Cortex-M7 @ 480MHz, no NPU |
| Memory | ~1MB SRAM + 32MB SDRAM |
| Target frame rate | ≥ 25 FPS (40ms/frame) |
| Vision budget | 5–20 ms/frame |
| Numerics | no numpy on firmware (pure MicroPython scalar arithmetic) |
| Output contract | frozen triplet `(cx_offset, detected, area)` as a 7-byte UART frame |

### 2.2 Notation

| Symbol | Meaning |
|---|---|
| $s_t = (c_x, c_y, v_x, v_y, \mathrm{area}, \mathrm{signature})$ | target state (position/velocity/area/identity signature) |
| $U_t \in [0,1]$ | target uncertainty |
| $a_t \in \{\text{local, expanded, enhanced, global}\}$ | visual compute action |
| $C(a)$ / $B_t$ | action cost / per-frame budget |
| $z_t$ | candidate observations generated in the predicted ROI |
| `NIS` | normalized innovation squared (Mahalanobis²) |

---

## 3. Method

### 3.1 The closed loop

UDCAT defines the single-frame pipeline as a five-stage closed loop (Fig. 1):

**Fig. 1: the UDCAT loop.** `State → Uncertainty → Compute → Observation → State`, with the action objective $a^* = \mathrm{argmax}_{a}\, \mathrm{E}[\Delta U]/C(a)$, the constraint $C(a) \leq B_t$, and the output $y_t = (c_x^{\mathrm{off}}, \det, A)$.

[![Fig. 1 — UDCAT loop](figures/udcat_fig1_method.png)](figures/udcat_fig1_method.pdf)

| Stage | Definition |
|---|---|
| **State** | target state $s_t$, maintained by an adaptive Kalman filter |
| **Uncertainty** | target uncertainty $U_t \in [0,1]$ from position covariance, motion abruptness, observation confidence and consecutive no-observation extent |
| **Compute** | visual action $a_t$, selected by benefit per unit cost within the budget |
| **Observation** | candidates $z_t$ generated in the predicted ROI and associated back into the state |

### 3.2 State estimation and uncertainty

The state is maintained by an **adaptive Kalman filter** (NSA-KF). The measurement noise scales with uncertainty so the filter trusts the prediction more at high uncertainty and the observation more at low uncertainty:

$$R_t = R_{\text{base}}\,(1 + k_R\,U_t)$$

Target uncertainty is a weighted combination of four heterogeneous signals:

$$U_t = w_p\,U_t^{\text{pos}} + w_m\,U_t^{\text{motion}} + w_o\,U_t^{\text{obs}} + w_l\,U_t^{\text{lost}}$$

where $U_t^{\mathrm{pos}}$ comes from position covariance, $U_t^{\mathrm{motion}}$ from motion abruptness (NIS), $U_t^{\mathrm{obs}}$ from observation confidence, and $U_t^{\mathrm{lost}}$ from consecutive lost frames.

### 3.3 Compute-adaptive action selection (contribution 1)

Four visual actions with distinct search radii and costs (Table 1). Each frame selects the action with the highest uncertainty reduction per unit cost within the budget:

$$a_t^* = \mathrm{argmax}_{a}\, \frac{\mathrm{E}[\Delta U(a \mid U_t)]}{C(a)} \quad \text{s.t.}\quad C(a) \leq B_t$$

**Table 1: compute actions.**

| Action | Search radius | Cost |
|---|---|---|
| local | 15px | 1ms |
| expanded | 30px | 3ms |
| enhanced | 60px | 8ms |
| global | 120px | 15ms |

The selection is coupled to the visual search scope via the `ACTION_MAX_RADIUS` cap, forming a `budget → action → radius` chain: with a starved budget only cheap actions are feasible and the search radius is capped, so reacquisition fails; with a sufficient budget the selector reaches value-optimality. The benefit/cost table is calibrated offline from real-device data (§6).

### 3.4 Multi-candidate association with identity verification (contribution 2)

Candidates generated in the predicted ROI are first gated by the Mahalanobis gate (NIS ≤ $\tau_g$), then aggregated by a composite association probability over heterogeneous evidence:

$$P_{\text{assoc}}(j) = \sum_{k} w_k(U_t,\; \text{motion},\; \text{occlusion})\,e_k^{(j)}$$

where $e_k$ are per-evidence association likelihoods (position / motion / scale / appearance) and the weights $w_k$ adapt to the current uncertainty, motion state and occlusion level (e.g., appearance weight rises during occlusion).

For reacquisition and target-switch cases, an **identity verification** step rejects candidates whose color/shape signature deviates from the tracked reference, preventing distractors or look-alike targets from hijacking the track.

### 3.5 Progressive reacquisition (contribution 3)

After the target is lost, the system does not declare loss immediately but enters a progressive reacquisition state machine (`track → degraded → reacquire → lost`). The search radius grows with covariance, velocity and lost-observation time:

$$r_t = k\,\sqrt{\mathrm{tr}(P_t)} + \lambda_v\,\|v_t\| + \lambda_l\,N_{\text{lost}}$$

A reacquired candidate must pass both identity and motion consistency checks before rejoining the track, preventing spurious recovery. If the lost window exceeds `W_max`, the system escalates to global reacquisition (`global` action); further failure declares LOST and waits for re-initialization.

---

## 4. System and Implementation

### 4.1 Hardware and data flow

```text
Camera capture → CV candidates in predicted ROI (HSV segmentation/morphology/contours/area)
→ multi-feature association (NIS gating + dynamic weights + identity)
→ adaptive Kalman state update → output (cx_offset, detected, area) → UART → STM32
→ progressive reacquisition on loss (radius grows with covariance/velocity/lost time)
```

### 4.2 Module architecture

Module dependencies form a DAG: `perception → association → tracking → symbolic → decision → output`, with `compute` and `reacquisition` attached to the loop. Core packages are listed in §9.

### 4.3 numpy-free firmware port

The firmware (`firmware/openmv/`) is a MicroPython port with no numpy, semantically aligned with the PC side:

- **MiniKF**: 4-state constant-velocity KF (diagonal covariance, velocity EMA), with adaptive R, NIS computation and occlusion extrapolation;
- **MiniKF_CA**: 6-state second-order (constant-acceleration) KF, per-axis 3×3 symmetric covariance stored upper-triangular, for smoother-motion evaluation;
- **MiniRules / fuse**: STL rules R1–R7 robustness and fusion, aligned with the PC `symbolic` package.

---

## 5. Experiments

### 5.1 Setup

**Data.** 1000 red-ball static images (`data/ball_dataset/`, 6 scenarios) for HSV calibration and perception robustness; 1033 real-device rolling-ball frames (`data/ball_video/`, 4 device trajectories) for continuous tracking and ablations.

**Protocol.** The ablation grid is `4 trajectories × 5 scenarios × 5 budgets × 7 stages × 3 seeds = 2100` independent runs, each writing a complete 6-file data contract (`experiments/storage.py`). Stages are compared at the same design budget (B=20ms) to avoid mixing the budget dimension.

**Honesty.** Replay experiments use scripted proxy trajectories (proxy labels, not human GT), but candidate measurement statistics come from real-device data; this document labels this honestly (§8).

**Metrics.** Track retention (fraction of frames associated), tracking RMSE (px), lost frames, mean compute cost, mean uncertainty, and paired-Wilcoxon significance.

### 5.2 Ablation study (Fig. 2)

**Fig. 2: ablation.** (a) accuracy-robustness Pareto frontier (x=RMSE, y=retention, ideal upper-left); (b) RMSE bars; (c) track retention; (d) mean uncertainty. Error bars are ±SEM.

[![Fig. 2 — Ablation](figures/udcat_fig2_ablation.png)](figures/udcat_fig2_ablation.pdf)

**Table 2: ablation (B=20ms, 60 runs per stage).**

| Stage | Retention | RMSE (px) | Mean uncertainty | Note |
|---|---|---|---|---|
| B0 max blob | 0.947 | 54.2 | 0.500 | locks onto a background distractor |
| B1 +KF | 0.947 | 55.5 | 0.500 | smooths the wrong target |
| B2 +association | 0.388 | 13.95 | 0.249 | rejects distractors, loses the track |
| B3 +identity | 0.372 | 11.00 | 0.274 | rejects look-alikes, still no recovery |
| B4 +adaptive ROI | 0.820 | 6.37 | 0.158 | recovers part of the track |
| B5 +progressive reacq. | 0.884 | 5.62 | 0.150 | lost-time radius growth helps |
| **Full UDCAT** | **0.869** | **5.77** | **0.151** | compute-adaptive + all mechanisms |

**Findings.** B0/B1 retain well but with huge error — they lock onto a background distractor rather than the target. UDCAT components successively fix this: association drops the error to 11–14px but loses the track; identity and progressive reacquisition restore retention to 0.87–0.88 while keeping the low error. Paired Wilcoxon on RMSE between B0 and Full gives **p = 5.3×10⁻¹⁴**.

### 5.3 Budget sensitivity (Fig. 3)

**Fig. 3: budget sensitivity.** Full UDCAT under B=5/10/15/20ms: RMSE, retention, lost frames and mean compute cost (grey band marks the starved B=5 region).

[![Fig. 3 — Budget sensitivity](figures/udcat_fig3_budget.png)](figures/udcat_fig3_budget.pdf)

**Table 3: budget sensitivity (Full UDCAT).**

| Budget | RMSE (px) | Retention | Lost frames | Compute cost (ms) |
|---|---|---|---|---|
| 5 ms | 8.60 | 0.715 | 70.5 | 2.0 |
| 10 ms | 5.77 | 0.869 | 27.9 | 2.15 |
| 15 ms | 5.77 | 0.869 | 27.9 | 2.15 |
| 20 ms | 5.77 | 0.869 | 27.9 | 2.15 |

**Findings.** At B=5ms the budget starves the selector: only the cheap action is feasible, the search radius is capped by `ACTION_MAX_RADIUS`, and reacquisition fails (retention 0.715). At B≥10ms the selector reaches value-optimality with the cheapest action (local, 2ms) and metrics saturate. Mechanism-level evidence in Fig. 8/9: on the same occluded trajectory, B=5ms keeps the radius capped at 15px and never recovers, while B=10ms grows it to 30px and recaptures.

### 5.4 Scenario robustness (Fig. 4)

**Fig. 4: scenario robustness.** Full UDCAT (B=20ms) retention and RMSE over 5 challenging scenarios.

[![Fig. 4 — Scenario robustness](figures/udcat_fig4_scenario.png)](figures/udcat_fig4_scenario.pdf)

**Table 4: scenario robustness (Full UDCAT @ B=20ms).**

| Scenario | Retention | RMSE (px) |
|---|---|---|
| Smooth | 0.991 | 4.34 |
| Switch | 0.959 | 4.35 |
| Occlusion | 0.893 | 5.05 |
| Mixed | 0.861 | 5.27 |
| Noise | 0.642 | 9.84 |

**Findings.** Smooth and switch scenarios retain ≥0.95; periodic occlusion keeps 0.89; mixed 0.86; noise (extra false candidates + larger measurement jitter) drops to 0.64 — an identified failure mode that informs the progressive-reacquisition calibration.

### 5.5 Perception benchmark (Fig. 5)

**Fig. 5: perception.** Mean candidates and empty-frame rate over the 6 red-ball static scenarios.

[![Fig. 5 — Perception](figures/udcat_fig5_perception.png)](figures/udcat_fig5_perception.pdf)

**Findings.** Mean candidates 2.9–6.8 (a rich multi-candidate pool); only the multi-light scenario (p5) has a 13% empty-frame rate — a physical limit of HSV color segmentation; all other scenarios 0%.

### 5.6 NIS consistency calibration (Fig. 6)

**Fig. 6: NIS calibration.** (a) NIS distributions on 1312 real-device frames at R=8 (pre-calibration) vs R=32 (calibrated), against the χ²(2) density and gate τ_g=15; (b) consistency rate vs R sweep.

[![Fig. 6 — NIS calibration](figures/udcat_fig6_nis_calibration.png)](figures/udcat_fig6_nis_calibration.pdf)

**Findings.** Under pushed-ball dynamics the constant-velocity model has NIS p95≈15, so the gate is relaxed from the theoretical $\chi^2_{0.95}(2)=5.991$ to 15 and `R_base` is calibrated from 8 to 32. Honest note: a pushed ball is a non-stationary process, so the χ² consistency rate plateaus around 0.73 — the 0.9 target is unattainable.

**Motion model comparison.** The second-order `MiniKF_CA` (after fixing F·P·F^T and covariance unpacking): gate-pass rate 0.767 vs 0.757 for CV, median |estimate−measurement| **2.02 vs 8.65px** — CA is no worse and better on the headline metrics; the PC-side grid keeps CV as default, with CA available for smoother (real-car) motion.

### 5.7 Qualitative analysis (Fig. 7–9)

**Fig. 7: occluded trajectory.** (a) 2D trajectory: GT vs UDCAT estimate, which extrapolates during occlusion and recaptures after; (b) per-frame tracking error with the occlusion window.

[![Fig. 7 — Trajectory](figures/udcat_fig7_trajectory.png)](figures/udcat_fig7_trajectory.pdf)

**Fig. 8: closed-loop adaptivity.** On the same occluded trajectory (B=10ms): lost observations raise uncertainty → the compute action escalates from local(2ms) to expanded(6ms) → the search radius grows from 15px to 30px → frame 55 recaptures and the system falls back (dashed lines mark escalation/recovery).

[![Fig. 8 — Closed-loop adaptivity](figures/udcat_fig8_adaptivity.png)](figures/udcat_fig8_adaptivity.pdf)

**Fig. 9: recovery comparison.** On the same occluded trajectory: B=5ms (starved) keeps the radius at 15px and never recovers; B=10ms grows it to 30px and recaptures — direct evidence of the budget–action–radius coupling.

[![Fig. 9 — Recovery](figures/udcat_fig9_recovery.png)](figures/udcat_fig9_recovery.pdf)

---

## 6. Parameter Calibration

All core parameters are calibrated offline from real-device data, with calibration and evaluation sets strictly separated:

| Parameter | Value | Basis |
|---|---|---|
| `R_base` | 32 | NIS sweep on 1312 real-device rolling-ball frames (§5.6) |
| `tau_g` | 15 | real-device NIS p95 (theoretical χ²₀.₉₅(2)=5.991 does not hold) |
| `W_max` | 20 | p90 recovery duration across 55 real loss events |
| `eps_reacq` | 150 | p95 reacquisition position jump (151px) |
| `J_max` | 60 | max inter-frame jump |
| `hsv_s_min / v_min` | 40 | low-saturation ball recall under multi-light |
| `costs_ms` | local 1 / exp 3 / enh 8 / global 15 | measured action costs |

---

## 7. Reproducibility

**Data contract.** Every run writes a 6-file atomic contract (`experiments/storage.py`): `run_meta.json`, `experiment_meta.json` (git revision + config hash), `data_schema.json`, `frame_log.csv`/`.jsonl` (70+ per-frame fields), `summary_statistics.json`, `anomalies.json`. The replay grid aggregation lives in `experiments/runs/<batch>/analysis_grid_summary.json`.

**Rendering paper figures.** All 9 figures come from `experiments/plot_paper.py` (`PYTHONPATH=src python -m experiments.plot_paper`); the headline numbers are printed in its stdout audit.

**Re-running the ablation grid:**

```bash
PYTHONPATH=src python -m experiments.realdata --data-dir data/ball_video \
  --experiments b0_blob,b1_blob_kalman,b2_association,b3_identity,b4_adaptive_roi,b5_progressive_reacquisition,full_udcat \
  --budgets 5,10,15,20 --scenarios smooth,occlusion,switch,noise,mixed --seeds 42,7,2024
```

---

## 8. Limitations and Honesty

- **Zero NN inference in the real-time chain**: neural networks (ST-YOLOXn etc.) never enter the real-time loop (archived to `archive/`); "zero training cost" refers to the core algorithms having no network training.
- **Frozen output interface**: `(cx_offset, detected, area)` + 7-byte UART frame; `output/uart.py` is marked FROZEN.
- **Proxy trajectories**: ablation/budget/scenario experiments use scripted proxy labels, but candidate measurement statistics come from real-device data; must be labeled honestly when citing this project's data.
- **NIS consistency ceiling**: pushed-ball motion is non-stationary, so the χ² consistency rate cannot reach the 0.9 target (measured ceiling ≈0.73).
- **Perception dependence**: the 13% multi-light empty rate is a physical limit of HSV color segmentation; LAB-space or deep features would be needed (beyond the current real-time constraints).
- **No data leakage**: calibration and evaluation sets are strictly separated, enforced by the `storage.py` contract.
- **Hardware/software dependence**: calibrated parameters and experimental results are based on the local hardware (OpenMV H7 Plus, firmware v5.0.0); when porting to other MCUs, cameras or software stacks, re-tune thresholds and parameters to the actual environment and re-calibrate.

---

## 9. Repository Layout

### Algorithm core (`src/udcat/`)

| Subpackage | Responsibility | Key symbols |
|---|---|---|
| `core` | types/constants/config/logging/state/uncertainty | `TrackEstimate`, `Uncertainty`, `config.py` |
| `perception` | classical-CV candidates (HSV/morphology/contours/area/scoring) | `area_estimator`, `color_score`, `shape_score`, `cv_fallback` |
| `association` | multi-candidate association: NIS gating + dynamic weights + identity | `Candidate`, `MultiCandidateAssociator` |
| `tracking` | adaptive Kalman (NSA-KF) + gating + occlusion extrapolation | `AdaptiveKalmanFilter`, `gating.py` |
| `compute` | compute-action selector (contribution 1) | `ComputeAction`, `ComputeActionSelector` |
| `reacquisition` | progressive reacquisition (contribution 3) | `ReacquisitionStage`, `ProgressiveReacquisition` |
| `symbolic` | five-dimension discretization + STL rules R1-R7 + fusion | `rules.py`, `fusion.py`, `target_switch.py` |
| `decision` | five-layer filtering + FSM + APF avoidance | `five_layer_filter.py`, `fsm.py`, `apf.py` |
| `output` | UART output (frozen protocol) | `UARTProtocol`, `FrameEncoder` |
| `calibration` | HSV/rule-threshold calibration + NIS consistency + KF params | `calibrate_r.py`, `nis_consistency.py` |
| `pipeline.py` | UDCAT top-level orchestration | `UDCATPipeline`, `PipelineConfig`, `ACTION_MAX_RADIUS` |

### Firmware (`firmware/openmv/`, MicroPython, no numpy)

`main.py` (entry) / `mini_pipeline.py` (`MiniKF`/`MiniKF_CA`/`MiniRules`/`fuse`) / `hybrid_tracker.py` / `data_collector.py` / `camera.py` / `board_config.py` / `uart_protocol.py` / `scenarios.py` / `heartbeat.py` / `record_sequence.py` / `calib_collect.py` / `visualize_main.py`.

### Tools and experiments

| Directory | Responsibility |
|---|---|
| `tools/device/` | device ops (`openmv_repl.py` / `openmv_mcp.py`) |
| `tools/capture/` | capture and visualization (`openmv_capture.py` / `openmv_live.py` / `grab_frame.py`) |
| `tools/parsing/` | parsing (`sd_parser.py` / `read_sd_frames.py`) |
| `tools/deployment/` | deployment (`deploy_modules.py` / `deploy_firmware.py` / `build_bundle.py`) |
| `tools/validation/` | cross-platform smoke test |
| `experiments/` | `runner.py` / `realdata.py` / `storage.py` / `analyze_grid.py` / `plot_paper.py` + `plot_style.py` |
| `configs/` | `thresholds.yaml` (single source of truth) |
| `figures/` | paper figure set (vector PDF + 300dpi PNG) |
| `tests/` | 182 unit/integration/compatibility/regression tests |

---

## 10. Quick Start

```bash
# Install the PC-side development package (including the plotting extra)
python -m pip install -e ".[dev,vision,plot]"

# Full test suite
python -m pytest -q

# Render the 9 paper figures (output to figures/)
PYTHONPATH=src python -m experiments.plot_paper

# OpenMV device operations (real device on COM9)
OPENMV_PORT=COM9 python tools/device/openmv_repl.py probe
OPENMV_PORT=COM9 python tools/deployment/deploy_modules.py

# Sequence recording + live visualization (web acquisition platform)
python tools/capture/openmv_live.py [port] [res] [host]
```

On-device runtime config (`firmware/openmv/main.py` header): `RUN_MODE` (heartbeat/debug/collect), `SCENARIO` (smooth/occlusion/noise/switch/mixed), `MODE` (synthetic/real).

---

## 11. Citation

If this project is useful to your work, please cite:

```bibtex
@misc{edgesentinel2026udcat,
  author       = {Lycorius03},
  title        = {EdgeSentinel: Uncertainty-Driven Compute-Adaptive Tracking
                  (UDCAT) for Continuous Visual Tracking on Resource-Constrained MCUs},
  year         = {2026},
  howpublished = {\url{https://github.com/Lycorius03/EdgeSentinel}}
}
```

---

## 12. License

[MIT License](LICENSE), Copyright (c) 2026 [Lycorius03](https://github.com/Lycorius03).

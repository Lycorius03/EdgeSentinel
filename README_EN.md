# EdgeSentinel — UDCAT

Uncertainty-Driven Compute-Adaptive Tracking (UDCAT) reference implementation for continuous visual tracking on resource-constrained MCUs.

**Core problem**: An MCU does not have enough compute to run expensive visual processing every frame. The system should decide how much visual compute to invest in the next frame based on *how uncertain the current target state is*.

[中文版](README.md)

---

## Overview

EdgeSentinel targets real-time continuous visual target tracking on resource-constrained MCUs (OpenMV H7 Plus / STM32H743, Cortex-M7 @ 480 MHz, no NPU, ~1 MB SRAM). The core is "unified target-state driven continuous tracking": high-frequency classical CV generates multiple candidates inside a predicted ROI, multi-feature data association and Kalman state estimation maintain the trajectory, and the state uncertainty drives compute level, spatial search scope, observation association, and failure recovery in a closed loop — without relying on continuous deep-learning inference. The fixed output triplet `(cx_offset, detected, area)` is sent to a downstream STM32 over UART.

## Core Idea

```text
State → Uncertainty → Compute → Observation → State
```

- The state uncertainty $U_t$ is characterized by position covariance, motion abruptness, observation confidence, and consecutive no-observation extent;
- Each frame selects the visual action that maximizes "uncertainty reduction per unit compute cost" (small-ROI track / enlarged-ROI multi-candidate / large-ROI enhanced features / full-image reacquisition);
- The higher the uncertainty, the more compute is invested; once information is recovered, uncertainty drops and compute falls back — the system is a **closed-loop controller**, not a fixed pipeline.

## Contributions

1. **Uncertainty-driven compute-adaptive tracking framework**: a closed loop between state uncertainty, visual search complexity, and compute budget, selecting the visual processing level by a benefit/cost criterion.
2. **Uncertainty-aware multi-candidate association**: fuses motion prediction, NIS, color, scale, and shape evidence into state estimation, with observation-source weights adapted to the current state.
3. **Prediction-uncertainty-driven progressive reacquisition**: progressively expands the search region by covariance, motion, and no-observation time, allowing the system to recover from short-term degradation before reaching global reacquisition.

## Pipeline

```text
Camera capture → KF target prediction → CV candidates in predicted ROI → multi-feature association
→ KF state update → output (cx_offset, detected, area) → progressive reacquisition on anomaly
```

## Modules

| Module | Responsibility |
|---|---|
| [firmware/](firmware/) | MCU no-numpy implementation: CVTracker (ROI candidates + identity signature), MiniKF, rules & fusion, data collection |
| [tracking/](tracking/) | NSA-KF state estimation + NIS gating + ORU (full-precision on PC) |
| [cv_supplement/](cv_supplement/) | HSV segmentation / morphology / contours / area estimation |
| [candidate_filter/](candidate_filter/) | Color / roundness scoring + pure-CV candidate source |
| [symbolic/](symbolic/) | 5-dim symbolization + STL rules + fusion (module) |
| [decision/](decision/) | Five-layer filter + FSM + APF (module) |
| [control/](control/) | IBVS gain scheduling (module) |
| [uart/](uart/) | Frozen 7-byte frame protocol (do not modify) |
| [calibration/](calibration/) | HSV calibration + NIS consistency + threshold calibration |
| [common/](common/) | Types / config / logging / data-collector base |
| [tools/](tools/) | REPL / capture / parse / deploy / visualization |

## Environment

- **Development**: Python 3.11, conda env `torchenv`; opencv-python, numpy, pyyaml, pytest.
- **Deployment**: OpenMV H7 Plus (firmware v5.0.0, OV5640 csi, serial COM9).

```bash
# Tests
python -m pytest -q

# OpenMV access (device on COM9)
OPENMV_PORT=COM9 python tools/openmv_repl.py probe
OPENMV_PORT=COM9 python tools/deploy_modules.py      # deploy firmware modules to /flash/lib/

# Timing recording + live visualization (web acquisition platform)
python tools/openmv_live.py
```

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `tau_g` | 5.991 | NIS Mahalanobis gate (χ²₀.₉₅(2)) |
| `J_max` | 60 | Max inter-frame position jump |
| `W_max` | 5 | Max occlusion tolerance frames |
| `alpha` | 0.7 | Cross-source fusion weight |
| `R_base` | 8.0 | KF measurement noise base |

## Datasets

- `data/ball_dataset/`: 1000 static red-ball images (6 scenarios), for HSV calibration, algorithm development, and robustness testing.
- `data/ball_video/`: 1033 real-device timing frames (5 runs), for continuous tracking rate / recovery-time evaluation.

Datasets are local research assets and are not included in the git repository (see `.gitignore`).

## Docs

| Doc | Content |
|---|---|
| [docs/udcat-method.md](docs/udcat-method.md) | UDCAT method design (core) |
| [docs/udcat-architecture.md](docs/udcat-architecture.md) | System architecture & implementation status |
| [docs/theory-compute-adaptive.md](docs/theory-compute-adaptive.md) | Contribution 1 theory |
| [docs/theory-multi-candidate-association.md](docs/theory-multi-candidate-association.md) | Contribution 2 theory |
| [docs/theory-progressive-reacquisition.md](docs/theory-progressive-reacquisition.md) | Contribution 3 theory |
| [docs/experiments-udcat.md](docs/experiments-udcat.md) | Experiment design (ablation / budget / scenarios / baselines) |
| [docs/developer-log.md](docs/developer-log.md) | Engineering log |

## License

[MIT License](LICENSE), Copyright (c) 2026 [Lycorius03](https://github.com/Lycorius03).

# EdgeSentinel — UDCAT

Uncertainty-Driven Compute-Adaptive Tracking (UDCAT) reference implementation for continuous visual tracking on resource-constrained MCUs.

**Core problem**: An MCU does not have enough compute to run expensive visual processing every frame. The system should decide how much visual compute to invest in the next frame based on *how uncertain the current target state is*.

[中文版](README.md)

---

## Why UDCAT

Continuous visual target tracking on extremely low-compute MCUs is hard:

- **Zero deep-learning inference**: the real-time chain is pure classical CV plus Kalman filtering — no NPU, no model inference. Neural networks measured ~1.5FPS on the target MCU, far from real time; UDCAT achieves high-frequency continuous tracking without inference cost.
- **Uncertainty-driven adaptive compute**: each frame picks the visual action with the highest benefit per unit cost within the budget, spending limited compute where it matters.
- **Robust and self-recovering**: multi-candidate association resists background clutter; progressive reacquisition lets the system recover its trajectory after brief failures (occlusion, fast exit from view).
- **Fully calibratable offline**: the core has zero training cost; the benefit/cost decision table can be calibrated offline from real-device data, and the board only needs table lookup and light arithmetic.
- **Frozen output contract**: a fixed triplet `(cx_offset, detected, area)` for easy integration into a downstream STM32 control loop.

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

## Repository Layout

| Directory | Responsibility |
|---|---|
| [src/udcat/](src/udcat/) | UDCAT algorithm core (PC, installable package): `compute` action policy, `association` multi-candidate association, `reacquisition` progressive recovery, `perception` visual candidates, `tracking` state estimation, `symbolic`/`decision` rules and decisions, `output` UART, `calibration` |
| [firmware/openmv/](firmware/openmv/) | OpenMV H7 Plus MicroPython adapter and deployment source (no numpy); `deployment_manifest.yaml` drives deployment |
| [tools/](tools/) | Device utilities (device/capture/deployment/parsing/validation/visualization) |
| [configs/](configs/) | Versioned runtime parameters (`thresholds.yaml`) |
| [tests/](tests/) | Unit / integration / compatibility / regression tests |

## Environment

- **Development**: Python 3.11+, NumPy, OpenCV (optional vision extra), pytest.
- **Deployment**: OpenMV H7 Plus / STM32H743 (Cortex-M7 @ 480MHz, no NPU, ~1MB SRAM, OV5640 csi).

```bash
# Install the PC-side development package
python -m pip install -e ".[dev,vision]"

# Tests
python -m pytest -q

# OpenMV device operations (override the default serial port with OPENMV_PORT)
OPENMV_PORT=<serial-port> python tools/device/openmv_repl.py probe
OPENMV_PORT=<serial-port> python tools/deployment/deploy_modules.py   # deploy firmware modules to /flash/lib/

# Timing recording + live visualization (web acquisition platform)
python tools/capture/openmv_live.py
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

Datasets are local research assets and are not distributed with the repository (see `.gitignore`). Experiment results will be added after the corresponding experiments complete.

## Project Conventions

- English file names (code `snake_case`, docs `kebab-case`), no emoji.
- Formal code comments at most one line, single language per file; at most 500 lines per file; no circular imports.
- New algorithm code goes under `src/udcat/`, hardware adapters under `firmware/openmv/`, device utilities under `tools/`.

## License

[MIT License](LICENSE), Copyright (c) 2026 [Lycorius03](https://github.com/Lycorius03).

# EdgeSentinel

[中文版](README.md)

A trust-aware hybrid perception framework for resource-constrained visual tracking -- a neuro-symbolic hybrid confidence mechanism based on temporal logic robustness metrics.

---

## Overview

EdgeSentinel is a perception framework designed for real-time visual object tracking on microcontrollers (OpenMV H7 Plus, Cortex-M7 480MHz, no NPU, approximately 1MB SRAM). It combines a frozen lightweight detector (ST-YOLOXn) with classical CV supplementation, adaptive Kalman filtering, adaptive visual servoing gain scheduling, and a neuro-symbolic verification layer using Signal Temporal Logic (STL) robustness metrics. The output is a fixed three-tuple (cx_offset, detected, area) transmitted via UART to a downstream STM32 controller.

The core innovation lies in concentrating all algorithmic novelty in the intermediate layer between perception output and control output, with the perception frontend weights entirely frozen and zero neural network training cost.

---

## Core Constraints

- Perception frontend weights frozen (no training, no neural network architecture redesign)
- Core algorithmic innovation layer has zero neural network training cost
- Target MCU: STM32H743II (Cortex-M7 @ 480MHz, no NPU, approximately 1MB SRAM)
- Output interface is fixed and immutable: (cx_offset, detected, area)
- Red ball detection fine-tuning is allowed but explicitly not claimed as novelty
- No quantization research

---

## Architecture Overview

```text
ST-YOLOXn (frozen weights)
       |
Classical CV Supplement (color segmentation / contour extraction -> area estimation)
       |
Uncertainty Extraction (heatmap peak sharpness + entropy -> u_t)
       |
  +---------+----------+
  |                    |
Adaptive Kalman     Adaptive Visual Servoing
Filter (NSA-KF      Gain Scheduling (IBVS +
enhanced)           Lyapunov analysis)
  |                    |
  +---------+----------+
       |
Symbolization Module (5-dimensional discretization)
       |
DFA/STL Rule Engine (R1/R2/R3/R4 robustness computation)
       |
Fusion Decision Module (final_confidence + R2 independent arbitration)
       |
Five-Layer Filter (first layer replaced) + FSM Decision
       |
APF Obstacle Avoidance (retained as-is)
       |
UART Output (cx_offset, detected, area) -> STM32
```

---

## Module Layout

The project adopts a modular, unit-based architecture where each complex file is split into multiple smaller files for reuse, testing, and maintenance.

| Module Directory | Responsibility | Key Sub-files |
| --- | --- | --- |
| perception/ | Perception frontend wrapper + uncertainty extraction | styoloxn_wrapper.py, yolox_postprocess.py, uncertainty.py |
| cv_supplement/ | Classical CV area estimation | area_estimator.py, color_segmenter.py, contour_extractor.py, morphology.py |
| tracking/ | Adaptive Kalman filter | adaptive_kalman.py, kalman_core.py, noise_adapter.py, state_model.py |
| control/ | Visual servoing gain scheduling | adaptive_gain.py, gain_scheduler.py, lyapunov.py |
| symbolic/ | Neuro-symbolic verification layer | discretize.py, discretize_position.py, discretize_area.py, discretize_motion.py, rules.py, rules_robustness.py, fusion.py, target_switch.py |
| decision/ | Five-layer filter + FSM + APF | five_layer_filter.py, filter_confidence.py, filter_roi.py, filter_distance.py, filter_fusion.py, filter_risk.py, fsm.py, fsm_states.py, apf.py |
| calibration/ | Parameter calibration | calibrate_grammar_thresholds.py, stats_collector.py, distribution_plotter.py |
| distillation/ | RT-DETR heterogeneous distillation | rtdetr_pseudo_label.py, color_filter.py, finetune_student.py |
| experiments/ | Ablation experiments | ablation_alpha_wobs.py, experiment_runner.py, metrics.py, visualization.py |
| deploy/ | OpenMV deployment export | export_openmv.py, romfs_builder.py, size_profiler.py |
| uart/ | Output interface (immutable) | protocol.py, frame_encoder.py |
| common/ | Shared infrastructure | config_loader.py, types.py, constants.py, exceptions.py |
| configs/ | Parameter configuration | thresholds.yaml |

---

## Key Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| J_max | Calibrated at p99.5 | Maximum inter-frame position jump tolerance |
| W_max | 5 frames | Maximum occlusion disappearance tolerance |
| epsilon_reacq | Calibrated at p95 | Reacquisition position tolerance |
| alpha | 0.6 | Heterogeneous fusion weight (pending ablation) |
| W_obs | 3 frames | R2 target switch observation window |
| conf_threshold_low | 0.3 | Low confidence threshold |
| conf_threshold_mid | 0.6 | Medium confidence threshold |
| k_R | 1.0 | Adaptive Kalman coefficient |

---

## Implementation Phases

1. **Phase 0**: Confirm red ball dataset format, partition KITTI calibration and validation sets
2. **Phase 1**: Run ST-YOLOXn frozen inference, obtain raw heatmaps and detection confidence
3. **Phase 2**: Implement classical CV area supplementation + uncertainty extraction + adaptive Kalman
4. **Phase 3**: Implement symbolization + DFA/STL rule engine + fusion decision + R2 branch
5. **Phase 4**: KITTI data in place, run calibration script, replace placeholder thresholds
6. **Phase 5**: Alpha and W_obs ablation experiments, determine final values
7. **Phase 6**: Red ball dataset in place, run RT-DETR + color filter pseudo-label pipeline, lightweight fine-tune student model
8. **Phase 7**: Replace first layer of five-layer filter, connect FSM, real-vehicle testing, complete Lyapunov analysis
9. **Phase 8**: Paper writing

---

## Runtime Environment

**Development**: Python 3.11, PyTorch cu128, Conda torchenv, local RTX 5060 (8GB), cloud AutoDL RTX 5090 (32GB)

**Deployment**: STM32H743II Cortex-M7 480MHz, OpenMV firmware (MicroPython), OV2640 camera

**Core Dependencies**: ultralytics, opencv-python, numpy, pyyaml, pytest, matplotlib, seaborn

---

## Tech Stack Highlights

- **Perception Frontend**: ST-YOLOXn (STM32-optimized YOLOX-Nano)
- **Classical CV**: OpenCV HSV segmentation + contour extraction + morphological operations
- **Control Theory**: NSA-KF enhanced (uncertainty-driven adaptive R), IBVS gain scheduling (Lyapunov pending)
- **Symbolic Verification**: 5D discretization + STL robustness (self-implemented, no rtamt dependency)
- **Distillation**: RT-DETR teacher + HSV color filter + lightweight fine-tuning (zero-cost teacher)
- **MCU Deployment**: TensorFlow Lite int8 quantization, ROMFS storage, MicroPython ml.Model

---

## Key References

### Edge Detection / MCU Object Detection

- Boyle et al. "DSORT-MCU: Detecting Small Objects in Real Time on Microcontroller Units." IEEE Sensors Journal, Dec 2024.
- "Grid-Based Obstacle Detection on Edge Devices." IEEE ACSOS-C, 2025.
- Tasmi. "IoT Enabled Object Detection on Edge Devices." Savonia University, 2025.

### STL Robustness

- Yamaguchi. "STL based Robustness Monitoring and Fault Localization for Autonomous Mobile Systems." PhD Thesis, Univ. of Tsukuba, Mar 2024.
- "Generalized Mean Robustness for Signal Temporal Logic." IEEE TAC, Oct 2024.
- "Using Four-Valued STL for Incremental Verification of Hybrid Systems." Springer, 2024.
- Yuan et al. "STL Planning With Time-Varying Robustness." IEEE CSL, 2024.

### RT-DETR / Knowledge Distillation

- Liang et al. "RT-DETR-FFD: A Knowledge Distillation-Enhanced Lightweight Model." Electronics, Jul 2025.
- "GYS-RT-DETR: Lightweight Citrus Disease Detection with Adaptive Pruning and Dynamic KD." Agronomy, Jun 2025.
- "LADNet: Wheat Scab Detection with Lightweight Architecture and LCPD." Applied Soft Computing, 2025.
- Nguyen et al. "A Real-time Vehicle Detection Pipeline with Multi-stage DETR Distillation." ICCVW, 2025.

### Adaptive Kalman Filter

- "QA-MSCKF: Statistically Adaptive Measurement Update for VIO." IEEE IoT Journal, 2026.
- "CAMSCKF: Multi-State Constraint KF with Adaptive Multivariate Noise." IROS, 2025.
- "CAP-VS: Confidence-Adaptive Predictive Visual Servoing." IEEE RAL, 2026.
- "AKF for Real-Time Visual Object Tracking Based on ALS Estimation." Applied Sciences, 2024.

### IBVS / Visual Servoing

- Costanzo, De Maria, Natale. "Homography-Based Sampled-Data Visual Servoing." IEEE CSL, 2024.
- "Adaptive IBVS Based Planar Non-Holonomic Target Tracking for Quadrotors." ICUAS, Jun 2024.
- Jo & Chwa. "I&I Fuzzy Adaptive IBVS of Omnidirectional Mobile Robots." IEEE TIV, 2024.

### Neuro-Symbolic Verification

- Waite, Geng et al. "State-Dependent Conformal Perception Bounds for Neuro-Symbolic Verification." NeuS, 2025.
- Watson et al. "Scenario-Based Compositional Verification with Neural Perception." SAIV, 2025.
- Zhang et al. "NeuroStrata: Harnessing Neurosymbolic Paradigms for Autonomous CPS." Feb 2025.
- Park et al. "VIRO: Robust and Efficient Neuro-Symbolic Reasoning with Verification." 2025.

### MCU Deployment

- "muYOLO: Towards Single-Shot Object Detection on Microcontrollers." arXiv:2408.15865, Aug 2024.

---

## Paper Information

**Title**: EdgeSentinel: A Trust-Aware Hybrid Perception Framework for Resource-Constrained Visual Tracking

**Three Core Contributions**:

1. Refactoring the perception-control pipeline as an IBVS system, augmented with uncertainty-driven adaptive Kalman filtering and visual servoing gain scheduling -- perception frontend fully frozen, core algorithms require zero training cost
2. Lightweight neuro-symbolic verification layer: detection output stream treated as symbolic sequences, validated through formal grammar/STL specifications, producing continuous robustness confidence scores with a "hard rejection + smooth fusion" layered rule design
3. The same symbolic verification mechanism simultaneously serves real-time safety monitoring and offline heterogeneous distillation pseudo-label quality filtering, demonstrating framework generality

---

## Project Standards

- All file names in English (snake_case for code, kebab-case for docs)
- Formal code comments limited to one line, consistent language within each file
- Modular code design: single responsibility principle, max 500 lines per file, zero circular dependencies
- Every code change must add a timestamped entry in developer-log.md
- No emoji allowed in any project file
- All cited key references must be recorded in literature-review.md

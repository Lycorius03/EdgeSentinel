# EdgeSentinel

[English Version](README_EN.md)

面向资源受限视觉追踪的可信感知框架——基于时序逻辑鲁棒性度量的神经符号混合置信度机制。

---

## 概述

EdgeSentinel 是一个面向微控制器（OpenMV H7 Plus, Cortex-M7 480MHz, 无NPU, 约1MB SRAM）实时视觉目标追踪的感知框架。它将冻结权重的轻量检测器（ST-YOLOXn）与经典CV补足、自适应卡尔曼滤波、自适应视觉伺服增益调度、以及基于信号时序逻辑（STL）鲁棒性度量的神经符号验证层相结合。最终输出固定三元组（cx_offset, detected, area），通过UART发送给下游STM32控制器。

核心创新在于将所有算法创新压在"感知输出之后、控制输出之前"的中间层，全程冻结感知前端权重，零神经网络训练成本。

---

## 核心约束

- 感知前端权重冻结（不参与训练，不重新设计神经网络架构）
- 核心算法创新层零神经网络训练成本
- 目标MCU: STM32H743II (Cortex-M7 @ 480MHz, 无NPU, 约1MB SRAM)
- 输出接口固定不可变: `(cx_offset, detected, area)`
- 红球检测微调允许但明确不算论文创新点
- 不做量化研究

---

## 架构总览

```text
ST-YOLOXn (冻结权重)
       |
经典CV尺度补足 (颜色分割/轮廓提取 -> area估计)
       |
不确定性提取 (热力图峰值锐利度 + 熵 -> u_t)
       |
  +---------+----------+
  |                    |
自适应卡尔曼滤波    自适应视觉伺服增益调度
(NSA-KF增强版)      (IBVS + Lyapunov分析)
  |                    |
  +---------+----------+
       |
符号化模块 (五维离散化)
       |
DFA/STL规则引擎 (R1/R2/R3/R4 鲁棒性计算)
       |
融合判定模块 (final_confidence + R2独立仲裁)
       |
五层过滤(第一层替换) + FSM决策
       |
APF避障 (原样保留)
       |
UART输出 (cx_offset, detected, area) -> STM32
```

---

## 模块划分

项目采用模块化、单元化架构，每个复杂文件拆分为多个小文件以便复用、测试和维护。

| 模块目录 | 职责 | 关键子文件 |
| --- | --- | --- |
| perception/ | 感知前端封装 + 不确定性提取 | styoloxn_wrapper.py, yolox_postprocess.py, uncertainty.py |
| cv_supplement/ | 经典CV面积估计 | area_estimator.py, color_segmenter.py, contour_extractor.py, morphology.py |
| tracking/ | 自适应卡尔曼滤波 | adaptive_kalman.py, kalman_core.py, noise_adapter.py, state_model.py |
| control/ | 视觉伺服增益调度 | adaptive_gain.py, gain_scheduler.py, lyapunov.py |
| symbolic/ | 神经符号验证层 | discretize.py, discretize_position.py, discretize_area.py, discretize_motion.py, rules.py, rules_robustness.py, fusion.py, target_switch.py |
| decision/ | 五层过滤 + FSM + APF | five_layer_filter.py, filter_confidence.py, filter_roi.py, filter_distance.py, filter_fusion.py, filter_risk.py, fsm.py, fsm_states.py, apf.py |
| candidate_filter/ | 红球候选五级筛选流水线 | prefilter.py, color_score.py, shape_score.py, cv_fallback.py |
| calibration/ | 参数标定 | calibrate_grammar_thresholds.py, stats_collector.py, distribution_plotter.py |
| distillation/ | RT-DETR异构蒸馏（接口骨架） | rtdetr_pseudo_label.py, color_filter.py, finetune_student.py |
| experiments/ | 红球流水线消融（Phase D） | ablation_redball_pipeline.py |
| deploy/ | OpenMV部署导出 | export_openmv.py, romfs_builder.py, size_profiler.py |
| uart/ | 输出接口（禁止改动） | protocol.py, frame_encoder.py |
| common/ | 公共基础设施 | config_loader.py, types.py, constants.py, exceptions.py |
| configs/ | 参数配置 | thresholds.yaml |

---

## 关键参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| J_max | 标定取 p99.5 | 帧间位置跳变容忍上限 |
| W_max | 5帧 | 遮挡消失最大容忍帧数 |
| epsilon_reacq | 标定取 p95 | 重现位置容许误差 |
| alpha | 0.6 | 异源融合权重（待消融） |
| W_obs | 3帧 | R2目标切换观察窗口 |
| conf_threshold_low | 0.3 | 低置信度阈值 |
| conf_threshold_mid | 0.6 | 中置信度阈值 |
| k_R | 1.0 | 自适应卡尔曼系数 |

---

## 实施阶段

1. **Phase 0**: 确认红球数据集形态，划分KITTI标定集与验证集
2. **Phase 1**: 跑通ST-YOLOXn冻结推理，获取原始热力图/检测置信度
3. **Phase 2**: 实现经典CV尺度补足 + 不确定性提取 + 自适应卡尔曼
4. **Phase 3**: 实现符号化 + DFA/STL规则引擎 + 融合判定 + R2分支
5. **Phase 4**: KITTI数据到位，跑标定脚本，替换占位阈值
6. **Phase 5**: alpha、W_obs消融实验，确定最终取值
7. **Phase 6**: 红球数据集到位，跑RT-DETR+颜色过滤伪标签流程，轻量微调学生模型
8. **Phase 7**: 五层过滤第一层替换、FSM对接，实车联调，Lyapunov分析补齐
9. **Phase 8**: 论文撰写

---

## 运行环境

**开发环境**: Python 3.11, PyTorch cu128, Conda torchenv, 本地 RTX 5060 (8GB), 云端 AutoDL RTX 5090 (32GB)

**部署环境**: STM32H743II Cortex-M7 480MHz, OpenMV固件 (MicroPython), OV2640相机

**核心依赖**: ultralytics, opencv-python, numpy, pyyaml, pytest, matplotlib, seaborn

---

## 技术栈要点

- **感知前端**: ST-YOLOXn (STM32-optimized YOLOX-Nano)
- **经典CV**: OpenCV HSV分割 + 轮廓提取 + 形态学操作
- **控制理论**: NSA-KF增强版 (不确定性驱动自适应R), IBVS增益调度 (Lyapunov待补)
- **符号验证**: 五维离散化 + STL鲁棒性 (自行实现，不引入rtamt)
- **蒸馏**: RT-DETR教师 + HSV颜色过滤 + 轻量微调 (零训练成本教师)
- **MCU部署**: TensorFlow Lite int8量化, ROMFS存储, MicroPython ml.Model

---

## 关键文献

### 边缘检测 / MCU 目标检测

- Boyle et al. "DSORT-MCU: Detecting Small Objects in Real Time on Microcontroller Units." IEEE Sensors Journal, Dec 2024.
- "Grid-Based Obstacle Detection on Edge Devices." IEEE ACSOS-C, 2025.
- Tasmi. "IoT Enabled Object Detection on Edge Devices." Savonia University, 2025.

### STL 鲁棒性

- Yamaguchi. "STL based Robustness Monitoring and Fault Localization for Autonomous Mobile Systems." PhD Thesis, Univ. of Tsukuba, Mar 2024.
- "Generalized Mean Robustness for Signal Temporal Logic." IEEE TAC, Oct 2024.
- "Using Four-Valued STL for Incremental Verification of Hybrid Systems." Springer, 2024.
- Yuan et al. "STL Planning With Time-Varying Robustness." IEEE CSL, 2024.

### RT-DETR / 知识蒸馏

- Liang et al. "RT-DETR-FFD: A Knowledge Distillation-Enhanced Lightweight Model." Electronics, Jul 2025.
- "GYS-RT-DETR: Lightweight Citrus Disease Detection with Adaptive Pruning and Dynamic KD." Agronomy, Jun 2025.
- "LADNet: Wheat Scab Detection with Lightweight Architecture and LCPD." Applied Soft Computing, 2025.
- Nguyen et al. "A Real-time Vehicle Detection Pipeline with Multi-stage DETR Distillation." ICCVW, 2025.

### 自适应卡尔曼滤波

- "QA-MSCKF: Statistically Adaptive Measurement Update for VIO." IEEE IoT Journal, 2026.
- "CAMSCKF: Multi-State Constraint KF with Adaptive Multivariate Noise." IROS, 2025.
- "CAP-VS: Confidence-Adaptive Predictive Visual Servoing." IEEE RAL, 2026.
- "AKF for Real-Time Visual Object Tracking Based on ALS Estimation." Applied Sciences, 2024.

### IBVS / 视觉伺服

- Costanzo, De Maria, Natale. "Homography-Based Sampled-Data Visual Servoing." IEEE CSL, 2024.
- "Adaptive IBVS Based Planar Non-Holonomic Target Tracking for Quadrotors." ICUAS, Jun 2024.
- Jo & Chwa. "I&I Fuzzy Adaptive IBVS of Omnidirectional Mobile Robots." IEEE TIV, 2024.

### 神经符号验证

- Waite, Geng et al. "State-Dependent Conformal Perception Bounds for Neuro-Symbolic Verification." NeuS, 2025.
- Watson et al. "Scenario-Based Compositional Verification with Neural Perception." SAIV, 2025.
- Zhang et al. "NeuroStrata: Harnessing Neurosymbolic Paradigms for Autonomous CPS." Feb 2025.
- Park et al. "VIRO: Robust and Efficient Neuro-Symbolic Reasoning with Verification." 2025.

### MCU 部署

- "muYOLO: Towards Single-Shot Object Detection on Microcontrollers." arXiv:2408.15865, Aug 2024.

---

## 论文信息

**标题**: EdgeSentinel: A Trust-Aware Hybrid Perception Framework for Resource-Constrained Visual Tracking

**三条核心贡献**:

1. 将感知-控制流程重构为IBVS系统，叠加基于检测不确定性的自适应卡尔曼滤波与视觉伺服增益调度——全程冻结感知前端权重，核心算法零训练成本
2. 轻量神经符号验证层：检测输出流视为符号序列，用形式文法/STL规约校验，产出连续鲁棒性置信度分数，"硬性否决+平滑融合"分层规则
3. 同一套符号验证机制同时服务实时安全监控与离线异构蒸馏伪标签质量筛选，体现框架通用性

---

## 项目规范

- 所有文件名使用英文（代码 snake_case，文档 kebab-case）
- 正式代码注释不超过一行，同一文件注释语言保持一致
- 代码采用模块化设计：单一职责原则，单文件不超过500行，零循环依赖
- 每次代码变更必须在 developer-log.md 中新增带时间戳的记录
- 不允许在项目文件中使用 emoji
- 所有引用的关键文献必须记录在 literature-review.md 中

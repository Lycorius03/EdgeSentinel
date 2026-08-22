# EdgeSentinel — UDCAT

不确定性驱动的计算自适应连续视觉跟踪（Uncertainty-Driven Compute-Adaptive Tracking，UDCAT）在资源受限 MCU 上的参考实现。系统面向 OpenMV H7 Plus / STM32H743（Cortex-M7 @ 480MHz，无 NPU），以纯经典 CV + 卡尔曼滤波实现高频连续目标跟踪，并输出冻结的 UART 三元组 `(cx_offset, detected, area)`。

[English Version](README_EN.md)

---

## 目录

- [1. 核心问题](#1-核心问题)
- [2. 方法：UDCAT 闭环](#2-方法udcat-闭环)
- [3. 系统架构与数据流](#3-系统架构与数据流)
- [4. 仓库结构](#4-仓库结构)
- [5. 快速开始](#5-快速开始)
- [6. OpenMV 设备工具](#6-openmv-设备工具)
- [7. 配置](#7-配置)
- [8. 数据集](#8-数据集)
- [9. 实验与结果](#9-实验与结果)
- [10. 学术规范与诚实声明](#10-学术规范与诚实声明)
- [11. 许可](#11-许可)

---

## 1. 核心问题

MCU 的算力不足以在每一帧运行昂贵的视觉处理：深度学习检测器在目标平台上实测约 1.5FPS（664ms/帧），远低于连续跟踪所需的帧率。与此同时，目标状态的不确定性随时间变化——目标被遮挡、快速机动或离开视野时，需要更努力的搜索；目标稳定可见时，廉价的小窗跟踪即可胜任。

UDCAT 将连续跟踪建模为 **`State → Uncertainty → Compute → Observation → State` 的闭环**：状态不确定性驱动视觉计算强度的自适应分配，观测再回写状态。系统是一个闭环控制器，而不是固定的视觉流水线。

设计要点：

- **零深度学习推理**：实时链路为纯经典 CV + 卡尔曼滤波，无需 NPU 与模型推理，满足高频实时约束。
- **算力即预算**：每帧在固定计算预算内选择「单位成本收益最高」的视觉动作，把有限算力花在刀刃上。
- **强鲁棒与自主恢复**：多候选关联抗背景干扰；渐进式重捕获使系统在短暂失效后自主恢复轨迹。
- **全链路离线可标定**：核心零训练成本，收益/成本决策表由真机数据离线标定，板端仅需查表与少量运算。
- **冻结输出接口**：固定三元组 `(cx_offset, detected, area)` 经 7 字节 UART 帧输出，便于接入下游 STM32 控制闭环。

## 2. 方法：UDCAT 闭环

```text
State → Uncertainty → Compute → Observation → State
```

闭环中每一环的定义：

| 环节 | 定义 |
|---|---|
| State | 目标状态 `s_t = (cx, cy, vx, vy, area, signature)`，由自适应卡尔曼滤波维护 |
| Uncertainty | 目标不确定性 `U_t ∈ [0,1]`，由位置协方差、运动突变、观测置信度与连续无观测程度共同刻画 |
| Compute | 视觉动作 `a_t ∈ {local, expanded, enhanced, global}`，按单位算力收益选择 |
| Observation | 在预测 ROI 内生成的候选观测 `z_t`，经多特征关联后回写状态 |

### 核心公式

- 状态不确定性：`U_t = 0.5·(1 − sharpness) + 0.5·entropy`
- 计算动作选择：`a* = argmax E[ΔU(a | U_t)] / C(a)`，约束 `C(a) ≤ B_t`
- 自适应测量噪声：`R_t = R_base·(1 + k_R·U_t)`
- 渐进重捕获搜索半径：`r_t = k·√tr(P) + λ_v·‖v‖ + λ_l·N_lost`

### 三大贡献

1. **不确定性驱动的计算自适应跟踪框架**：建立状态不确定性 ↔ 视觉搜索复杂度 ↔ 计算预算的闭环，以收益/成本准则动态选择视觉处理等级（[compute/action_selector.py](src/udcat/compute/action_selector.py)）。
2. **不确定性感知多候选关联机制**：将运动预测、NIS、颜色、尺度、形状等异质证据统一到状态估计，并依当前状态动态调整观测源权重（[association/multi_candidate.py](src/udcat/association/multi_candidate.py)）。
3. **预测不确定性驱动的渐进式重捕获机制**：按协方差、运动与失观测时间逐步扩大搜索区域，使系统从短时退化自主恢复到全局重捕获（[reacquisition/progressive.py](src/udcat/reacquisition/progressive.py)）。

## 3. 系统架构与数据流

```text
摄像头采集 → 预测 ROI 内生成 CV 候选（HSV 分割/轮廓/面积估计）
→ 多特征关联（NIS 门控 + 位置/运动/尺度/外观动态权重 + 身份验证）
→ 自适应卡尔曼状态估计 → 输出 (cx_offset, detected, area) → UART → STM32
→ 丢失时渐进式重捕获（搜索半径随协方差/速度/失观测时间增长）
```

模块依赖为有向无环图：`perception → association → tracking → symbolic → decision → output`，`compute` 与 `reacquisition` 旁挂于闭环。

## 4. 仓库结构

### PC 侧算法核心（`src/udcat/`）

| 子包 | 职责 | 关键符号 |
|---|---|---|
| `core` | 类型/常量/配置/日志/状态/不确定性/采集 | `TrackEstimate`, `Uncertainty`, `config.py`, `types.py` |
| `perception` | 经典 CV 候选生成（HSV 分割/形态学/轮廓/面积/评分） | `area_estimator`, `color_score`, `shape_score`, `cv_fallback` |
| `association` | 多候选关联：NIS 门控 + 动态权重 + 身份验证 | `Candidate`, `MultiCandidateAssociator` |
| `tracking` | 自适应卡尔曼（NSA-KF）+ 门控 + 遮挡外推 | `AdaptiveKalmanFilter`, `gating.py`, `nsa_gating.py` |
| `compute` | 计算动作选择器（贡献 1） | `ComputeAction`, `ComputeActionSelector` |
| `reacquisition` | 渐进式重捕获（贡献 3） | `ReacquisitionStage`, `ProgressiveReacquisition` |
| `symbolic` | 五维离散化 + STL 规则 R1-R7 + 融合 | `rules.py`, `fusion.py`, `target_switch.py`, `discretize*.py` |
| `decision` | 五层过滤 + FSM + APF 避障 | `five_layer_filter.py`, `fsm.py`, `apf.py` |
| `output` | UART 输出（冻结协议） | `UARTProtocol`, `FrameEncoder` |
| `calibration` | 红球 HSV/规则阈值标定 + NIS 一致性 + KF 参数 | `calibrate_red_hsv.py`, `calibrate_r.py`, `nis_consistency.py` |
| `pipeline.py` | UDCAT 顶层编排 | `UDCATPipeline`, `PipelineConfig`, `ACTION_MAX_RADIUS` |

### 固件（`firmware/openmv/`，MicroPython，无 numpy）

| 文件 | 职责 |
|---|---|
| `main.py` | 入口（RUN_MODE/SCENARIO/MODE 运行配置） |
| `mini_pipeline.py` | 无 numpy 嵌入管线：`MiniKF`（4 态常速 KF）/ `MiniKF_CA`（6 态二阶 KF）/ `MiniRules`（R1-R7）/ `fuse` |
| `hybrid_tracker.py` | CV 跟踪器（ROI blob + 动态身份签名） |
| `data_collector.py` | 采集框架（CV-only 测量） |
| `camera.py` / `board_config.py` / `uart_protocol.py` | 相机 / 板级配置（含 HSV 阈值）/ 冻结 UART 协议 |
| `scenarios.py` / `heartbeat.py` / `real_main.py` | 场景与 GT / 心跳 / CV-only 原型 |
| `record_sequence.py` / `calib_collect.py` / `visualize_main.py` | 时序录制 / 标定采集 / 可视化 |

### 工具与实验

| 目录 | 职责 |
|---|---|
| `tools/device/` | 设备操作：`openmv_repl.py`（REPL 探测/列目录/执行/部署）、`openmv_mcp.py` |
| `tools/capture/` | 采集与可视化：`openmv_capture.py`（VCP 直传）、`openmv_live.py`（web 时序录制）、`grab_frame.py`、`openmv_frame/video.py` |
| `tools/parsing/` | 解析：`sd_parser.py`（frame.bin → CSV/JSONL）、`read_sd_frames.py` |
| `tools/deployment/` | 部署：`deploy_modules.py`、`deploy_firmware.py`、`build_bundle.py` |
| `tools/validation/` | 跨平台冒烟测试 `cross_platform_test.py` |
| `experiments/` | 实验：`runner.py`（网格）、`realdata.py`（真机轨迹回放）、`storage.py`（6 文件原子契约）、`analyze_grid.py`、`plot_paper.py` + `plot_style.py`（9 张论文图） |
| `configs/` | `thresholds.yaml`（版本化运行参数）、`experiments.yaml` |
| `figures/` | 论文图集（PDF 矢量 + PNG 300dpi） |
| `tests/` | 182 项单元/集成/兼容/回归测试 |

## 5. 快速开始

环境要求：Python 3.11+；推荐 conda 环境（项目开发环境为 `torchenv`）。

```bash
# 安装 PC 侧开发包（含可视化绘图依赖）
python -m pip install -e ".[dev,vision,plot]"

# 全量测试
python -m pytest -q

# 渲染 9 张论文图（输出到 figures/）
PYTHONPATH=src python -m experiments.plot_paper

# 运行真机轨迹回放消融（B0-B6/Full 网格）
PYTHONPATH=src python -m experiments.realdata --data-dir data/ball_video \
  --experiments b0_blob,b1_blob_kalman,b2_association,b3_identity,b4_adaptive_roi,b5_progressive_reacquisition,full_udcat \
  --budgets 20.0 --scenarios smooth,occlusion,mixed --seeds 42
```

## 6. OpenMV 设备工具

设备串口可用环境变量 `OPENMV_PORT` 覆盖默认值（真机为 COM9）。

```bash
# 探测 / 列目录 / 执行任意代码 / 运行脚本 / 中断
OPENMV_PORT=COM9 python tools/device/openmv_repl.py probe
OPENMV_PORT=COM9 python tools/device/openmv_repl.py ls [/flash]
OPENMV_PORT=COM9 python tools/device/openmv_repl.py cmd '<code>'
OPENMV_PORT=COM9 python tools/device/openmv_repl.py run <script.py> [秒]
OPENMV_PORT=COM9 python tools/device/openmv_repl.py stop

# 部署固件模块到 /flash/lib/
OPENMV_PORT=COM9 python tools/deployment/deploy_modules.py
# 部署打包（生成 /flash 布局：main.py + lib/）
python tools/deployment/deploy_firmware.py --board <OpenMV U盘盘符>

# 数据采集：SD 卡录制（RUN_MODE=collect）→ sd_parser 转 CSV/JSONL
# 数据采集：VCP 直传（板端 print hex，PC 解码）
python tools/capture/openmv_capture.py <out.bin> [seconds] <module...> <entry.py>

# 时序录制 + 实时可视化（web 采集平台，record 模式推 record_sequence）
python tools/capture/openmv_live.py [port] [res] [host]
```

MCU 端运行配置（`firmware/openmv/main.py` 顶部）：`RUN_MODE`（heartbeat/debug/collect）、`SCENARIO`（smooth/occlusion/noise/switch/mixed）、`MODE`（synthetic/real）、`RUN_ID`、`PRINT_EVERY`。

## 7. 配置

`configs/thresholds.yaml` 为唯一权威参数源（配置刻度为 OpenCV 原生 0-255/0-180）。主要节：

| 节 | 关键键（示例值） | 说明 |
|---|---|---|
| `cv_supplement` | `hsv_s_min: 40`、`hsv_v_min: 40`、`roi_size: 40` | HSV 红球阈值（真机标定）、形态学核、边缘兜底阈值 |
| `tracking` | `R_base: 32.0`、`k_R: 2.0`、`tau_g: 15.0` | 自适应测量噪声、NIS 门控（真机标定） |
| `symbolic` | `J_max: 60`、`W_max: 20`、`eps_reacq: 150` | 帧间跳变上限、遮挡窗口、重捕获容忍（真机标定） |
| `udcat.compute` | `budget_ms: 20.0`、`costs_ms: {local:1, expanded:3, enhanced:8, global:15}` | 计算预算与动作成本 |
| `udcat.reacquisition` | `radius_gain: 2.5`、`velocity_gain: 1.0`、`lost_gain: 6.0` | 渐进重捕获搜索半径增益 |
| `decision` / `apf` | `conf_threshold_low/mid`、`attractive/repulsive_gain` | 置信度分档与避障 |

已标注的死键（改 config 不生效，见配置内注释）：`Q_diag`、`P_initial_diag`（state_model 硬编码）、`W_confirm`（无实现）、`delta_a_grow/delta_a_shrink`（仅 stable/burst）。

## 8. 数据集

| 数据集 | 位置 | 规模 | 用途 |
|---|---|---|---|
| 红球静态图 | `data/ball_dataset/` | 1000 张（3072×4096，6 场景） | HSV 标定、感知鲁棒性测试 |
| 真机时序 | `data/ball_video/` | 1033 帧（5 组 run，含滚动球 GT 轨迹） | 连续跟踪率、恢复时间、消融实验 |

红球静态图场景：`p1_occlusion`(400) / `p2_red_clutter`(200) / `p3_motion_blur`(200) / `p4_scale_edge`(120) / `p5_multi_light`(60) / `p6_static_ref`(20)。

数据集为本地研究资产，不随仓库分发（见 `.gitignore`）。

## 9. 实验与结果

全部图集见 [figures/](figures/)（PDF 矢量 + PNG 300dpi），渲染脚本为 `experiments/plot_paper.py`，数据契约见 `experiments/storage.py`。图中误差棒均为 **±SEM**（跨运行标准误，std/√n），反映均值估计精度而非跨配置散布。以下关键数字均可在 `python -m experiments.plot_paper` 的 stdout 审计输出中复核。

### 9.1 消融（B=20ms 设计预算，每阶段 60 次运行）

| 阶段 | Track retention | RMSE (px) | Mean uncertainty |
|---|---|---|---|
| B0 最大 blob | 0.947 | 54.2 | 0.500 |
| B1 +KF | 0.947 | 55.5 | 0.500 |
| B2 +关联 | 0.388 | 13.95 | 0.249 |
| B3 +身份 | 0.372 | 11.00 | 0.274 |
| B4 +自适应 ROI | 0.820 | 6.37 | 0.158 |
| B5 +渐进重捕获 | 0.884 | 5.62 | 0.150 |
| Full UDCAT | 0.869 | 5.77 | 0.151 |

B0/B1 保留率高但误差大——它们锁定的是背景干扰物而非目标；UDCAT 组件依次消解该问题：关联把误差降到 11-14px 但丢失轨迹，身份与渐进重捕获在保持低误差的同时把保留率恢复到 0.87-0.88。B0 vs Full 的 RMSE 配对 Wilcoxon 检验 p=5.3e-14（高度显著）。

### 9.2 预算敏感性（贡献 1）

| Budget | RMSE (px) | Retention | Lost frames | Compute cost (ms) |
|---|---|---|---|---|
| 5 ms | 8.60 | 0.715 | 70.5 | 2.0 |
| 10 ms | 5.77 | 0.869 | 27.9 | 2.15 |
| 15 ms | 5.77 | 0.869 | 27.9 | 2.15 |
| 20 ms | 5.77 | 0.869 | 27.9 | 2.15 |

B=5 时预算饿死选择器，搜索半径被 `ACTION_MAX_RADIUS` 上限卡死，重捕获失败；B≥10 时选择器以最低成本动作（local，2ms）即达价值最优，指标饱和。机制级证据见 fig8/fig9（同一条遮挡轨迹，B=5 无法恢复，B=10 半径从 15px 扩至 30px 后成功重捕获）。

### 9.3 场景鲁棒性（Full UDCAT @ B=20）

| 场景 | Track retention | RMSE (px) |
|---|---|---|
| Smooth | 0.991 | 4.34 |
| Switch | 0.959 | 4.35 |
| Occlusion | 0.893 | 5.05 |
| Mixed | 0.861 | 5.27 |
| Noise | 0.642 | 9.84 |

### 9.4 NIS 标定与卡尔曼参数

真机 1312 帧滚动球数据（`data/real_collect/calib_000809.jsonl`）：恒速模型 NIS p95≈15，门控从理论 `χ²₀.₉₅(2)=5.991` 放宽到 15，`R_base` 从 8 标定到 32。推动球动力学下 χ² 一致性率上限约 0.73（诚实报告：无法达到 0.9 目标，因为推力是速度脉冲而非平稳过程）。

二阶运动模型 `MiniKF_CA`（6 态 CA-KF）已实现并测试（修复 F·P·F^T 与协方差解包后）：gate 通过率 0.767 vs 恒速 0.757，中位 |估计−测量| 2.02 vs 8.65px——CA 全面不劣且主要指标更优，但 PC 侧消融网格仍以恒速模型为默认，CA 供更平滑运动（真车直线段）场景切换验证。

### 9.5 感知基准

红球静态图 6 场景（每场景 20-30 张）：平均候选数 2.9-6.8，仅多光照场景（p5）有空帧率 13%（HSV 颜色分割的物理极限），其余场景空帧率 0。

## 10. 学术规范与诚实声明

- **实时链路零 NN 推理**：ST-YOLOXn 等神经网络不进入实时循环（已归档至 `archive/`）。
- **输出接口冻结**：`(cx_offset, detected, area)` + 7 字节 UART 帧，`output/uart.py` 标 FROZEN 不可改。
- **实验诚实性**：`realdata.py` 回放实验的真值轨迹为脚本化代理（proxy labels，非人工标注），但候选测量统计来自真机数据；论文须如实标注。NIS 一致性、标定数值均如实报告，不做超出现有证据的结论。
- **数据泄漏禁止**：标定集与评估集分离（`storage.py` 契约强制）。
- 完整工程规范见 `docs/project-management.md`，方法设计见 `docs/udcat-method.md`。

## 11. 许可

[MIT License](LICENSE)，Copyright (c) 2026 [Lycorius03](https://github.com/Lycorius03)。

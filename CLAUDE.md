# EdgeSentinel 项目交接文档

> 本文件是项目唯一权威的「AI 接手入口」。新会话必须先完整读完本文件，再按 §10 索引读对应详细文档，即可无信息损失地接手。
> 维护规则：任何实质性变更（代码/文档/数据/环境）都应同步检查本文件是否需更新，并追加 `docs/developer-log.md`（append-only）。
> **⚠️ 2026-08-21 架构转向（重要）**：实时 NN 感知（ST-YOLOXn / RT-DETR）已从感知链路移除，项目重构为 **UDCAT——不确定性驱动的计算自适应连续视觉跟踪**（`State → Uncertainty → Compute → Observation → State` 闭环，方法见 [docs/udcat-method.md](docs/udcat-method.md)）。`perception/` `distillation/` `deploy/` `experiments/` `models/` 及固件 NN 代码**已归档到 `archive/`**（见 [archive/README.md](archive/README.md)）。参考前请先看 §0 UDCAT 定位、§3「已归档」标记与 §11 待办。清理明细见 `docs/developer-log.md`（2026-08-21 记录）。

---

## 0. 项目定位（30 秒理解）

EdgeSentinel 是面向**资源受限 MCU**（OpenMV H7 Plus / STM32H743，Cortex-M7 @480MHz，无 NPU，~1MB SRAM + 32MB SDRAM）的**实时连续视觉目标追踪框架**，核心方法是 **UDCAT（Uncertainty-Driven Compute-Adaptive Tracking，不确定性驱动的计算自适应连续视觉跟踪）**。核心闭环 `State → Uncertainty → Compute → Observation → State`：高频经典 CV 在预测 ROI 内生成多个候选 → 多特征数据关联 → 卡尔曼状态估计维持轨迹 → 目标状态不确定性同时驱动计算级别、空间搜索范围、观测关联与失效恢复。**不依赖持续深度学习推理**（ST-YOLOXn 真机 664ms/帧不可用，2026-08-21 移除）。最终输出固定三元组 `(cx_offset, detected, area)` 经 UART 给下游 STM32。方法设计见 [docs/udcat-method.md](docs/udcat-method.md)。

**四条论文核心贡献**：

1. **不确定性驱动的计算自适应跟踪框架**（核心）：建立状态不确定性 ↔ 视觉搜索复杂度 ↔ 计算预算的闭环，以收益/成本准则 `a*=argmax E[ΔU]/C(a)` 动态选择视觉处理等级。
2. **不确定性感知多候选关联机制**：运动预测、NIS、颜色、尺度、形状等异质证据统一到状态估计，依当前状态动态调整观测源权重。
3. **预测不确定性驱动的渐进式重捕获机制**：按协方差、运动与失观测时间逐步扩大搜索区域，从短时退化自主恢复到全局重捕获。
4. **系统验证**：在 STM32H743/OpenMV H7 Plus 真实 MCU 平台固定计算预算下，系统比较跟踪精度、实时性、恢复能力与资源消耗。

---

## 1. 核心约束（红线，不可违反）

**学术约束**：

| 约束 | 说明 |
|---|---|
| 核心算法零 NN 训练成本 | UDCAT 核心（计算动作选择/多候选关联/渐进重捕获）不涉及神经网络训练 |
| 不依赖持续 NN 推理 | 实时链路为纯 CV + KF/规则；ST-YOLOXn 等 NN 不进入实时循环（已移除） |
| 输出接口冻结 | `(cx_offset, detected, area)` + 7 字节 UART 帧，[uart/protocol.py](uart/protocol.py) 标 `FROZEN` 不可改 |
| 红球微调不算创新点 | 仅工程拓展案例，不作四大贡献实验证据（NN 微调已随转向停用） |
| KITTI 已全部弃用（已删除） | 标定基于工程默认 + 红球真值（2026-08-18 用户决策）；NIS 一致性延至红球真值就绪 |
| 数据泄漏禁止 | 标定集 ≠ 评估集 |

**零容忍禁止行为**（[docs/project-management.md](docs/project-management.md) §2.3）：

- 不得在论文中声称 Lyapunov 稳定性分析已证明（理论未完成，必须诚实说明状态）
- 跳过单元测试直接提交即违规
- 不得在文档或代码中提及原项目名称（用户硬性要求）
- 关键文献必须记录在 `docs/literature-review.md`，未记录即违规
- 模块未实现数据采集接口即零容忍（见 `docs/data-collection-spec.md`）
- 禁止 emoji；文件名禁中文；正式代码注释 ≤1 行且同文件语言一致；单文件 ≤500 行；零循环依赖
- 核心算法硬编码红球 HSV 阈值即违规（阈值必须进 config，切换目标只改配置）

**工程规范**（project-management.md §2/§3/§5/§7）：

- **每次任何改动必须追加 `docs/developer-log.md`**（append-only，不可改历史，只能追加新记录）。
- 每次代码变更：更新 developer-log → 参数变更同步 `configs/thresholds.yaml` → 接口变更同步 project-management.md §4 模块接口定义 → 运行相关单元测试。
- 每个 Python 文件必须含文件头 docstring（模块名/功能/所属系统/创建日期/最后修改）；所有公共函数必须含类型标注。
- 最低测试覆盖率：核心算法（symbolic/tracking/control）≥90%、CV 模块 ≥70%、工具/胶水 ≥50%。
- 每次标定/实验必须记录实验条件、保存原始实验日志；回滚时追加回滚记录并标 `[已回滚]`。
- 除 README 外所有 md 放 `docs/`；README 单语言；md 提交前零 markdownlint 警告。

---

## 2. 架构与数据流

```text
ST-YOLOXn (冻结权重, 192×192 int8, 输出 3 个 FPN head (1,H,W,6))
       |
经典 CV 尺度补足 (HSV 分割 / 轮廓 / 面积估计)
       |
不确定性提取 (热力图峰值锐利度 + 熵 -> u_t ∈ [0,1])
       |
  +---------+-------------------+
  |                             |
自适应卡尔曼滤波 (NSA-KF)   自适应视觉伺服增益 (IBVS)
  R_t = R_base·(1+k_R·u_t)    K(t)=K_base·(1-u_t)·g(area)
  +---------+-------------------+
       |
五维符号化 (位置 P / 面积 A / 位置变化 ΔP / 面积变化 ΔA / 检测态 D)
       |
STL 规则 R1~R7 (鲁棒性 + 门控 + 仲裁，见下方对照表)
       |
融合判定 (final_confidence，硬否决 + 平滑融合 + 外观)
       |
五层过滤 + FSM 决策 + APF 避障
       |
UART 输出 (cx_offset, detected, area) -> STM32
```

**七条规则的实现位置对照表（接手必看——它们分散在 3 个目录，别只在 symbolic 里找）**：

| 规则 | 语义 | 实现文件 | 是否 STL 鲁棒性 |
|---|---|---|---|
| R1 位置连续性 | 连续帧间不可瞬移 | symbolic/rules.py | ✅ 硬否决 |
| R2 面积突变切换仲裁 | 疑似目标切换 | symbolic/target_switch.py | ❌ 状态机仲裁（独立分支，不进 ρ） |
| R3 遮挡窗口 | 消失须 W_max 内恢复 | symbolic/rules.py | ✅ 平滑融合 |
| R4 重现位置合理性 | 重现位置须合理 | symbolic/rules.py | ✅ 平滑融合 |
| R5 马氏门控 | 候选关联入场条件 | tracking/gating.py | ❌ 卡方门控（`τ_g=χ²₀.₉₅(2)=5.991`） |
| R5′ 运动一致性通道 | 门控裕度进融合 | symbolic/fusion.py | ✅ `ρ_R5 = tanh((τ_g−nis)/τ_g)`，缺席不参与 |
| R6 持续丢失 | 连续 N 帧无候选 | symbolic/rules.py | 语义（FSM 迟滞等价） |
| R7 有界重捕获 | 重捕获 + IsOriginalTrack | symbolic/rules.py | 语义（尺寸+颜色一致性） |

> 注意：`symbolic/__init__.py` 注释仍写「R1/R2/R3/R4」，已过时——R2 已拆到 target_switch.py，R5/R6/R7 是 V1/V2 后新增。

**融合公式（可落地复现）**：对 R3/R4/R5′ 逐规则独立归一化到 [-1,1] 后取 STL min 合取 `sym = max(0, min(n_R3, n_R4, n_R5))`，映射 `unit=(sym+1)/2`，再 `conf = α·detector + (1-α)·unit`，若有外观分再 `conf = β·conf + (1-β)·app`。硬否决：R1 瞬移（ρ_R1<0）或 R4 重现误差 > 2·eps_reacq → final=0。verdict 分档 LOW/MODERATE/HIGH。

**核心公式**：不确定性 `u_t = 0.5·(1-sharpness) + 0.5·entropy`；自适应 R `R_t = R_base·(1+k_R·u_t)`；增益 `K(t)=K_base·(1-u_t)·g(area)`，`g(area)=clip(area_ref/max(area_current,1), g_min, g_max)`，外层还有 GainScheduler 的 [0,10] 安全限幅。

---

## 3. 模块地图

| 模块 | 职责 | 状态 | 关键文件 |
|---|---|---|---|
| [common/](common/) | 类型/常量/异常/配置/日志/跨平台兼容/采集基类 | ✅ | types.py, constants.py, exceptions.py, config_loader.py, logger.py, platform_compat.py, data_collector.py(BaseDataCollector) |
| [perception/](archive/perception/) | ST-YOLOXn 封装 + YOLOX 后处理 + 不确定性 | 🗄️ 已归档 | → archive/perception/ |
| [cv_supplement/](cv_supplement/) | HSV 分割/形态学/轮廓/面积估计 | ✅ | area_estimator.py, color_segmenter.py, contour_extractor.py, morphology.py, metrics.py |
| [candidate_filter/](candidate_filter/) | 红球候选多特征评分（颜色 B/圆度 C/纯 CV 候选兜底） | ✅（HSV 待标定） | color_score.py(B), shape_score.py(C), cv_fallback.py(独立兜底)；prefilter.py(A) 已归档 |
| [tracking/](tracking/) | NSA-KF + 门控 + ORU + 遮挡外推 | ✅ | adaptive_kalman.py, kalman_core.py, noise_adapter.py, state_model.py, gating.py(R5), metrics.py |
| [control/](control/) | IBVS 增益调度 + Lyapunov | ✅ | adaptive_gain.py, gain_scheduler.py, lyapunov.py, metrics.py |
| [symbolic/](symbolic/) | 五维离散化 + STL 规则 + 融合 + R2 仲裁（**模块**，UDCAT 框架下作时序规则判断状态） | ✅ | discretize.py(+discretize_position/area/motion.py), rules.py(R1/R3/R4/R6/R7), rules_robustness.py, fusion.py(R5′), target_switch.py(R2), metrics.py |
| [decision/](decision/) | 五层过滤 + FSM + APF | ✅（五层过滤/APF 缺测试） | filter_confidence.py(L1), filter_roi.py(L2), filter_distance.py(L3), filter_fusion.py(L4), filter_risk.py(L5), five_layer_filter.py, fsm.py, fsm_states.py, apf.py, metrics.py |
| [uart/](uart/) | 7 字节冻结帧协议 | ✅ | protocol.py, frame_encoder.py |
| [firmware/](firmware/) | OpenMV 固件（无 numpy 移植，CV-only） | ✅ | main.py(入口), data_collector.py(采集框架, detector=None 回退纯CV), mini_pipeline.py(无 numpy KF/规则/融合), hybrid_tracker.py(CVTracker ROI blob+动态身份签名; HybridScheduler NN 触发已停用), camera.py, board_config.py(含 RED_THRESH), uart_protocol.py, scenarios.py(场景+GT), heartbeat.py, real_main.py(CV-only 原型), record_sequence.py(时序录制), visualize_main.py; yolox_detect.py/oosm.py/model_probe.py 已归档 |
| [calibration/](calibration/) | 红球 HSV 标定 + 规则阈值标定（KITTI 已弃用，标定标注工程默认待红球真值）+ NIS 诊断 | ✅ | calibrate_grammar_thresholds.py, stats_collector.py, distribution_plotter.py, nis_consistency.py, calibrate_red_hsv.py |
| [distillation/](archive/distillation/) | 混合集成伪标签 + 全卷积 LoRA 微调 + int8 导出 | 🗄️ 已归档 | → archive/distillation/ |
| [experiments/](archive/experiments/) | 红球四组消融入口 | 🗄️ 已归档 | → archive/experiments/ |
| [deploy/](archive/deploy/) | TFLite 导出/ROMFS/资源估算 | 🗄️ 已归档 | → archive/deploy/ |
| [tools/](tools/) | REPL 直连/采集/解析/部署/可视化 | ✅ | openmv_repl.py, openmv_capture.py(VCP直传), sd_parser.py, deploy_modules.py, deploy_firmware.py, build_bundle.py, openmv_frame/live/video/mcp.py, grab_frame.py, read_sd_frames.py, cross_platform_test.py；upload_model.py/pc_pipeline.py 已归档 |

**数据采集/指标子系统**：`common/BaseDataCollector` + 各模块 `metrics.py`（cv_supplement/tracking/control/symbolic/decision），是论文实验/消融指标的统一采集机制，字段以各自命名空间前缀（cv_/tracking_/control_/symbolic_/decision_）扁平上报（原 perception_ 已随归档移除）。

**依赖方向**（有向无环）：`cv_supplement → candidate_filter → tracking + control → symbolic → decision → uart`；`calibration` 独立；`firmware` 是 MCU 端无 numpy 移植（与 PC 端语义对齐）。

---

## 4. 当前进度（Phase 状态）

> 旧 Phase A-D 操作指南（NN 链）已归档到 `archive/docs/EdgeSentinel-current-phase-guide.md`；新架构的阶段规划随重构重写。

- ✅ **Phase A/B/D（旧 NN 链）**：已于 2026-08-21 终结——实时 NN 感知移除，相关模块/模型/数据/文档归档或删除（明细见 developer-log 与 `archive/README.md`）。
- 🔄 **Phase UDCAT（新，重构起点）**：不确定性驱动的计算自适应连续跟踪——计算动作选择器（贡献 1）、多候选关联动态权重（贡献 2）、五阶段渐进重捕获（贡献 3）；见 §11 待办与 `docs/udcat-method.md`。
- ⏳ **Phase C** 实车联调数据采集：CV-only 采集跑通后开始（NIS 一致性标定 A1 在此阶段）。

**测试现状**：全量 pytest 通过（原 distillation 41 测试已随归档移除）。

**最近关键变更**（2026-08-21，UDCAT 架构转向）：

1. **架构转向**：实时 NN 感知（ST-YOLOXn/RT-DETR）移除，重构为 UDCAT——不确定性驱动的计算自适应连续跟踪（方法见 `docs/udcat-method.md`）。
2. **文档重构**：新文档集（udcat-method/udcat-architecture/theory-×3/experiments-udcat）构成完整论文叙事；README/README_EN 重写；developer-log 压缩为工程记录（全量历史归档）。
3. **开源就绪**：git 初始化（作者 Lycorius03）、MIT 协议、.gitignore 排除 data/archive/缓存。
4. **数据保留**：1000 张静态图 + 1033 帧真机时序改用于 CV 标定/鲁棒性测试；NN 训练数据/KITTI 已删除。

---

## 5. 环境与硬件事实（重要，易踩坑）

### 开发环境

- Python 3.11，conda 环境 **torchenv**（注意：base 是 3.13，不是开发环境）；PyTorch cu128；本地 RTX 5060(8GB)；云端 AutoDL RTX 5090(32GB)。
- 依赖：ultralytics, opencv-python, numpy, pyyaml, pytest, matplotlib, seaborn, tensorflow（TFLite 推理）。transformers（备选 RT-DETR 加载）、scikit-learn（消融分析）已装但**非核心依赖**。

### 部署硬件（OpenMV H7 Plus）

- **固件 v5.0.0**（MicroPython 1.28，OpenMV4P-H7）；**串口 COM9**（用环境变量 `OPENMV_PORT=COM9` 覆盖工具默认 COM4）。
- VFS：`/` 根下挂载 `flash`（24MB）与 `sdcard` 两个独立挂载点；SD 卡已插入，挂载 `/sdcard`。
- 摄像头用 **csi 模块**（OV5640 5MP）。注意：README.md / README_EN.md / tech-stack.md 仍写「OV2640」，已过时。
- **ml 模块可用**（TFLM）。模型 `st_yoloxn_192_int8.tflite` 在 `/flash/models/`。
- **模型 ST-YOLOXn 192 真机推理 ≈1.5 FPS**（664ms/帧，tensor arena 335KB，算子全兼容含 RESIZE_BILINEAR）。远低于 25FPS 目标，故**架构分工：模型做低频权威检测（1.5FPS），CV blob 做高频连续跟踪（~46FPS）**。
- 模型输出 3 个 FPN head `(1,H,W,6)` 原始 logit（`predict()` 已 dequantize 到 float32），6 通道 = `[cx_off, cy_off, w, h, obj, cls]`，需 sigmoid decode + NMS（NMS 阈值 0.45），见 [firmware/yolox_detect.py](firmware/yolox_detect.py)。
- 模型可行性诊断用 `firmware/model_probe.py`（产出 1.5FPS/664ms/335KB 等真机结论）。

### 模型资产（[models/](models/)）

- `st_yoloxn_192_float32.tflite`（3.6MB，GUI 里程碑验证用）、`st_yoloxn_192_int8.tflite`（1.2MB，**正式部署版**）、两个 `.keras`（训练中间产物）。

---

## 6. 关键操作命令

```bash
# 测试（真实开发环境）
conda run -n torchenv python -m pytest -q

# OpenMV 连接与操作（设备在 COM9）
OPENMV_PORT=COM9 python tools/openmv_repl.py probe            # 探测设备
OPENMV_PORT=COM9 python tools/openmv_repl.py ls [/flash]      # 列目录
OPENMV_PORT=COM9 python tools/openmv_repl.py cmd '<code>'     # 执行任意代码
OPENMV_PORT=COM9 python tools/openmv_repl.py run <script.py> [秒]  # 运行脚本
OPENMV_PORT=COM9 python tools/openmv_repl.py run_modules <module...> <entry.py>  # 纯RAM推送执行
OPENMV_PORT=COM9 python tools/openmv_repl.py stop             # 中断当前脚本
OPENMV_PORT=COM9 python tools/deploy_modules.py               # 部署固件模块到 /flash/lib/（NN 模块已移除）

# 数据采集（两条路径）
# ① SD 采集：RUN_MODE=collect 写 /sdcard/experiments/<ts>/frame.bin -> tools/sd_parser.py 转 CSV/JSONL
# ② VCP 直传：tools/openmv_capture.py <out.bin> [seconds] <module...> <entry.py>（板端 print hex，PC 解码）

# 部署打包（生成 /flash 布局：main.py + lib/，无 models/）
python tools/deploy_firmware.py --board <OpenMV U盘盘符>

# 时序录制 + 实时可视化（web 采集平台，record 模式推 record_sequence CV-only 录制）
python tools/openmv_live.py [port] [res] [host]      # stream: CV 实时画面/清晰度；record: 51 字段时序录制

# markdownlint 检查
npx --yes markdownlint-cli2 "*.md" "docs/**/*.md" "firmware/*.md"
```

**MCU 端运行配置**（[firmware/main.py](firmware/main.py) 顶部）：`RUN_MODE`（heartbeat/debug/collect）、`SCENARIO`（smooth/occlusion/noise/switch/mixed）、`MODE`（synthetic/real）、`RUN_ID`、`PRINT_EVERY`。

**⚠ 部署清单**：两个部署工具的模块清单**已更新**（board_config/camera/uart_protocol/scenarios/mini_pipeline/hybrid_tracker/heartbeat/data_collector）——yolox_detect/oosm 已移除（归档）；data_collector.py / record_sequence.py 对 yolox_detect 的导入已加 try/except 保护（缺模块不再 ImportError，real 模式回退纯 CV）。缺 heartbeat 会让 heartbeat 模式失败。两个工具的清单已同步。

---

## 7. 关键参数速查表

**⚠ 默认值三套不一致（接手必踩坑）**：同一参数在「各模块类默认值 / config_loader._DEFAULT_CONFIG / thresholds.yaml / firmware」多处取值不同。不传 config 直接实例化 PC 类会得到与真机不同的参数。已知不一致：

| 参数 | 代码默认值 | thresholds.yaml 真值 | 影响 |
|---|---|---|---|
| J_max | symbolic/rules.py 默认 48 | 60（mini_pipeline 也用 60） | R1 触发阈值 |
| R_base | adaptive_kalman.py 默认 25.0 | 8.0（mini_pipeline 用 8.0） | KF 测量噪声 |
| k_R | 默认 1.0 | 2.0 | 自适应 R 系数 |
| area_ref | adaptive_gain.py 默认 2000 | 5000 | 增益距离函数 |
| delta_a_burst | 默认 0.60 | 0.4 | R2 面积突变 |
| W_obs | target_switch.py 默认 3 | 5 | R2 观察窗口 |
| conf_threshold | 检测器 0.3 | 0.2（perception 段） | 检测置信度 |
| alpha | 默认 0.6 | 0.7（消融 Pareto） | 融合权重 |

**死键（改 config 不生效）**：`Q_diag`、`P_initial_diag`（state_model.py 硬编码）、`delta_a_grow/delta_a_shrink`（只用 stable/burst）、`W_confirm`（只有 config 项，无实现）。

**关键阈值/公式速查**：

- 门控：`τ_g=χ²₀.₉₅(2)=5.991`；`CHI2_95_4DOF=9.4877`（位置+尺寸）；椭圆缩放 `2.4477=√5.991`。
- NIS 一致性（A1）：`nis_chi2_low=0.103`、`nis_chi2_high=5.991`、`nis_consistency_window=100`、`nis_consistency_min_rate=0.85`。
- 遮挡外推（A4）：`occl_damp_factor=0.9`、`occl_q_inflate=1.5`、`occl_p_cap=400.0`。
- ORU 重捕获先验：`recap_pos_var=25.0`、`recap_vel_var=5.0`。
- Lyapunov（B2，局部+扰动有界）：`K_min=K_base·(1-u_max)·g_min`，临界半径 `r*=d_max/K_min`。
- HSV 红色阈值**三套并存数值不同**：common/constants.py(S=40,V=30)、candidate_filter/color_score.py+cv_fallback.py(S=102,V=77)、thresholds.yaml(102/77 OpenCV 刻度) vs config_loader 默认(0.4/0.3 归一化刻度)。标定前需统一。
- ~~KITTI 标定分位数~~（KITTI 已弃用）：`J_max=p99.5(|Δcx|)`、`eps_reacq=p95(重捕获 L2 误差)` 等均为历史 KITTI 口径，现标注工程默认，待红球运动真值标定；标定常数 `MATCH_DIST_THRESH=80`、`REACQ_DIST_FACTOR=1.8`、`MAX_LOST_AGE=90` 保留。
- 散落硬编码（不在 config，待收编）：shape_score 圆形度 0.8 / 宽高比 (0.85,1.15)；area_estimator 的 0.05/50/150；decision 的 min_distance 0.3 / max_distance 5.0 / risk_threshold 0.7 / risk 权重 0.3-0.3-0.4 / NIS 惩罚 5.0。

**Phase D 新增参数节（configs/thresholds.yaml）**：

- `distillation:` — teacher_conf_floor=0.10（推理召回下限）/ teacher_imgsz=1536 / max_infer_side=2048 / device=0；门控 teacher_conf_low=0.25 / color_low=0.20；HIGH teacher_conf_high=0.70 / color_high=0.65；weight_floor=0.10；hard_neg_loss_weight=0.5 / background_loss_weight=0.3；split_ratios=[0.7,0.15,0.15]；duplicate_hash_threshold=0.92；seed=42；**LoRA** lora_rank=16 / lora_alpha=16.0 / color_jitter=1.0（torch GPU 版 HSV 增强，0 关）+ jitter_h=5 / jitter_s=0.1 / jitter_v=0.15 + flip_aug=1.0（水平翻转）+ ciou_lambda=0.5（CIoU 回归损失，提定位）；训练链 GPU 化（增强/损失全 GPU、双缓冲、去同步）/ stage1_epochs=6 / stage1_lr=1e-3 / stage2_epochs=3 / stage2_lr=1e-4。
- `hybrid:` — schedule=trigger（fixed=仅周期）；nn_period_ms=700 / nn_min_gap_ms=400（防饿死）；roi_pad=1.5 / roi_min=24；cv_conf_min=0.35 / cv_conf_fail_frames=3；nn_miss_max=2；v2_triggers=false（V1→V2 开关）。触发条件映射 R1(跳变)/R2(面积突变)/R5(NIS)/R6(丢失)。

---

## 8. 数据集

| 数据集 | 位置 | 规模 | 用途 |
|---|---|---|---|
| ~~KITTI~~ | [data/KITTI/](data/KITTI/) | 5.9G，14962 文件 | **已弃用**（2026-08-18 用户决策，待删除）；历史用于参数标定 |
| 红球 | [data/ball_dataset/](data/ball_dataset/) | 1000 张原始（3072×4096），6 场景 | Phase D 伪标签/微调 |

**红球数据集**（静态照片集，vivo X200s 手机拍摄，非视频抽帧）：

- `p1_occlusion`(400) / `p2_red_clutter`(200) / `p3_motion_blur`(200) / `p4_scale_edge`(120) / `p5_multi_light`(60) / `p6_static_ref`(20)。
- 命名 `p{n}_NNNN.jpg`（场景短前缀 + 4 位序号，按拍摄时间戳排序，时间在 Exif）。
- 视频连续抽帧待后续用 OpenMV 录制红球运动视频后单独处理（**不是 Phase D 前置条件**；KF/Rules/FSM/Hybrid 的时序行为在真机连续帧在线处理）。

**processed/ 产物结构**（`data/ball_dataset/processed/`，由 distillation/run_pipeline.py 生成）：

- `manifest.jsonl`：全量清洗结果（corrupt/duplicate_of/quality_tags）。
- `splits.json` + `train|val|test.txt`：场景分层 70/15/15（seed=42，教师推理前冻结；实测 1000→700/150/150）。
- `teacher_records.jsonl`：RT-DETR 框 + color/shape 打分（--stage teacher 产物）。
- `labels.jsonl`：三级分级元数据契约（bbox/teacher_conf/color_score/shape_score/pseudo_weight/label_source/quality_level）。
- `tier_report.json`：三级数量统计。
- `pseudo_gt_test.json`：test 份 HIGH 框冻结为 pseudo-GT（**明确标注 NOT equivalent to human GT**）。

---

## 9. 已知问题与坑（接手必读）

1. ~~KITTI 端到端跟踪误差偏大~~（cx 97.9px/RMSE 115.3px 为历史 KITTI 口径，KITTI 已弃用，不再排查）。
2. **eps_reacq/W_max 停留工程默认（20/5）未标定**：KITTI 已弃用，需红球运动真值（OpenMV 录制视频抽帧）重新标定。
3. **红球 HSV/LAB 阈值未标定**：firmware `RED_THRESH` 已移至 `board_config.py`（RED_THRESH_1/RED_THRESH_2 占位），与 `configs/thresholds.yaml cv_supplement.hsv_*` 同步；标定工具 `calibration/calibrate_red_hsv.py` 已就绪，但**框来源需改用 CV 候选/人工标注**（原 RT-DETR 教师框 labels.jsonl 已归档）。
4. ~~占位/桩~~（已归档）：`distillation/`、`experiments/`、`deploy/`（含纯 mock 的 export_openmv.py）已于 2026-08-21 全部归档。
5. **MCU 端增益调度是 stub**：`K_gain` 恒 1.0；`temp_c` 恒 0（温度未暴露）。
6. **测试盲区**：decision 五层过滤与 APF 无专门单元测试；`calibration/__init__.py` 未导出 `nis_consistency`；`tools/openmv_mcp.py` 硬编码机器相关绝对路径。
7. **FSM 迟滞参数硬编码**：`fsm.py` 的 enter_reacq=3/leave_reacq=2/enter_lost=5 在 `__init__`，不可经 config 覆盖。
8. **常量双源**：`common/constants.py` 的 `DEFAULT_POSITION/AREA_BOUNDARIES` 标注"待标定"，各离散器又在自身硬编码同值默认。
9. **配置刻度不一致**：config_loader 默认值用归一化/360° 刻度，thresholds.yaml 用 OpenCV 0-255/0-180 刻度（详见 §7）。
10. ~~`configs/thresholds_calibrated.yaml` 空目录~~（已删除，2026-08-21 清理）。
11. **developer-log 是 append-only**：历史不可改，只能追加。
12. **web 启动硬复位竞态**（2026-08-20 新增）：openmv_live.py 启动时 `machine.reset()` 后若 5s 内未完成重枚举，首次推流 frames=0（板端实际正常），需重启 web 恢复；二次启动一般正常。测试流脚本用 `tools/openmv_repl.py run` 直接推可绕过。
13. **"移动即丢失"已修复**（2026-08-20）：根因是三个实测 bug——`_last_z` 被设成 t0 旧测量导致 NN 后速度爆炸、身份签名 2σ 过严且 ref 不漂移导致移近拒球（已改动态 EWMA 签名）、ROI 不随速度外扩。详见 developer-log。
14. **2026-08-21 架构转向清理**：实时 NN 感知链路已移除；`perception/distillation/deploy/experiments/models` 及固件 NN 代码归档至 `archive/`，NN 训练数据（teacher_ds/teacher/rtdetr/runs）、KITTI、缓存、调试脚本已删除。新重构阶段（五态 FSM、预测 ROI 候选生成、多特征数据关联、渐进式重捕获）待实现。详见 developer-log 与 [archive/README.md](archive/README.md)。

---

## 10. 文档索引（详细内容指向）

> README/README_EN 已重写为 UDCAT 叙事（2026-08-21）。方法设计以 `docs/udcat-method.md` 为准。

| 文档 | 内容 |
|---|---|
| [README.md](README.md) | 项目概述（UDCAT 叙事） |
| [docs/udcat-method.md](docs/udcat-method.md) | UDCAT 方法设计（核心：闭环/不确定性/收益成本决策/算法/贡献） |
| [docs/udcat-architecture.md](docs/udcat-architecture.md) | UDCAT 系统架构（硬件/链路/模块/实现状态） |
| [docs/theory-compute-adaptive.md](docs/theory-compute-adaptive.md) | 贡献 1 理论：计算自适应闭环 |
| [docs/theory-multi-candidate-association.md](docs/theory-multi-candidate-association.md) | 贡献 2 理论：多候选关联 + 动态权重 |
| [docs/theory-progressive-reacquisition.md](docs/theory-progressive-reacquisition.md) | 贡献 3 理论：渐进式重捕获 |
| [docs/experiments-udcat.md](docs/experiments-udcat.md) | 实验设计：消融/预算/场景/基线/指标 |
| [docs/project-management.md](docs/project-management.md) | 流程管控/规范/禁止行为（唯一权威） |
| [docs/data-collection-spec.md](docs/data-collection-spec.md) | 强制数据采集规范 |
| [docs/literature-review.md](docs/literature-review.md) | 文献综述（关键文献必须记录于此） |
| [docs/verified-literature-references.md](docs/verified-literature-references.md) | 核实后的文献清单 |
| [docs/developer-log.md](docs/developer-log.md) | 工程记录（压缩版；全量历史见 archive/docs/developer-log-2026-08-21-full.md） |
| [docs/experiments/2026-08-09-openmv-onboard-debug.md](docs/experiments/2026-08-09-openmv-onboard-debug.md) | 真机调试记录 |
| [firmware/DEPLOYMENT.md](firmware/DEPLOYMENT.md) | 固件部署工作流/记录格式契约 |
| [archive/README.md](archive/README.md) | 归档说明：NN 链路源码/权重/文档清单与恢复方法 |

---

## 11. 下一步待办（接手后优先级）

1. **UDCAT 核心实现——计算动作选择器**（贡献 1）：实现 `a* = argmax E[ΔU(a_i|U_t)]/C(a_i)` 且 `C(a_i)≤B_t`；离线用真机时序统计各动作 ΔU/C 得 lookup table；板端查表选择。
2. **UDCAT 多候选关联**（贡献 2）：预测 ROI 内生成多候选（cv_supplement/candidate_filter），NIS 门控 + 综合关联概率 + 动态权重 `w_j(U_t,motion,occlusion)`；面积变化不作硬丢失条件。
3. **UDCAT 五阶段渐进重捕获 FSM**（贡献 3）：TRACK/DEGRADED/PREDICT/LOCAL-REGIONAL-GLOBAL REACQ/LOST；搜索半径 `R_t = k√tr(P_pos)+λ_v‖v‖+λ_l·N_lost`；重捕获需身份+运动一致性验证。
4. **固件 CV-only 化**：`firmware/hybrid_tracker.py` 移除 HybridScheduler NN 触发；`data_collector.py` real 模式改纯 CV 测量（detector=None 路径已验证）；`tools/openmv_live.py` stream 模板改纯 CV。
5. **HSV/LAB 阈值标定**（`calibration/calibrate_red_hsv.py`）：框来源改用 CV 候选/人工标注（原 RT-DETR 教师框 labels.jsonl 已归档）。
6. **eps_reacq/W_max 用红球运动真值重新标定**（OpenMV 录制红球运动视频 → 抽帧 → 标定）。
7. **消融与预算实验**：按 `docs/experiments-udcat.md` 跑 B0-B6 消融 + B=5/10/15/20ms 预算实验 + 基线对比（find_blobs/KF/CamShift/MOSSE）。
8. **Phase C 实车联调**：真机分层烧录验证；NIS 一致性标定（A1，待红球运动真值就绪）。
9. **Lyapunov 稳定性完整推导**（纯理论，`control/lyapunov.py` 目前是「局部+扰动有界」启发式）。
10. 修复 §9 列出的：三套默认值不一致、死键、散落魔法数收编 config、测试盲区。

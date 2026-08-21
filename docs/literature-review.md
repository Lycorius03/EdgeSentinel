# Literature Review -- EdgeSentinel

本文档记录与 EdgeSentinel 项目相关的网络文献搜索、技术资料收集与研究总结。基于 `EdgeSentinel-implementation-guide.md` 中涉及的关键技术领域进行系统性搜索。

**创建时间**：2026-07-21
**最后更新**：2026-07-21

---

## 目录

1. [FOMO 轻量级目标检测与边缘部署](#1-fomo-轻量级目标检测与边缘部署)
2. [YOLOX-Nano / 轻量级检测器](#2-yolox-nano--轻量级检测器)
3. [STL 信号时序逻辑鲁棒性](#3-stl-信号时序逻辑鲁棒性)
4. [RT-DETR 与异构蒸馏](#4-rt-detr-与异构蒸馏)
5. [自适应卡尔曼滤波](#5-自适应卡尔曼滤波)
6. [IBVS 视觉伺服与增益调度](#6-ibvs-视觉伺服与增益调度)
7. [神经符号验证](#7-神经符号验证)
8. [OpenMV H7 Plus / Cortex-M7 部署](#8-openmv-h7-plus--cortex-m7-部署)
9. [参考文献汇总](#9-参考文献汇总)

---

## 1. FOMO 轻量级目标检测与边缘部署

### 1.1 技术概述

FOMO (Faster Objects, More Objects) 是 Edge Impulse 推出的专为微控制器优化的轻量级目标检测模型。其核心思想是将图像分割为网格，对每个网格单元进行"目标/背景"二分类，而非传统的边界框回归。FOMO 基于 MobileNetV2 优化版，通常以 TensorFlow Lite (int8 量化) 形式部署。

### 1.2 关键研究进展（2024-2025）

| 研究/项目 | 关键贡献 | 性能指标 |
| --- | --- | --- |
| DSORT-MCU (IEEE Sensors, 2024) | 自适应分块方法叠加 FOMO/TinyissimoYOLO，提升小目标检测 | F1 提升 225%，延迟 0.6-16.2ms/推理，能耗 31uJ-1.27mJ |
| Grid-Based Obstacle Detection (IEEE ACSOS-C, 2025) | 6x8 二进制障碍网格 + 时序平滑 | 检测准确率提升 13.38 个百分点，延迟小于 0.1ms |
| 工业质检 FOMO (Savonia, 2025) | MCU + OV2640 实时电池检测 | F1 96% |
| Edge Impulse + Azure IoT (Microsoft) | FOMO 在 OpenMV/ESP32 上的生产级部署 | 12 FPS，实时云流式传输 |

### 1.3 对本项目的启示

- FOMO 不做 bbox 回归的设计哲学与本项目的"冻结感知前端 + CV 补足 area"方案高度一致
- DSORT-MCU 的软 F1 损失可作为隐式 NMS 的思路值得关注
- 自适应分块方法可作为未来增强小目标检测的后备方案

---

## 2. YOLOX-Nano / 轻量级检测器

### 2.1 技术概述

YOLOX-Nano 是 YOLOX 系列中最轻量的变体，采用无锚框 (anchor-free) 解耦头架构，参数量仅约 0.9M，适合边缘设备部署。

### 2.2 核心性能指标

| 指标 | 数值 |
| --- | --- |
| 参数量 | 0.9-0.91 M |
| GFLOPs | 1.21-2.55（取决于输入尺寸） |
| Jetson Nano 推理 | 约 27.6ms (PyTorch), 约 53.6ms (含NMS, TensorRT FP16) |
| COCO AP | 约 0.57 |

### 2.3 轻量化增强

- SlimFPN：替换 PANet 的轻量 FPN 结构，参数量降至 0.64M，GFLOPs 降至 0.89
- DAM + DDFF：解耦注意力机制 + 双解耦特征融合，可达 59.52 FPS
- TensorRT FP16：推理延迟降低约 45%

### 2.4 关于 ST-YOLOX

公开文献中未找到名为 "ST-YOLOX" 的独立架构。该名称可能指结合了时空处理 (Spatio-Temporal) 的自定义变体，或 SlimFPN 增强版（ST = Slim/Structure Tuning）。项目中使用时应将其视为 FOMO 的备选/互补感知前端。

---

## 3. STL 信号时序逻辑鲁棒性

### 3.1 技术概述

信号时序逻辑 (Signal Temporal Logic, STL) 是一种用于描述连续时间信号行为的规约语言。其核心优势在于**量化鲁棒性语义 (quantitative robustness semantics)**：不仅能判断规约是否满足，还能给出"满足程度"的连续值。

### 3.2 2024 年关键进展

| 研究方向 | 关键贡献 | 来源 |
| --- | --- | --- |
| 人机交接 | 数据驱动 STL 推断人行为模型，鲁棒性度量化控制生成 | IEEE RA-L, 2024 |
| 概率验证 | 椭圆切片采样 MCMC 方法，处理高斯/高斯混合感知噪声 | 2024 |
| RTAMT 工具 | 离散时间+稠密时间 STL 监测，ROS/MATLAB 集成，接口感知 STL | 筑波大学博士论文, 2024 |
| 四值 STL | 增量验证混合系统，可提前终止 | Springer, 2024 |
| 广义均值鲁棒性 | 解决传统鲁棒性的 masking 和 locality 问题 | IEEE TAC, 2024 |
| 时变鲁棒性规划 | Bezier 曲线轨迹 + 分段时变鲁棒性 | IEEE CSL, 2024 |
| 距离鲁棒性 | Hausdorff 启发距离度量，线性时间计算 | QEST+FORMATS, 2024 |

### 3.3 对本项目的启示

- 项目中的 R1/R3/R4 规则与 STL 的组合算子语义 (min/max/always/eventually) 直接对应
- RTAMT 可以作为备选的鲁棒性计算库（但项目已决定自己实现以减轻依赖）
- 四值 STL 的早期终止思路可用于优化规则引擎的计算效率
- 广义均值鲁棒性可解决 min 算子的 information masking 问题，值得在消融实验中作为替代方案对比

---

## 4. RT-DETR 与异构蒸馏

### 4.1 技术概述

RT-DETR (Real-Time Detection Transformer) 是百度提出的实时端到端目标检测器，基于 DETR 架构但大幅提升了推理速度。相比 YOLO 系的 CNN 检测器，RT-DETR 在零样本泛化方面通常更优（Transformer 的全局注意力天然具有更好的上下文建模能力）。

### 4.2 2025 年最新进展

| 方法 | 教师 | 学生 | 蒸馏策略 | 效果 |
| --- | --- | --- | --- | --- |
| RT-DETR-FFD (Electronics, Jul 2025) | 大 RT-DETR | RT-DETR-R18+FCSM | DCGLoss（频率-通道对齐） | mAP+6.3%，参数-11.7% |
| GYS-RT-DETR (Agronomy, Jun 2025) | RT-DETR-r50 | 剪枝 RT-DETR-r18 | 特征-逻辑双蒸馏 | mAP 77.8%，模型-25.5MB |
| LADNet (Appl. Soft Comp., 2025) | RT-DETR | LADNet (MNv4s+CASE) | 逻辑驱动通道感知蒸馏 | mAP 84.1%，88.4 FPS |
| NR-DETR (IEEE, 2025) | -- | -- | 层级特征对齐+共享解码器 | 准确率+5.2% |

### 4.3 伪标签策略

- Co-DETR 伪标签范式在 2025 年 ICCV Workshop 中被用于多阶段 DETR 蒸馏
- 伪标签在 RT-DETR 蒸馏中的应用尚不如定制蒸馏损失普遍
- 本项目的 HSV 颜色过滤 + RT-DETR 置信度组合权重是一种实用的伪标签质量控制方法

### 4.4 对本项目的启示

- 本项目的异构蒸馏方案（RT-DETR 教师到 FOMO/ST-YOLOXn 学生）在 2025 年文献中未见完全相同方案，具有一定新颖性
- HSV 颜色过滤作为 domain-specific 伪标签过滤器有实用价值
- 轻量微调策略（few epoch）与文献中的"剪枝+蒸馏"路线不同，属于更低成本的适配方案

---

## 5. 自适应卡尔曼滤波

### 5.1 技术概述

传统卡尔曼滤波假设测量噪声协方差 R 固定不变，但在真实视觉追踪场景中（光照变化、遮挡、运动模糊），R 是高度非平稳的。自适应卡尔曼滤波 (AKF) 利用感知管线中的不确定性信号在线调整 R。

### 5.2 2024-2025 年主流方法

| 方法 | 不确定性来源 | 自适应机制 |
| --- | --- | --- |
| QA-MSCKF (IEEE IoT, 2026) | 新息统计 + 残差可靠性 | 双时间尺度协方差缩放 |
| CAMSCKF (IROS, 2025) | 测量聚类 + 新息 | EM-based MNCM 逐簇估计 |
| Deep Uncertainty (Draper Lab) | NN 任意+认知不确定性 | 学习多变量 Sigma(x) 输入 KF |
| CAP-VS (IEEE RAL, 2026) | 语义置信度分数 | 置信度到可靠性映射 |
| AKF-ALS (Appl. Sci., 2024) | 新息自协方差 | ALS-based Q 和 R 在线估计 |
| Variable Covariance | RANSAC inlier 数量 | 指数函数映射到 R |
| UVIO AKF (Remote Sensing, 2024) | RSSI + EOP | RSSI-EOP 因子更新 R |

### 5.3 对本项目的启示

- 本项目的 `R_t = R_base * (1 + k_R * u_t)` 属于 uncertainty-driven 路线的简洁版本
- 相比 CAP-VS 的深度学习置信度映射，项目的热力图熵不确定性 (u_t) 更轻量，适合 MCU 部署
- AKF-ALS 的自协方差最小二乘估计可作为 k_R 自适应的备选方案
- 若标定数据充分，可考虑参考 CAMSCKF 的 EM 聚类方法对不同场景的 R_base 分段标定

---

## 6. IBVS 视觉伺服与增益调度

### 6.1 技术概述

基于图像的视觉伺服 (Image-Based Visual Servoing, IBVS) 直接在图像空间定义误差并控制机器人运动，避免 3D 重建的计算开销。cx_offset 是 IBVS 的经典图像空间误差信号。

### 6.2 2024 年相关研究

| 研究 | 关键贡献 |
| --- | --- |
| Homography-Based Sampled-Data VS (IEEE CSL, 2024) | 每次采样时刻自适应调整增益，Lyapunov 证明全局渐进稳定 |
| Adaptive IBVS for Quadrotors (ICUAS, 2024) | IBVS + 目标速度估计器，Lyapunov 直接法证明收敛 |
| I&I Fuzzy Adaptive IBVS (IEEE TIV, 2024) | 浸入不变性模糊自适应 IBVS，Lyapunov 稳定性保证 |
| Predictive VS for UAVs (IEEE RAL, 2024) | 分布式预测视觉伺服，Lyapunov 稳定性证明 |

### 6.3 对本项目的启示

- 本项目的 `K_gain(t) = K_base * (1 - u_t) * g(area_t)` 增益律在 2024 文献中未见相同形式，具有一定的设计新颖性
- Costanzo et al. (2024) 的采样时刻增益自适应方法最接近本项目思路，可作为 Lyapunov 稳定性推导的参考模板
- 项目的 Lyapunov 分析尚待完成，上述文献提供了多种可直接引用的证明方法

---

## 7. 神经符号验证

### 7.1 技术概述

神经符号 (Neuro-Symbolic) 验证是 2024-2025 年 AI 安全领域的前沿方向，其核心思想是用符号化方法（形式逻辑、约束求解）为神经网络感知组件提供安全保证。

### 7.2 2024-2025 年关键进展

| 方向 | 关键贡献 | 来源 |
| --- | --- | --- |
| 统计-符号验证 | 共形预测生成状态依赖感知误差界，连接符号可达性分析 | NeuS 2025 |
| 场景组合验证 | 场景分解 + 概率抽象 + 加速证明规则 | SAIV 2025 |
| VIRO | 操作符级轻量验证，不确定性+逻辑双重检查 | 2025 |
| NeuroStrata | 可解释符号 AI 替代随机层，提升确定性/可测试性 | Feb 2025 |
| NeSy 程序合成 | 神经引导 + 符号推理 + 正确性保证 | PLDI 2025 |
| 动态逻辑张量网络 | 灵活性+可解释性+形式化三者兼顾 | Polito, 2024/2025 |

### 7.3 对本项目的启示

- 本项目的符号化模块 + DFA/STL 规则引擎正是神经符号验证的典型范式
- 与文献中的 conformal prediction 不同，本项目的符号层基于 hand-crafted 规则，更适合资源受限场景
- VIRO 的"操作符级轻量验证+早期终止"思路可以指导融合判定模块的优化
- "硬性否决+平滑融合"的分层设计在文献中是一种常用的安全保证模式

---

## 8. OpenMV H7 Plus / Cortex-M7 部署

### 8.1 硬件约束

| 参数 | 说明 |
| --- | --- |
| MCU | STM32H743II (Cortex-M7 @ 480MHz) |
| RAM | 约 1MB SRAM (含 512KB AXI SRAM) |
| Flash | 2MB |
| NPU | 无（纯 CPU 推理） |
| 输入分辨率建议 | 128x128 px（324KB RAM），上限 256x256 |

### 8.2 部署最佳实践

| 策略 | 说明 |
| --- | --- |
| muYOLO | 2024 年新提出的 MCU 专用 YOLO 检测器，3.5 FPS@128x128, 小于800KB Flash, 小于350KB RAM |
| FOMO + Edge Impulse | 从数据采集到模型部署的完整流水线，int8 量化 TFLite |
| Haar Cascades | 纯经典 CV 方法，面检测 50 FPS@HQVGA 灰度，远快于 CNN |
| LAB 颜色+形状过滤 | 对简单彩色目标，零模型开销，适合作为 ML 的 fallback |
| ROMFS 存储模型 | 直接从 Flash 执行模型，不占用 RAM |
| 128x128 最优分辨率 | 增大分辨率不改善 mAP 但 RAM 暴涨 |
| 后训练 int8 量化 | 对 muYOLO 效果与量化感知训练相当 |
| 迭代渐进剪枝 | L1-norm 每20 epoch 剪枝，可推至约 8 FPS，但精度递减 |

### 8.3 对本项目的启示

- 经典 CV 颜色分割 + 轮廓提取在 Cortex-M7 上的开销需实测验证
- 若形态学操作偏重，可降低 ROI 分辨率至 32x32 或 64x64
- 128x128 输入分辨率验证是关键——确保 FOMO 在此分辨率下精度可接受
- MCU 端实现的符号化离散模块需注意避免浮点运算（可用定点查表）
- ROMFS 部署模型 + MicroPython `ml.Model` 是最简部署路径

---

## 9. 参考文献汇总

### FOMO / Edge Detection

- Boyle, Moosmann, et al. "DSORT-MCU: Detecting Small Objects in Real Time on Microcontroller Units." *IEEE Sensors Journal*, Dec 2024.
- "Grid-Based Obstacle Detection on Edge Devices." *IEEE ACSOS-C*, 2025.
- Tasmi. "IoT Enabled Object Detection on Edge Devices." *Savonia University*, 2025.
- Microsoft. "Build an Object Detector Running on a Microcontroller Using Edge Impulse FOMO and Azure IoT."

### YOLOX / Lightweight Detectors

- Ge, Liu, et al. "YOLOX: Exceeding YOLO Series in 2021." arXiv:2107.08430.
- "SlimFPN: Lightweight Feature Pyramid Networks for Object Detection." arXiv:2209.03157.
- Shakya, El-Gayar. "Small-Object Detection at the Edge: A Pareto-Efficient Benchmark." *IEEE*, 2025.

### STL Robustness

- "Hand it to me formally! Data-driven control for human-robot handovers with STL." *IEEE RA-L*, 2024.
- "Elliptical Slice Sampling for Probabilistic Verification of Stochastic Systems with STL." 2024.
- Yamaguchi. "STL based Robustness Monitoring and Fault Localization for Autonomous Mobile Systems." *PhD Thesis, Univ. of Tsukuba*, Mar 2024.
- "Using Four-Valued STL for Incremental Verification of Hybrid Systems." *Springer*, 2024.
- "Generalized Mean Robustness for Signal Temporal Logic." *IEEE TAC*, Oct 2024.
- Yuan et al. "STL Planning With Time-Varying Robustness." *IEEE CSL*, 2024.

### RT-DETR / Knowledge Distillation

- Liang et al. "RT-DETR-FFD: A Knowledge Distillation-Enhanced Lightweight Model for Printed Fabric Defect Detection." *Electronics*, Jul 2025.
- "GYS-RT-DETR: A Lightweight Citrus Disease Detection Model Based on Adaptive Pruning and Dynamic Knowledge Distillation." *Agronomy*, Jun 2025.
- "LADNet: Wheat Scab Detection Based on Lightweight Architecture and Logic-Driven Channel Perception Distillation." *Applied Soft Computing*, 2025.
- Nguyen et al. "A Real-time Vehicle Detection Pipeline with Data-centric Enhancements and Multi-stage DETR Distillation." *ICCV Workshop*, 2025.

### Adaptive Kalman Filter

- "QA-MSCKF: A Statistically Adaptive Measurement Update Method for Visual-Inertial Odometry." *IEEE IoT Journal*, 2026.
- "CAMSCKF: A Multi-State Constraint Kalman Filter with Adaptive Multivariate Noise Parameters." *IROS*, 2025.
- Russell & Reale. "Uncertainty Quantification for Adaptive Measurement Noise in KF Based Object Tracking." *Draper Laboratory*.
- "CAP-VS: Confidence-Adaptive Predictive Visual Servoing for Unstructured Environments." *IEEE RAL*, 2026.
- "Adaptive Kalman Filter for Real-Time Visual Object Tracking Based on Autocovariance Least Square Estimation." *Applied Sciences*, 2024.

### IBVS / Visual Servoing

- Costanzo, De Maria, Natale. "Homography-Based Sampled-Data Visual Servoing." *IEEE CSL*, 2024.
- "Adaptive IBVS Based Planar Non-Holonomic Target Tracking for Quadrotors." *ICUAS*, Jun 2024.
- Jo & Chwa. "Immersion-and-Invariance Fuzzy Adaptive IBVS of Omnidirectional Mobile Robots." *IEEE TIV*, 2024.

### Neuro-Symbolic Verification

- Waite, Geng, et al. "State-Dependent Conformal Perception Bounds for Neuro-Symbolic Verification of Autonomous Systems." *NeuS*, 2025.
- Watson et al. "Scenario-Based Compositional Verification of Autonomous Systems with Neural Perception." *SAIV*, 2025.
- Park et al. "VIRO: Robust and Efficient Neuro-Symbolic Reasoning with Verification for Referring Expression Comprehension." 2025.
- Zhang et al. "NeuroStrata: Harnessing Neurosymbolic Paradigms for Autonomous CPS." Feb 2025.
- Afshari. "Neuro-Symbolic Visual Reasoning with Dynamic Logic Tensor Networks." *Politecnico di Torino*, 2024/2025.

### OpenMV / MCU Deployment

- "muYOLO: Towards Single-Shot Object Detection on Microcontrollers." arXiv:2408.15865, Aug 2024.
- OpenMV Forums. "Successful use of the OpenMV for Vehicle Detection."
- OpenMV Forums. "Tracker implementation on OpenMV H7 Plus."

---

## V2 增补（2026-08-08，32 篇已核实）

优化方案 V2 新增 5 个文献领域，全部经 WebSearch/WebFetch/Crossref/Semantic Scholar 逐篇核实真实存在，完整条目（作者/卷号/URL）见：

- **`docs/verified-literature-references.md` 五–九节**（32 篇）
- **`docs/optimization-proposal-v2.md` 第 6 节**（按支持的设计点分组）

新增领域：

| 领域 | 篇数 | 支撑设计点 |
| --- | --- | --- |
| 自适应滤波一致性（NIS/IAE/自适应 R） | 6 | V2 A1 门控一致性诊断 |
| STL 鲁棒性语义变体 | 6 | V2 C1 方法章节（min/max 语义选择论证） |
| 长期跟踪重检测轻量化 | 7 | V2 A3/A4 + REACQ 分级搜索 |
| 神经符号监控 / 不确定性量化 | 7 | V2 C1 哨兵定位 + C3 conformal 未来工作 |
| IBVS 稳定性与自适应增益 | 6 | V2 B2 Lyapunov 推导 |

---

*本文档将持续更新，记录后续搜索到的相关文献。*

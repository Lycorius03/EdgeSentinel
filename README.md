# EdgeSentinel — UDCAT

不确定性驱动的计算自适应连续视觉跟踪（Uncertainty-Driven Compute-Adaptive Tracking，UDCAT）在资源受限 MCU 上的参考实现。

**核心问题**：MCU 没有足够算力，不能每一帧都做昂贵视觉处理。系统应该根据「当前目标有多不确定」决定下一帧投入多少视觉计算。

[English Version](README_EN.md)

---

## 概述

EdgeSentinel 面向资源受限 MCU（OpenMV H7 Plus / STM32H743，Cortex-M7 @ 480MHz，无 NPU，~1MB SRAM）上的**实时连续视觉目标追踪**。核心是「统一目标状态驱动的连续跟踪」：高频经典 CV 在预测 ROI 内生成多个候选，经多特征数据关联与卡尔曼状态估计维持轨迹，状态不确定性同时驱动计算级别、空间搜索范围、观测关联与失效恢复，形成闭环。不依赖持续深度学习推理。最终输出固定三元组 `(cx_offset, detected, area)` 经 UART 下发下游 STM32。

## 核心思想

```text
State → Uncertainty → Compute → Observation → State
```

- 状态不确定性 $U_t$ 由位置协方差、运动突变、观测置信度与连续无观测程度共同刻画；
- 每帧选择「单位计算成本带来最大不确定性下降」的视觉动作（小 ROI 跟踪 / 扩 ROI 多候选 / 大 ROI 增强特征 / 全图重捕获）；
- 不确定性越高投入计算越多，信息恢复后不确定性下降、计算回落到低位——系统是一个**闭环控制器**而非固定 pipeline。

## 三大贡献

1. **不确定性驱动的计算自适应跟踪框架**：建立状态不确定性 ↔ 视觉搜索复杂度 ↔ 计算预算的闭环，以收益/成本准则动态选择视觉处理等级。
2. **不确定性感知多候选关联机制**：将运动预测、NIS、颜色、尺度、形状等异质证据统一到状态估计，并依当前状态动态调整观测源权重。
3. **预测不确定性驱动的渐进式重捕获机制**：按协方差、运动与失观测时间逐步扩大搜索区域，使系统从短时退化自主恢复到全局重捕获。

## 系统链路

```text
摄像头采集 → KF 预测目标位置 → 预测 ROI 内生成 CV 候选 → 多特征关联
→ KF 更新目标状态 → 输出 (cx_offset, detected, area) → 异常时渐进式重捕获
```

## 模块划分

| 模块 | 职责 |
|---|---|
| [firmware/](firmware/) | MCU 端无 numpy 实现：CVTracker（ROI 候选 + 身份签名）、MiniKF、规则与融合、采集 |
| [tracking/](tracking/) | NSA-KF 状态估计 + NIS 门控 + ORU（PC 侧全精度） |
| [cv_supplement/](cv_supplement/) | HSV 分割 / 形态学 / 轮廓 / 面积估计 |
| [candidate_filter/](candidate_filter/) | 颜色 / 圆度评分 + 纯 CV 候选源 |
| [symbolic/](symbolic/) | 五维离散化 + STL 规则 + 融合（模块） |
| [decision/](decision/) | 五层过滤 + FSM + APF（模块） |
| [control/](control/) | IBVS 增益调度（模块） |
| [uart/](uart/) | 7 字节冻结帧协议（禁止改动） |
| [calibration/](calibration/) | HSV 标定 + NIS 一致性 + 阈值标定 |
| [common/](common/) | 类型 / 配置 / 日志 / 采集基类 |
| [tools/](tools/) | REPL / 采集 / 解析 / 部署 / 可视化 |

## 运行环境

- **开发环境**：Python 3.11，conda 环境 `torchenv`；opencv-python、numpy、pyyaml、pytest。
- **部署环境**：OpenMV H7 Plus（固件 v5.0.0，OV5640 csi，串口 COM9）。

```bash
# 测试
python -m pytest -q

# OpenMV 连接（设备在 COM9）
OPENMV_PORT=COM9 python tools/openmv_repl.py probe
OPENMV_PORT=COM9 python tools/deploy_modules.py      # 部署固件模块到 /flash/lib/

# 时序录制 + 实时可视化（web 采集平台）
python tools/openmv_live.py
```

## 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `tau_g` | 5.991 | NIS 马氏门控（χ²₀.₉₅(2)） |
| `J_max` | 60 | 帧间位置跳变容忍上限 |
| `W_max` | 5 | 遮挡消失最大容忍帧数 |
| `alpha` | 0.7 | 异源融合权重 |
| `R_base` | 8.0 | KF 测量噪声基值 |

## 数据集

- `data/ball_dataset/`：1000 张红球静态图（6 场景），用于 HSV 标定、算法开发与鲁棒性测试。
- `data/ball_video/`：1033 帧真机时序（5 组 run），用于连续跟踪率 / 恢复时间评测。

数据为本地研究资产，不入 git 仓库（详见 `.gitignore`）。

## 项目规范

- 文件名英文（代码 snake_case，文档 kebab-case），无 emoji。
- 正式代码注释 ≤ 1 行，同文件语言一致；单文件 ≤ 500 行；零循环依赖。
- 文档 markdownlint 零警告；每次代码变更在 `docs/developer-log.md` 记录。
- 关键文献记录于 `docs/literature-review.md`。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/udcat-method.md](docs/udcat-method.md) | UDCAT 方法设计（核心） |
| [docs/udcat-architecture.md](docs/udcat-architecture.md) | 系统架构与实现状态 |
| [docs/theory-compute-adaptive.md](docs/theory-compute-adaptive.md) | 贡献 1 理论 |
| [docs/theory-multi-candidate-association.md](docs/theory-multi-candidate-association.md) | 贡献 2 理论 |
| [docs/theory-progressive-reacquisition.md](docs/theory-progressive-reacquisition.md) | 贡献 3 理论 |
| [docs/experiments-udcat.md](docs/experiments-udcat.md) | 实验设计（消融/预算/场景/基线） |
| [docs/developer-log.md](docs/developer-log.md) | 工程记录 |

## 许可

[MIT License](LICENSE)，Copyright (c) 2026 [Lycorius03](https://github.com/Lycorius03)。

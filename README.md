# EdgeSentinel — UDCAT

不确定性驱动的计算自适应连续视觉跟踪（Uncertainty-Driven Compute-Adaptive Tracking，UDCAT）在资源受限 MCU 上的参考实现。

**核心问题**：MCU 没有足够算力，不能每一帧都做昂贵视觉处理。系统应该根据「当前目标有多不确定」决定下一帧投入多少视觉计算。

[English Version](README_EN.md)

---

## 为什么选择 UDCAT

针对「极低算力 MCU 上的连续视觉目标跟踪」这一难题：

- **零深度学习推理**：实时链路为纯经典 CV + 卡尔曼滤波，无需 NPU 与模型推理。神经网络在目标 MCU 上实测仅 ~1.5FPS，无法满足实时性；UDCAT 以无推理代价实现高频连续跟踪。
- **不确定性驱动的自适应计算**：每帧在计算预算内选择「单位成本收益最高」的视觉动作，把有限算力花在刀刃上，实现实时性与跟踪可靠性的自适应权衡。
- **强鲁棒与自主恢复**：多候选关联抗背景干扰，渐进式重捕获使系统在短暂失效（遮挡、快速移出视野）后自主恢复轨迹。
- **全链路离线可标定**：核心零训练成本，收益/成本决策表可由真机数据离线标定，板端仅需查表与少量运算。
- **冻结输出接口**：固定三元组 `(cx_offset, detected, area)`，便于接入下游 STM32 控制闭环。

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

## 仓库结构

| 目录 | 职责 |
|---|---|
| [src/udcat/](src/udcat/) | UDCAT 算法核心（PC 侧，可安装包）：`compute` 计算动作选择、`association` 多候选关联、`reacquisition` 渐进重捕获、`perception` 视觉候选、`tracking` 状态估计、`symbolic`/`decision` 规则与决策、`output` UART 输出、`calibration` 标定 |
| [firmware/openmv/](firmware/openmv/) | OpenMV H7 Plus 的 MicroPython 适配与部署源码（无 numpy），`deployment_manifest.yaml` 驱动部署 |
| [tools/](tools/) | 设备工具（device/capture/deployment/parsing/validation/visualization） |
| [configs/](configs/) | 版本化运行时参数（thresholds.yaml） |
| [tests/](tests/) | 单元 / 集成 / 兼容 / 回归测试 |

## 运行环境

- **开发环境**：Python 3.11 及以上，NumPy、OpenCV（可选视觉依赖）、pytest。
- **部署环境**：OpenMV H7 Plus / STM32H743（Cortex-M7 @ 480MHz，无 NPU，~1MB SRAM，OV5640 csi）。

```bash
# 安装 PC 侧开发包
python -m pip install -e ".[dev,vision]"

# 测试
python -m pytest -q

# OpenMV 设备操作（串口可用 OPENMV_PORT 覆盖工具默认值）
OPENMV_PORT=<serial-port> python tools/device/openmv_repl.py probe
OPENMV_PORT=<serial-port> python tools/deployment/deploy_modules.py   # 部署固件模块到 /flash/lib/

# 时序录制 + 实时可视化（web 采集平台）
python tools/capture/openmv_live.py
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

数据集为本地研究资产，不随仓库分发（见 `.gitignore`）；实验评测结果将在相应实验完成后补充。

## 项目规范

- 文件名英文（代码 snake_case，文档 kebab-case），无 emoji。
- 正式代码注释 ≤ 1 行，同文件语言一致；单文件 ≤ 500 行；零循环依赖。
- 新算法代码进入 `src/udcat/`，硬件适配进入 `firmware/openmv/`，设备工具进入 `tools/`。

## 许可

[MIT License](LICENSE)，Copyright (c) 2026 [Lycorius03](https://github.com/Lycorius03)。

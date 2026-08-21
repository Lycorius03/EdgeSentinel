# UDCAT 系统架构

UDCAT（Uncertainty-Driven Compute-Adaptive Tracking）在真实 MCU 平台上的系统实现架构：硬件平台、链路分工、模块地图与当前实现状态。

## 1. 硬件平台

| 项 | 规格 |
|---|---|
| 目标 MCU | OpenMV Cam H7 Plus / STM32H743，Cortex-M7 @ 480MHz，无 NPU |
| 内存 | ~1MB SRAM + 32MB SDRAM |
| 摄像头 | OV5640 5MP（csi 模块），无自动对焦（手动调焦） |
| 固件 | OpenMV v5.0.0（MicroPython 1.28），无 numpy |
| 通信 | USB VCP（COM9，MicroPython raw REPL）与 UART 输出 |
| 输出接口 | 固定三元组 `(cx_offset, detected, area)` 经 7 字节 UART 帧下发 STM32 |

## 2. 系统链路

```text
摄像头采集
   ↓
KF 预测目标位置（状态 + 不确定性）
   ↓
预测 ROI 内生成多个 CV 候选
   ↓
多特征数据关联（位置/颜色/面积/圆度/运动）
   ↓
KF 更新目标状态（含身份签名）
   ↓
输出目标位置（cx_offset, detected, area）
   ↓
异常时渐进式重捕获（ROI 逐步扩大 → 全局）
```

传统 CV 不作为独立最终检测器：在预测 ROI 内生成候选区域，综合位置距离、颜色相似度、面积/尺度、圆度与运动方向评分，从多个候选中选择与历史轨迹最一致的目标。面积变化不再作为立即丢失目标的硬条件（解决手部遮挡、近距离拿球造成的面积突变）。

## 3. 模块地图

| 模块 | 职责 | UDCAT 中角色 |
|---|---|---|
| [firmware/](../firmware/) | MCU 端无 numpy 微型实现 | CVTracker（ROI 内候选生成 + 动态身份签名）、MiniKF（状态估计）、MiniRules/fuse（规则与融合）、采集框架 |
| [tracking/](../tracking/) | NSA-KF + NIS 门控 + ORU | 核心状态估计器（PC 侧全精度版） |
| [cv_supplement/](../cv_supplement/) | HSV 分割/形态学/轮廓/面积估计 | 候选生成与外观特征 |
| [candidate_filter/](../candidate_filter/) | 颜色/圆度评分 + 纯 CV 候选源 | 多候选特征评分 |
| [symbolic/](../symbolic/) | 五维离散化 + STL 规则 + 融合 | **模块**：时序规则判断状态（TRACK/DEGRADED/PREDICT/REACQ） |
| [decision/](../decision/) | 五层过滤 + FSM + APF | **模块**：状态机与输出决策 |
| [control/](../control/) | IBVS 增益调度 | **模块**：视觉伺服增益 |
| [uart/](../uart/) | 7 字节冻结帧协议 | 冻结输出接口（不可改） |
| [calibration/](../calibration/) | HSV 标定 + NIS 一致性 + 阈值标定 | 参数标定 |
| [common/](../common/) | 类型/配置/日志/采集基类 | 基础设施 |
| [tools/](../tools/) | REPL/采集/解析/部署/可视化 | 开发与数据工具 |

实时 NN 感知（ST-YOLOXn）已移除，相关源码/模型/训练数据归档在 `archive/`（本地历史，不入库）。

## 4. firmware / PC 分工

- **firmware**：无 numpy 微型实现（`CVTracker` / `MiniKF` / `MiniRules` / `fuse` / `data_collector` 采集 / `record_sequence` 时序录制），承担真机实时链路与数据采集。
- **PC 侧**：`tracking`/`symbolic`/`decision`/`cv_supplement` 全精度实现，用于参数标定、离线验证与消融实验；`tools/` 负责连接、部署、解析与可视化。

## 5. 数据资产

| 数据 | 规模 | 用途 |
|---|---|---|
| 红球静态图 `data/ball_dataset/` | 1000 张，6 场景（遮挡/红色干扰/运动模糊/尺度/光照/参考） | HSV 标定、算法开发、鲁棒性测试 |
| 真机时序 `data/ball_video/` | 1033 帧，5 组 run（97.6% 红球可见） | 时序行为验证、连续跟踪率/恢复时间评测 |

数据为本地研究资产，不入 git 仓库（`data/` 在 `.gitignore`）。

## 6. 当前实现状态

诚实标注，避免文档与代码脱节：

| 组件 | 状态 |
|---|---|
| CVTracker（ROI 内 blob 跟踪 + 动态身份签名） | 已实现（firmware） |
| MiniKF / MiniRules / fuse（KF + 规则 + 融合） | 已实现（firmware） |
| 数据采集（data_collector / record_sequence） | 已实现（NN 路径已停用，回退纯 CV） |
| 多候选生成与特征评分（cv_supplement / candidate_filter） | PC 侧已有基础，需按 UDCAT 候选模型重构 |
| 计算动作选择器 a*（收益/成本决策） | 待实现（UDCAT 核心创新） |
| 多候选关联动态权重 w_j(U_t, motion, occlusion) | 待实现 |
| 五阶段渐进重捕获 FSM（TRACK/DEGRADED/PREDICT/REACQ/LOST） | 待重构（当前 FSM 为旧状态定义） |

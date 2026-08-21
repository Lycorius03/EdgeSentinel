# EdgeSentinel 优化方案 V2：算法机制深化 + 项目收尾补全 + 论文强化

> 生成日期：2026-08-08
> 依据：V1 优化方案（R5/R6/R7/ORU，已实施）与 `docs/verified-literature-references.md`（文献清单，V2 扩充至 5 领域）
> 文献核验：本方案引用的全部论文经 WebSearch/WebFetch/Crossref/Semantic Scholar 逐篇核实真实存在（见第 6 节）

---

## 1. 可行性结论（两份草案）

两份草案均**可行且已实施**（V1，测试 56→83）。V2 在已实施基础上深化，不动现有架构。

| 草案 | 结论 | 实施状态 |
| --- | --- | --- |
| 草案 1（R5/R6/R7 门控 STL 形式化） | 可行，采纳但需裁剪 | V1 已实施：R5 马氏门控、R5′ 融合通道、R6 持续丢失、R7 有界重捕获 + IsOriginalTrack |
| 草案 2（四问题文献调研） | 可行，映射正确 | V1 已实施：OC-SORT 式 ORU 回溯修正（轻量版） |

**草案未覆盖、V2 补上的两个洞**：

- **自适应 R 破坏 NIS 卡方假设**：R_t 时变使 NIS 不再严格服从 χ²(2)，固定 τ_g=5.991 的统计有效性存疑（文献：Chen 2023、Barak Or 2025）
- **R4 重现预测用单点外推**：浪费 KF 运动模型，且与 R5 测量空间不一致

---

## 2. 算法机制深化（4 项，V2 A1–A4，本版已实施）

### A1. NIS 门控一致性（R5 统计有效性保障）

**问题**：自适应 R 时变 + 门控截断（selection-induced contraction）使 NIS 偏离卡方分布，固定阈值门控的 95% 语义不成立。

**设计**（已实施 `tracking/gating.py::nis_consistency_rate`）：

- **标定**：Phase C 硬件数据上统计 NIS 经验分布 vs χ²(2)；相对偏差 > 20% 时把 τ_g 替换为经验 p95（标定项，进 `configs/thresholds.yaml`）
- **运行时诊断**：滑动窗口一致性率 = NIS∈[χ²₀.₀₅(2)=0.103, χ²₀.₉₅(2)=5.991] 的帧比例，理论 ≈ 90%；低于 `nis_consistency_min_rate`（默认 0.85）标记 R 标定漂移
- **零新增 MCU 开销**：采集日志已含 NIS 字段，仅需在 PC 端统计

**新增参数**：`nis_consistency_window` / `nis_chi2_low` / `nis_chi2_high` / `nis_consistency_min_rate`

### A2. R4 重现位置基准升级（统一数学工具）

**问题**：R4 用 `prev_cx` 单点外推做重现预测，浪费 KF 运动模型，且与 R5 测量空间不一致。

**设计**（已实施 `symbolic/rules.py`）：

- `evaluate()` 新增可选参数 `predicted_cx`（KF 预测位置 H·x_pred）与 `r4_tolerance`
- 重现帧预测基准 = `predicted_cx`（含速度外推），回退 `prev_cx` 向后兼容
- `r4_tolerance` 可由置信椭圆自适应：`τ_r4 = max(ε_reacq_min, 椭圆半长轴)`，REACQ 期间协方差扩大本应允许更大重现误差（与 R7 容忍逻辑自洽）
- 效果：R4/R5/R5′ 共享同一 NIS 马氏距离数学量，代码与论文统一

### A3. IsOriginalTrack 颜色一致性（多球身份区分）

**问题**：V1 IsOriginalTrack 只用尺寸一致性，多球场景区分度不足。

**设计**（已实施 `symbolic/rules.py`）：

- `IsOriginalTrack = gate ∧ size_ok ∧ color_ok`
- `color_ok = |color_match_score − ref_color| ≤ eps_color`；`ref_color` 在 W_confirm 首次确认时记录，`color_match_score` 已在 Stage B 计算——复用 ≈ 零额外 MCU 开销
- `eps_color` 进配置，Phase D 用红球数据标定

**新增参数**：`symbolic.eps_color`（默认 0.2）

### A4. 遮挡期外推发散控制（带范围预测不无限膨胀）

**问题**：LOST 期间纯外推，速度不变、P 无上限 → R7 位置门控范围越扩越大、失去区分力。

**设计**（已实施 `tracking/adaptive_kalman.py::predict_occluded`）：

- **速度阻尼**：遮挡第 k 帧预测前 `v ×= occl_damp_factor^k`（承认目标可能减速/转向）
- **Q 通货膨胀**：遮挡期过程噪声 `× occl_q_inflate`（承认运动模型更不可信）
- **P 上限**：位置方差 `P_pos ≤ occl_p_cap`（防置信椭圆无限膨胀）
- 与 ORU 互补：发散控制让 LOST 期间预测本身更合理，ORU 在重捕获时重置

**新增参数**：`occl_damp_factor` / `occl_q_inflate` / `occl_p_cap`

---

## 3. 项目收尾补全（2 项，本版已实施）

### B1. FSM ↔ R6/R7 显式接线

**问题**：R6/R7 在 `symbolic/rules.py` 已实现，但 `decision/fsm.py` 未调用（用自己等价的迟滞计数器）。

**设计**（已实施 `decision/fsm.py`）：

- `FSMManager.update()` 新增 `r6_confirmed_lost` / `r7_window_exhausted` 注入点
- R6 确认丢失 → 覆盖为 `CONFIDENCE_LOW`，经 3 帧迟滞进入 `TARGET_REACQUIRE`
- R7 窗口耗尽 → 覆盖为 `TIMEOUT` → `LOST`（触发 RE-INIT）；**确定性规则判定，不套用防抖迟滞**（区别于噪声驱动进 LOST 的 5 帧迟滞）
- 同帧 R6/R7 并存时 R7 优先（R7 是更晚阶段）
- 保持 FSM 为状态持有者、rules 为规则引擎，通过事件接口对接

**意义**：论文"规则引擎驱动状态机"叙事成立，消除两套平行计数器。

### B2. Lyapunov 稳定性推导补全

**现状**：`control/lyapunov.py` 为骨架（V=e²/2、dV/dt 数值近似），缺对增益律的解析分析。

**设计**（已实施 `control/lyapunov.py`）：

- 增益律 `K(t) = K_base·(1-u_t)·g(area_t)`，`g(area)=clip(area_ref/area, g_min, g_max)`
- 误差动态 `ė = -K(t)·e + d(t)`，d 为扰动（含深度/结构不确定）
- 候选 Lyapunov 函数 `V = e²/2`：
  - `V̇ ≤ -K_min·e² + |e|·d_max`
  - `K_min = K_base·(1-u_max)·g_min > 0`（下界存在）
  - 临界半径 `r* = d_max / K_min`：`|e| > r*` 时 `V̇ < 0`，误差收缩
- 新增方法：`gain_lower_bound` / `convergence_bound` / `bound_dv` / `is_dv_negative`
- **诚实标注**：局部稳定性 + 扰动有界假设（d_max 由结构不确定界支撑，见 Malis et al. 2010），不写"全局渐近稳定"

---

## 4. 论文强化

### C1. 方法叙事

- **统一数学工具**：马氏距离/NIS 贯穿 R4/R5/R5′，规则引擎共享同一测量空间（支撑问题四"带范围预测"）
- **NIS 一致性论证**：R5 门控的统计有效性不再是假设，而是"理论 90% vs 实测"的可诊断指标（A1）
- **置信椭圆 = 带范围预测输出**：协方差椭圆（问题四输出）真正进入 R4 容许域与 R7 判据
- **哨兵定位文献支撑**：运行时监控 DNN 感知（Cheng et al. 2023）、状态相关 conformal 符号验证（Geng et al. 2025）

### C2. 新增指标（采集日志已覆盖或可扩展）

| 指标 | 含义 | 支撑贡献 |
| --- | --- | --- |
| NIS 一致性率 | 滑动窗内 NIS∈χ²界的帧比例（理论 90%） | 贡献 1 可信度 |
| 门控激活率 / 裕度分布 | R5 门控行为统计 | 贡献 2 |
| 椭圆膨胀率 | 遮挡期 P 增长速率 | 贡献 1/4 |
| R7 重捕获鲁棒性 | 已采集（rho_R7） | 贡献 2 |

### C3. 未来工作（写进论文但不实施）

- conformal prediction 给 `final_confidence` 加分布无关校准界（Timans et al. 2024 ECCV、Angelopoulos & Bates 2023、Geng et al. 2025）
- epistemic/aleatoric 不确定性分解词汇（Kendall & Gal 2017）

---

## 5. 实施记录（本版变更）

| 模块 | 变更 | 测试 |
| --- | --- | --- |
| `tracking/adaptive_kalman.py` | A4 `predict_occluded` + 3 配置 | 5 新增 |
| `tracking/gating.py` | A1 `nis_consistency_rate` | 4 新增 |
| `symbolic/rules.py` | A2 `predicted_cx`/`r4_tolerance`；A3 `eps_color`/颜色谓词 | 6 新增 |
| `decision/fsm.py` | B1 R6/R7 事件注入 + R7 免迟滞 | 7 新增（新文件 `decision/tests/test_fsm.py`） |
| `control/lyapunov.py` | B2 有界扰动分析 4 方法 | 7 新增（新文件 `control/tests/test_lyapunov.py`） |
| `configs/thresholds.yaml` | A1/A3/A4 参数 | — |

测试：83 → 112 全部通过。

**待办（Phase B/C 硬件数据到位后）**：

- [ ] NIS 经验分布标定，必要时替换 τ_g
- [ ] `firmware/mini_pipeline.py` 同步 A4 发散控制（无 numpy 版）
- [ ] 红球数据到位后标定 `eps_color`、`occl_damp_factor` 等
- [ ] `eps_reacq`/`W_max` 用 KITTI tracking 真值或红球轨迹标定

---

## 6. V2 核验文献清单（32 篇，论文引用用）

> 全部经 WebSearch/WebFetch/Crossref/Semantic Scholar 核实真实存在。完整条目（含作者/卷号/URL）见 `docs/verified-literature-references.md`。

### 6.1 自适应滤波一致性（A1 依据）

1. Chen, Biggie, Ahmed, Julier, Heckman, "Kalman Filter Auto-tuning through Enforcing Chi-Squared Normalized Error Distributions with Bayesian Optimization," arXiv:2306.07225, 2023.
2. Or, "Selection-Induced Contraction of Innovation Statistics in Gated Kalman Filters," arXiv:2512.18508, 2025.
3. LaMountain, Vila-Valls, Closas, "Measurement noise covariance estimation in Gaussian filters: an online Bayesian solution," EURASIP J. Adv. Signal Process., 2025.
4. Mehra, "On the identification of variances and adaptive Kalman filtering," IEEE TAC, AC-15(2):175–184, 1970.
5. Sun et al., "An Improved Innovation Adaptive Kalman Filter for Integrated INS/GPS Navigation," Sustainability, 14(18):11230, 2022.
6. Ranasinghe et al., "Adaptive Measurement Noise for Robust Kalman Filtering in Smart Beehive Telemetry," IEEE Access, 2026.

### 6.2 STL 鲁棒性语义变体（C1 方法章节依据）

1. Donzé, Maler, "Robust Satisfaction of Temporal Logic over Real-Valued Signals," FORMATS 2010, LNCS 6246:92–106.
2. Fainekos, Pappas, "Robustness of temporal logic specifications for continuous-time signals," TCS, 410(42):4262–4291, 2009.
3. Rizk, Batt, Fages, Soliman, "A general computational method for robustness analysis…," Bioinformatics, 25(12):i169–i178, 2009.
4. Haghighi, Mehdipour, Bartocci, Belta, "Control from Signal Temporal Logic Specifications with Smooth Cumulative Quantitative Semantics," CDC 2019.
5. Mehdipour, Vasile, Belta, "Generalized Mean Robustness for Signal Temporal Logic," IEEE TAC, 70(3):1949–1956, 2025.
6. Bartocci et al., "Specification-Based Monitoring of Cyber-Physical Systems: A Survey…," LNCS 10457:135–175, 2018.

### 6.3 长期跟踪重检测轻量化（A3/A4 + REACQ 设计依据）

1. Zhao et al., "Effective Local and Global Search for Fast Long-Term Tracking," IEEE TPAMI, 45(1):460–474, 2023.
2. Dai et al., "High-Performance Long-Term Tracking with Meta-Updater," CVPR 2020.
3. Voigtlaender, Luiten, Torr, Leibe, "Siam R-CNN: Visual Tracking by Re-Detection," CVPR 2020.
4. Bhat, Danelljan, Van Gool, Timofte, "Learning Discriminative Model Prediction for Tracking (DiMP/LT-DiMP)," ICCV 2019.
5. Yan et al., "LightTrack: Finding Lightweight Neural Networks for Object Tracking via One-Shot Architecture Search," CVPR 2021.
6. Valmadre et al., "Long-term Tracking in the Wild: A Benchmark (OxUvA)," ECCV 2018.
7. Lukežič et al., "Now you see me: evaluating performance in long-term visual tracking (VOT-LT)," ECCVW 2018, LNCS 11129.

### 6.4 神经符号监控 / 不确定性量化（C1 哨兵定位 + C3 未来工作依据）

1. Geng, Waite, Turnquist, Ivanov, Ruchkin, "Statistical-Symbolic Verification of Perception-Based Autonomous Systems using State-Dependent Conformal Prediction," arXiv:2512.02893, 2025.
2. Kapoor et al., "Runtime Monitoring of Perception-Based Autonomous Systems via Embedding Temporal Logic," arXiv:2605.12651, 2026.
3. Timans, Straehle, Sakmann, Nalisnick, "Adaptive Bounding Box Uncertainties via Two-Step Conformal Prediction," ECCV 2024 (Oral).
4. Cheng, Luttenberger, Yan, "Runtime Monitoring DNN-Based Perception," arXiv:2310.03999, 2023.
5. Hashemi, Křetínský, Rieder, Schmidt, "Runtime Monitoring for Out-of-Distribution Detection in Object Detection Neural Networks," FM 2023.
6. Angelopoulos, Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," Found. Trends Mach. Learn., 6(3-4), 2023.
7. Kendall, Gal, "What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?," NIPS 2017.

### 6.5 IBVS 稳定性与自适应增益（B2 Lyapunov 依据）

1. Chaumette, Hutchinson, "Visual servo control. I. Basic approaches," IEEE Robot. Autom. Mag., 13(4):82–90, 2006.
2. Malis, Mezouar, Rives, "Robustness of Image-Based Visual Servoing With a Calibrated Camera in the Presence of Uncertainties in the Three-Dimensional Structure," IEEE Trans. Robot., 26(1):112–120, 2010.
3. Fried, Lizarralde, Leite, "Adaptive Image-based Visual Servoing with Time-varying Learning Rates for Uncertain Robot Manipulators," ACC 2022, pp. 3838–3843.
4. Taherian, Mazinan, Aliyari-Shoorehdeli, "Image-based visual servoing improvement through utilization of adaptive control gain…," Comput. Electr. Eng., 83:106580, 2020.
5. Zhan et al., "Target Size Adaptive PID Control Method for Gimbal Visual Servo," IHMSC 2025, pp. 102–105.
6. Liu, Zhang, Lv, Yuan, "CAP-VS: Confidence-Adaptive Predictive Visual Servoing for Unstructured Environments," IEEE Robot. Autom. Lett., 11(3):3462–3469, 2026.

---

*本文档为优化方案 V2 设计稿与实施记录。文献信息以核验结果为准，正式投稿前按出版社模板复核 DOI。*

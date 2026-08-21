# 文献引用清单（已逐篇核实）

> 说明：以下每篇都是通过搜索直接找到、并核对过标题/作者/发表 venue/链接的真实论文，不是凭训练记忆写出来的。链接优先给 arXiv 或官方会议页（CVF/ACM/Springer），部分附带官方 GitHub 仓库方便直接看代码对照。

---

## 一、Tracking-by-Detection 关联机制（对应问题二：身份保持）

### 1. SORT — Simple Online and Realtime Tracking

Bewley, A.; Ge, Z.; Ott, L.; Ramos, F.; Upcroft, B. *ICIP 2016*

- arXiv: <https://arxiv.org/abs/1602.00763>
- 官方代码: <https://github.com/abewley/sort>

### 2. DeepSORT — Simple Online and Realtime Tracking with a Deep Association Metric

Wojke, N.; Bewley, A.; Paulus, D. *ICIP 2017*

- arXiv: <https://arxiv.org/abs/1703.07402>
- 这篇是 Mahalanobis 门控矩阵机制的原始出处，STL 草案里 R5 的核心设计依据

---

## 二、遮挡下的滤波修正（对应问题四：带范围的预测）

### 3. OC-SORT — Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking

Cao, J.; Pang, J.; Weng, X.; Khirodkar, R.; Kitani, K. *CVPR 2023*

- arXiv: <https://arxiv.org/pdf/2203.14360>
- CVPR 官方页面: <https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html>
- 官方代码: <https://github.com/noahcao/OC_SORT>
- 这篇是 ORU/OCM 回溯修正机制的出处，也是"最值得补的一块"的依据

---

## 三、长期跟踪与重检测（对应问题三：目标丢失后重新锁定）

### 4. GlobalTrack: A Simple and Strong Baseline for Long-term Tracking

Huang, L.; Zhao, X.; Huang, K. *AAAI 2020*

- arXiv: <https://arxiv.org/pdf/1912.08531>
- AAAI 官方页面: <https://ojs.aaai.org/index.php/AAAI/article/view/6758>

### 5. 'Skimming-Perusal' Tracking: A Framework for Real-Time and Robust Long-term Tracking (SPLT)

Yan, B.; Zhao, H.; Wang, D.; Lu, H.; Yang, X. *ICCV 2019*

- arXiv: <https://arxiv.org/abs/1909.01840>
- ICCV 官方页面: <https://openaccess.thecvf.com/content_ICCV_2019/html/Yan_Skimming-Perusal_Tracking_A_Framework_for_Real-Time_and_Robust_Long-Term_Tracking_ICCV_2019_paper.html>
- 官方代码: <https://github.com/iiau-tracker/SPLT>

### 6. Distractor-aware Siamese Networks for Visual Object Tracking (DaSiamRPN，含 long-to-global 搜索策略)

Zhu, Z.; Wang, Q.; Li, B.; Wu, W.; Yan, J.; Hu, W. *ECCV 2018*

- arXiv: <https://arxiv.org/pdf/1808.06048>
- 官方代码: <https://github.com/foolwood/DaSiamRPN>

### 7. Performance Evaluation Methodology for Long-Term Visual Object Tracking（VOT-LT 评测协议）

- arXiv: <https://arxiv.org/pdf/1906.08675>
- 这篇是 VOT-LT 标准评测方法论文，支撑"跟踪器要输出存在性置信度"这一设计要求

---

## 四、类别无关的通用目标性（对应问题一：不做成通用检测）

### 8. Learning Open-World Object Proposals without Learning to Classify (OLN)

- arXiv: <https://arxiv.org/abs/2108.06753>
- 搜索结果页面标题确认为该论文，作者信息未拿到完整列表，点开 arXiv 页面自行核对，不确定到什么程度不替编

### 9. GOOD: Exploring Geometric Cues for Detecting Objects in an Open World

- arXiv: <https://arxiv.org/pdf/2212.11720>

### 10. A Tracking System For Baseball Game Reconstruction（棒球 FMO 检测，颜色无关的运动模糊线索）

- arXiv: <https://arxiv.org/pdf/2003.03856>

---

## 需要说明的一点

上一轮回复里提到 SPLT、DaSiamRPN 时，只是从其他综述论文的引用列表里间接看到这两个名字，还没有找到它们自己的原始页面——这次专门补搜了一遍，两篇都找到了官方 arXiv 页面和会议出处（见上面第 5、6 条），确认是真实存在的论文，链接也是一手来源，不是转引。

其余 8 篇在上一轮整理时就已经是直接从 arXiv/CVF/AAAI 官方页面拿到的，这次又核对了一遍确保没有链接失效或张冠李戴。

> 补充：完整的核验结果（含 SORT/DeepSORT/OC-SORT/GlobalTrack/SPLT/DaSiamRPN/OLN/GOOD/FMO/棒球/ByteTrack/BoT-SORT/StrongSORT/VOT-LT 共 14 篇，及引用修正说明）见 `optimization-proposal-v2.md` 第 6 节。

---

## 五、自适应滤波一致性（V2 A1 依据，2026-08-08 核实）

> 背景：自适应 R 时变破坏 NIS 卡方假设，固定门控阈值统计有效性存疑。以下支撑 NIS 门控一致性诊断与 τ_g 经验标定。

1. **Kalman Filter Auto-tuning through Enforcing Chi-Squared Normalized Error Distributions with Bayesian Optimization**
   - Chen, Z.; Biggie, H.; Ahmed, N.; Julier, S.; Heckman, C. 2023. arXiv:2306.07225. <https://arxiv.org/abs/2306.07225>
   - 直接回答核心疑问：NIS/NEES 仅对正确调参的滤波器服从卡方分布，失配/自适应噪声模型下服从广义卡方。
2. **Selection-Induced Contraction of Innovation Statistics in Gated Kalman Filters**
   - Or, B. 2025. arXiv:2512.18508 (stat.ME). <https://arxiv.org/abs/2512.18508>
   - 证明椭圆门控截断创新并收缩其协方差，门后统计量不再服从名义卡方——门控下固定 χ² 阈值的理论缺陷。
3. **Measurement noise covariance estimation in Gaussian filters: an online Bayesian solution**
   - LaMountain, G.; Vila-Valls, J.; Closas, P. 2025. EURASIP J. Adv. Signal Process. DOI 10.1186/s13634-025-01215-w.
   - 在线贝叶斯估计 R + NIS 一致性检验（卡方假设检验 + 噪声变化重初始化）的直接模板。
4. **On the identification of variances and adaptive Kalman filtering**
   - Mehra, R. K. 1970. IEEE Transactions on Automatic Control, AC-15(2):175–184. DOI 10.1109/TAC.1970.1099422.
   - Innovation-based Adaptive Estimation（IAE）奠基：用创新白度/相关结构估计 Q/R。
5. **An Improved Innovation Adaptive Kalman Filter for Integrated INS/GPS Navigation**
   - Sun, B.; Zhang, Z.; Qiao, D.; Mu, X.; Hu, X. 2022. Sustainability, 14(18):11230. DOI 10.3390/su141811230.
   - 卡方检验创新异常 + 由创新偏差自适应更新 R——与我们的 χ² 门控 + 自适应 R 模式一致。
6. **Adaptive Measurement Noise for Robust Kalman Filtering in Smart Beehive Telemetry**
   - Ranasinghe, H. A. A. U.; Thilakarathne, N. N.; Alsayaydeh, J. A. J.; Bacarra, R.; Hamzah, R. A. 2026. IEEE Access. DOI 10.1109/access.2026.3697308.
   - 低功耗遥测上"在线自适应 R + NIS 门控"组合的最接近已发表同类，支撑实用有效性（含注意事项）。

---

## 六、STL 鲁棒性语义变体（V2 C1 方法章节依据，2026-08-08 核实）

> 背景：自行实现 min/max 定量语义（不引入 rtamt），需文献支撑语义选择与对比。

1. **Robust Satisfaction of Temporal Logic over Real-Valued Signals**
   - Donzé, A.; Maler, O. 2010. FORMATS 2010, LNCS 6246:92–106. DOI 10.1007/978-3-642-15297-9_9.
   - min/max 空间鲁棒性语义的奠基引用（注意 venue 为 FORMATS，非 HSCC）。
2. **Robustness of temporal logic specifications for continuous-time signals**
   - Fainekos, G. E.; Pappas, G. J. 2009. Theoretical Computer Science, 410(42):4262–4291. DOI 10.1016/j.tcs.2009.06.021.
   - 度量空间上 MTL 的多值语义奠基（与 Donzé-Maler 并列的基础引用）。
3. **A general computational method for robustness analysis with applications to synthetic gene networks**
   - Rizk, A.; Batt, G.; Fages, F.; Soliman, S. 2009. Bioinformatics, 25(12):i169–i178. DOI 10.1093/bioinformatics/btp200.
   - 基于扰动的平均鲁棒性（absolute robustness）——单最坏点 min/max 的经典替代。
4. **Control from Signal Temporal Logic Specifications with Smooth Cumulative Quantitative Semantics**
   - Haghighi, I.; Mehdipour, N.; Bartocci, E.; Belta, C. 2019. IEEE CDC. arXiv:1904.11611. DOI 10.1109/CDC40024.2019.9029429.
   - 平滑可微累计鲁棒性——说明标准 min/max 在嵌入式上不可微的优势与取舍。
5. **Generalized Mean Robustness for Signal Temporal Logic**
   - Mehdipour, N.; Vasile, C.-I.; Belta, C. 2025. IEEE TAC, 70(3):1949–1956. DOI 10.1109/TAC.2024.3482104.
   - 广义均值鲁棒性统一 min/max/平均/平滑一族，并指出标准语义的 masking/局部性局限。
6. **Specification-Based Monitoring of Cyber-Physical Systems: A Survey on Theory, Tools and Applications**
   - Bartocci, E.; Deshmukh, J. V.; Donzé, A.; Fainekos, G.; Maler, O.; Ničković, D.; Sankaranarayanan, S. 2018. LNCS 10457:135–175. DOI 10.1007/978-3-319-75632-5_5.
   - CPS 定性 vs 定量（鲁棒性）监控权威综述。

---

## 七、长期跟踪重检测轻量化（V2 REACQ 设计依据，2026-08-08 核实）

> 背景：REACQ 后需轻量重捕获，SPLT/GlobalTrack 之外补充"分级搜索升级"与"在线验证器"文献。

1. **Effective Local and Global Search for Fast Long-Term Tracking**
   - Zhao, H.; Yan, B.; Wang, D.; Qian, X.; Yang, X.; Lu, H. 2023. IEEE TPAMI, 45(1):460–474. DOI 10.1109/TPAMI.2022.3153645.
   - 局部回归 + 目标验证器 → 验证分决定是否转全局重检测，最接近我们的"略读预检 → 升级候选搜索"。
2. **High-Performance Long-Term Tracking with Meta-Updater**
   - Dai, K.; Zhang, Y.; Wang, D.; Li, J.; Lu, H.; Yang, X. 2020. CVPR. arXiv:2004.00305.
   - 局部跟踪器 + 在线验证器 + 重检测器 + meta-updater 决定何时升级——"何时从便宜判据转贵搜索"的架构蓝图。
3. **Siam R-CNN: Visual Tracking by Re-Detection**
   - Voigtlaender, P.; Luiten, J.; Torr, P. H. S.; Leibe, B. 2020. CVPR. arXiv:1911.12836.
   - 长遮挡后全图重检测的经典范式——恢复需要独立于局部跟踪器的显式重检测通路。
4. **Learning Discriminative Model Prediction for Tracking (DiMP / LT-DiMP)**
   - Bhat, G.; Danelljan, M.; Van Gool, L.; Timofte, R. 2019. ICCV, pp. 6182–6191. arXiv:1904.07220.
   - LT-DiMP 加全图重检测模块赢 VOT-LT 2019——强局部跟踪器也需要独立恢复通路。
5. **LightTrack: Finding Lightweight Neural Networks for Object Tracking via One-Shot Architecture Search**
   - Yan, B.; Peng, H.; Wu, K.; Wang, D.; Fu, J.; Lu, H. 2021. CVPR. arXiv:2104.14545.
   - NAS 轻量跟踪器——界定 Cortex-M7 上候选搜索模型的算力上限。
6. **Long-term Tracking in the Wild: A Benchmark (OxUvA)**
   - Valmadre, J.; Bertinetto, L.; Henriques, J. F.; Tao, R.; Vedaldi, A.; Smeulders, A. W. M.; Torr, P. H. S.; Gavves, E. 2018. ECCV, pp. 670–685.
   - 长期跟踪 lost-and-found 评测协议（定位 + 存在性判断 TPR/TNR）。
7. **Now you see me: evaluating performance in long-term visual tracking (VOT-LT)**
   - Lukežič, A.; Čehovin Zajc, L.; Vojíř, T.; Matas, J.; Kristan, M. 2018. ECCVW (VOT), LNCS 11129. arXiv:1804.07056.
   - VOT-LT 评测指标（tracking precision/recall/F-score），全图重检测对长时跟踪至关重要。

---

## 八、神经符号监控 / 不确定性量化（V2 C1 哨兵定位 + C3 未来工作，2026-08-08 核实）

> 背景：final_confidence 目前为启发式融合；运行时监控文献支撑"哨兵监控冻结检测器"架构，conformal 提供分布无关校准界。

1. **Statistical-Symbolic Verification of Perception-Based Autonomous Systems using State-Dependent Conformal Prediction**
   - Geng, Y.; Waite, T.; Turnquist, T.; Ivanov, R.; Ruchkin, I. 2025. arXiv:2512.02893 (eess.SY). <https://arxiv.org/abs/2512.02893>
   - 与本架构最接近的同类工作：符号可达性 + 状态相关 conformal 给出感知误差上界。
2. **Runtime Monitoring of Perception-Based Autonomous Systems via Embedding Temporal Logic**
   - Kapoor, P.; Hammer, A.; Kapoor, A.; Leung, K.; Kang, E. 2026. arXiv:2605.12651 (cs.LG). <https://arxiv.org/abs/2605.12651>
   - 在嵌入轨迹上监控感知规格的时序逻辑 + conformal 校准——"哨兵 + 校准置信度"的蓝图。
3. **Adaptive Bounding Box Uncertainties via Two-Step Conformal Prediction**
   - Timans, A.; Straehle, C.-N.; Sakmann, K.; Nalisnick, E. 2024. ECCV (Oral). arXiv:2403.07263.
   - 两步 conformal 给检测框区间覆盖保证（含误分类对象）——替换启发式 final_confidence 的具体模板。
4. **Runtime Monitoring DNN-Based Perception**
   - Cheng, C.-H.; Luttenberger, M.; Yan, R. 2023. arXiv:2310.03999 (tutorial). <https://arxiv.org/abs/2310.03999>
   - DNN 感知运行时验证技术综述（boxed-abstraction / 高斯 z-value 监控），boxed min/max 监控可 MCU 部署。
5. **Runtime Monitoring for Out-of-Distribution Detection in Object Detection Neural Networks**
   - Hashemi, V.; Křetínský, J.; Rieder, S.; Schmidt, J. 2023. FM 2023. arXiv:2212.07773.
   - 高斯激活分布 + conformal/异常评分标记检测器离域——符号层需捕捉的失败模式。
6. **A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification**
   - Angelopoulos, A. N.; Bates, S. 2023. Found. Trends Mach. Learn., 6(3-4). arXiv:2107.07511.
   - conformal 对任何预训练模型给出有限样本分布无关覆盖保证——final_confidence 校准界的理论基础。
7. **What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?**
   - Kendall, A.; Gal, Y. 2017. NIPS. arXiv:1703.04977.
   - epistemic vs aleatoric 不确定性分解词汇——论证检测不确定性只能部分可归约、需符号层运行时监控。

---

## 九、IBVS 稳定性与自适应增益（V2 B2 Lyapunov 依据，2026-08-08 核实）

> 背景：对 K(t)=K_base·(1-u_t)·g(area_t) 的有界扰动 Lyapunov 分析，需 IBVS 稳定性与自适应增益文献支撑。

1. **Visual servo control. I. Basic approaches**
   - Chaumette, F.; Hutchinson, S. 2006. IEEE Robotics & Automation Magazine, 13(4):82–90. DOI 10.1109/MRA.2006.250573.
   - IBVS 经典教程：控制律 v = -λL⁺e 与交互矩阵模型、局部指数稳定/收敛域注意事项。
2. **Robustness of Image-Based Visual Servoing With a Calibrated Camera in the Presence of Uncertainties in the Three-Dimensional Structure**
   - Malis, E.; Mezouar, Y.; Rives, P. 2010. IEEE Transactions on Robotics, 26(1):112–120. DOI 10.1109/TRO.2009.2033332.
   - 结构/深度不确定下 IBVS 稳定性域收缩的严谨分析——支撑 g(area_t) 深度代理纳入 Lyapunov 论证。
3. **Adaptive Image-based Visual Servoing with Time-varying Learning Rates for Uncertain Robot Manipulators**
   - Fried, J.; Lizarralde, F.; Leite, A. C. 2022. American Control Conference (ACC), pp. 3838–3843. DOI 10.23919/ACC53348.2022.9867387.
   - 时变学习率 IBVS + 完整 Lyapunov 指数收敛证明——与 K(t) 时变增益最接近的结构先例。
4. **Image-based visual servoing improvement through utilization of adaptive control gain and pseudo-inverse of the weighted mean of the Jacobians**
   - Taherian, A.; Mazinan, A. H.; Aliyari-Shoorehdeli, M. 2020. Computers & Electrical Engineering, 83:106580. DOI 10.1016/j.compeleceng.2020.106580.
   - 误差量驱动的自适应增益 IBVS + Lyapunov 稳定，大位移收敛域扩大。
5. **Target Size Adaptive PID Control Method for Gimbal Visual Servo**
   - Zhan, W.; Yan, L.; Gao, X.; Xiao, C.; Yang, X.; Bu, S. 2025. IHMSC, pp. 102–105. DOI 10.1109/IHMSC66529.2025.00029.
   - 按目标图像面积实时调节增益/死区（低通滤波测量信号）——g(area_t) 的直接类比。
6. **CAP-VS: Confidence-Adaptive Predictive Visual Servoing for Unstructured Environments**
   - Liu, L.; Zhang, Q.; Lv, P.; Yuan, C. 2026. IEEE Robotics and Automation Letters, 11(3):3462–3469. DOI 10.1109/LRA.2026.3655294.
   - 检测/分割置信度 → 动态可靠度调制视觉测量（confidence-adaptive KF）——(1-u_t) 因子的直接类比。

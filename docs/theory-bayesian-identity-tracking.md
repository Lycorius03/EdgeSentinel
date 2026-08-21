# 目标身份保持：贝叶斯数据关联与最优传输框架

> 论文创新点候选 | 状态: 理论推导中 | 创建: 2026-08-20
> 解决的问题: CV 高频追踪在目标丢失后"跳转到背景红色物体"（便利贴角/小红心/瓶盖）。
> 关键升级: 从启发式"阈值−距离"评分 → 贝叶斯后验 + Neyman-Pearson 最优决策 + Kantorovich 最优传输。
> 数学工具: 统计决策理论、假设检验、最优传输（Kantorovich）、von Mises-Fisher 分布、Riccati 方程。

## 1. 问题形式化

设目标（红球）状态 $x \in \mathcal{X}$，观测 $z \in \mathcal{Z}$ 为每帧 ROI 内的候选 blob
（$N$ 个候选 $z_1,\dots,z_N$）。**目标身份保持问题**：决定哪个候选（如果有）属于目标。

观测 $z$ 由两个子空间组成：位置 $p \in \mathbb{R}^2$ 与**外观特征**
$g \in \mathcal{G}$（尺寸、形状、颜色方向）。引入二值关联变量
$a_i \in \{0,1\}$（$a_i=1$ 表示候选 $i$ 是目标），约束 $\sum_i a_i \leq 1$（至多一个）。

**信息源**：

1. **时序先验**（位置）：KF 预测分布 $p(p \mid \text{history}) = \mathcal{N}(p; \hat{p}, S)$，
   其中 $S$ 为位置协方差（Riccati 方程的解）。
2. **外观先验**（身份）：目标外观参数 $\theta$（参考尺寸 $\mu_w,\mu_h$、颜色方向 $\mu_\phi$），
   在线由高置信视觉观测更新（NN 已移除，2026-08-21 转向 CV-only）。
3. **观测似然**：$p(z_i \mid x)$ 分解为位置似然与外观似然（第 3 节）。

## 2. 贝叶斯关联后验

**定理 2.1（后验关联概率）**。给定帧内候选集 $\{z_i\}_{i=1}^{N}$ 与目标先验，候选 $i$ 为目标的后验概率满足

$$
P(a_i = 1 \mid \{z_j\}) = \frac{\ell(z_i) \cdot q_i}{\sum_{j=1}^{N} \ell(z_j) \cdot q_j + (1-\pi_0)}
$$

其中 $\ell(z_i)$ 为候选 $i$ 的似然比（外观+位置），$q_i$ 为候选 $i$ 的先验概率
（位置接近度），$\pi_0$ 为"候选为空（目标不存在）"的先验。

**证明**。由贝叶斯定理与全概率公式。设 $H_0$：无候选是目标；$H_i$：候选 $i$ 是目标。
各事件互斥且 $\sum_{i=0}^N P(H_i)=1$。则

$$
P(H_i \mid \mathcal{Z}) = \frac{P(\mathcal{Z} \mid H_i)\, P(H_i)}
{\sum_{j=0}^{N} P(\mathcal{Z} \mid H_j)\, P(H_j)}
$$

在给定关联下观测条件独立（候选外观互不影响），
$P(\mathcal{Z} \mid H_i) = \prod_{j \neq i} P_{bg}(z_j) \cdot p(z_i \mid x)$，其中 $P_{bg}$ 为背景似然。
定义似然比 $\ell(z_i) = p(z_i \mid x)/P_{bg}(z_i)$ 与先验比 $q_i = P(H_i)/P(H_0)$，代入并整理：

$$
\frac{P(H_i\mid \mathcal{Z})}{P(H_0 \mid \mathcal{Z})}
= \frac{P(H_i)}{P(H_0)} \cdot \frac{p(z_i\mid x)}{P_{bg}(z_i)} = q_i \cdot \ell(z_i)
$$

由归一化 $\sum_j \frac{P(H_j|\mathcal{Z})}{P(H_0|\mathcal{Z})} = \frac{1-P(H_0|\mathcal{Z})}{P(H_0|\mathcal{Z})}$
解得 $P(H_0|\mathcal{Z}) = \left(1 + \sum_j q_j \ell(z_j)\right)^{-1}$，进而 $P(H_i|\mathcal{Z}) = \frac{q_i \ell(z_i)}{1+\sum_j q_j\ell(z_j)}$，
整理为 (2.1) 式（令 $\pi_0 := P(H_0)$）。$\blacksquare$

**推论 2.1（最优选择规则）**。后验最大的候选即 MAP 关联：

$$
i^* = \arg\max_i \left\{ q_i \cdot \ell(z_i) \right\}, \qquad
a_{i^*} = \mathbf{1}\!\left[\, q_{i^*}\ell(z_{i^*}) > \eta \,\right]
$$

其中 $\eta$ 为接受阈值（第 4 节由 Neyman-Pearson 引理确定）。

## 3. 外观与位置似然（统计模型）

### 3.1 位置似然：马氏距离

KF 预测 $\hat{p}$ 与协方差 $S$（$2\times2$ 位置块），位置似然

$$
p(p_i \mid x) = \frac{1}{2\pi\sqrt{\det S}} \exp\left(-\tfrac{1}{2} d_M^2(p_i)\right), \quad
d_M^2(p_i) = (p_i - \hat{p})^\top S^{-1}(p_i - \hat{p})
$$

$d_M^2 \sim \chi^2_2$（正确关联下），给出门控的统计依据（第 5 节）。

### 3.2 外观似然：尺寸（对数正态）+ 颜色方向（von Mises-Fisher）

**尺寸**：目标面积 $A$ 的对数在跟踪中近似高斯（乘法缩放对应加法），取
$\log A \sim \mathcal{N}(\mu_a, \sigma_a^2)$（参考由 NN 权威观测估计）：

$$
p(A \mid \theta) = \frac{1}{A\sqrt{2\pi\sigma_a^2}} \exp\left(-\frac{(\log A - \mu_a)^2}{2\sigma_a^2}\right)
$$

**颜色方向**：将 blob 的 LAB 色度 $(A^*,B^*)$ 归一化为方向向量 $u \in S^1$。
von Mises 分布（圆上高斯）：

$$
p(u \mid \mu_\phi, \kappa) = \frac{1}{2\pi I_0(\kappa)} \exp\left(\kappa\, u^\top \mu_\phi\right)
$$

其中 $I_0$ 为第一类修正贝塞尔函数，$\kappa$ 为集中度（颜色纯度），$\mu_\phi$ 为目标参考色度方向。

**外观似然比**（vs 背景均匀分布 $P_{bg}(g) = 1/(2\pi) \cdot 1/A_{\max}$）：

$$
\ell_{app}(z_i) = \frac{p(A_i\mid\theta)\, p(u_i\mid \mu_\phi,\kappa)}
{\frac{1}{2\pi}\cdot \frac{1}{A_{\max}}}
$$

## 4. 最优接受-拒绝：Neyman-Pearson 引理

**定理 4.1（最优拒绝规则）**。在固定虚警率 $\alpha$（错误接受背景候选的概率）下，
最大化检出率（正确接受目标）的决策规则为**似然比阈值检验**：

$$
\Lambda(z_i) = \ell(z_i) \quad \text{接受 } a_i=1 \iff \Lambda(z_i) \geq \eta(\alpha)
$$

阈值 $\eta$ 由虚警约束确定：$P(\Lambda \geq \eta \mid H_0) = \alpha$。

**证明（Neyman-Pearson 引理，标准）**。考虑接受区域 $\mathcal{R}$。检出率
$P_D = \int_{\mathcal{R}} p(z\mid H_1)dz$，虚警率 $P_F = \int_{\mathcal{R}} p(z\mid H_0)dz$。
构造拉格朗日：最大化 $P_D - \lambda(P_F - \alpha)$。对 $\mathcal{R}$ 变分，最优接受区域满足
被积函数非负：

$$
p(z\mid H_1) - \lambda p(z\mid H_0) \geq 0 \iff \Lambda(z) \geq \lambda
$$

取 $\lambda = \eta(\alpha)$ 使 $P_F=\alpha$，即得阈值检验。$\blacksquare$

**工程实现**：取对数似然比，阈值对应 $\chi^2$ 分位数。若外观仅用面积（舍颜色），
则 $\log \Lambda = \text{const} - \frac{(\log A - \mu_a)^2}{2\sigma_a^2} - \frac{d_M^2}{2}$，
接受条件等价于

$$
\frac{(\log A - \mu_a)^2}{\sigma_a^2} + d_M^2 \leq \kappa_{NP}
$$

即"外观偏离 + 位置偏离"的联合 $\chi^2$ 型约束——**这正是把面积约束与马氏门控统一为
一个统计量**，替代目前的启发式 `ar ∈ [0.25,4]`。

## 5. 关联门控的最优性：χ² 分布推导

正确关联时 $d_M^2 \sim \chi^2_2$（标准结果：马氏距离的平方分布）。
固定置信水平 $1-\alpha$ 的门控阈值 $\tau_g$ 满足

$$
P(d_M^2 \leq \tau_g) = 1-\alpha, \quad
\tau_g = F^{-1}_{\chi^2_2}(1-\alpha)
$$

**证明要点**：$d_M^2 = (p-\hat{p})^\top S^{-1}(p-\hat{p})$，其中 $S = HPH^\top + R$。
标准 KF 更新下新息 $e = p - \hat{p}$ 服从 $\mathcal{N}(0,S)$（Riccati 稳态下），故
$e^\top S^{-1} e \sim \chi^2_2$。$F^{-1}$ 为 $\chi^2_2$ 分位函数。$\blacksquare$

## 6. 与现有机制的统一（理论归约）

**定理 6.1（EMA = 贝叶斯 MAP 特例）**。设目标尺寸 $A$ 的对数后验为高斯，观测噪声固定。
则对参考均值 $\mu_a$ 的在线更新

$$
\mu_a^{(t+1)} = (1-\beta)\mu_a^{(t)} + \beta \log A^{(t)}
$$

恰为**固定先验方差下后验均值的 MAP 递推**（等价于贝叶斯递归更新），
其中 $\beta = \sigma_{\text{prior}}^2/(\sigma_{\text{prior}}^2 + \sigma_{\text{obs}}^2)$
为 Kalman 增益类比。

**证明**。设先验 $\mu_a \sim \mathcal{N}(\mu_a^{(t)}, \sigma_p^2)$，观测 $\log A^{(t)} \sim
\mathcal{N}(\mu_a, \sigma_o^2)$。后验均值（高斯共轭）：

$$
\mu_a^{(t+1)} = \frac{\sigma_o^2\,\mu_a^{(t)} + \sigma_p^2\,\log A^{(t)}}{\sigma_p^2+\sigma_o^2}
= \mu_a^{(t)} + \frac{\sigma_p^2}{\sigma_p^2+\sigma_o^2}\left(\log A^{(t)} - \mu_a^{(t)}\right)
$$

令 $\beta = \sigma_p^2/(\sigma_p^2+\sigma_o^2)$ 即得。**推论**：EMA 更新是贝叶斯最优的
充分条件是其系数对应观测噪声与先验噪声之比——现有 `0.9/0.1` 的 EMA 隐含
$\sigma_o = 3\sigma_p$ 的固定噪声假设，**未自适应**，故在目标快速缩放时污染。
本文框架改为自适应 $\beta$（随 KF 不确定性）。$\blacksquare$

**定理 6.2（最优传输关联）**。候选关联的 MAP 问题等价于 Kantorovich 最优传输
（耦合约束 $\sum_i \pi_{ij} \le 1$），在单目标（$m=1$）时退化为最大加权匹配，
由贪心最近邻（马氏距离）最优。

## 7. 完整算法（MCU 可执行）

每帧 ROI 内：

1. **候选生成**：`find_blobs` 得候选集 $\{z_i\}$，滤除 $A < A_{\min}$。
2. **对数似然比**：对每个候选计算 $\log \Lambda(z_i)$（尺寸项 + 颜色方向项 + 位置项）。
3. **最优拒绝**：$\log\Lambda < \eta$（$\eta$ 由 NP 引理 + 目标噪声标定）→ 拒绝。
4. **MAP 关联**：选 $\log\Lambda$ 最大者（单目标贪心）。
5. **外观自适应更新**：仅当候选被接受，用**自适应 $\beta$** 更新参考（随 KF 不确定性），
   替代固定 EMA。
6. **NN 锚定**：NN 权威检测到球 → 重置 KF + 参考（锚点重置）。

**复杂度**：$O(N)$（每候选常数），满足 MCU 约束。

## 8. 待验证项

- [ ] 颜色方向（von Mises）在板端 LAB 提取的可行性（红球 vs 便利贴/瓶盖色度可分性实测）
- [ ] NP 阈值 $\eta$ 随噪声标定（红球运动真值就绪后）
- [ ] 自适应 $\beta$ vs 固定 EMA 的污染对比实验
- [ ] 联合 $\chi^2$ 门控（尺寸+位置）在跳转场景的抑制率实测

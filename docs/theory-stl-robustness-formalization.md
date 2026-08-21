# STL 空间鲁棒性形式化：从启发式规则到严格信号时序逻辑

> 论文创新点候选 | 状态: 理论推导中 | 创建: 2026-08-20
> 支撑系统: EdgeSentinel 符号验证层（R1-R7 规则 + 融合层）
> 关键动机: 现有规则鲁棒性为线性启发式（$\rho = \text{threshold} - \text{distance}$），
> 未证明其与标准 STL 空间鲁棒性的关系。本文形式化该对应，获得严格的
> 语义正确性、Lipschitz 连续性与采样率下界，直接支撑论文核心贡献 2。

## 1. 标准 STL 空间鲁棒性（回顾）

设信号 $s: \mathbb{T} \to \mathbb{R}^n$（$\mathbb{T}$ 为连续或离散时间），STL 公式 $\varphi$
由原子谓词 $\mu := f(s) \geq 0$ 与时序算子 $\neg, \wedge, \vee, \Box_{[a,b]}, \Diamond_{[a,b]}, U_{[a,b]}$
构成（Donzé & Maler 2010; Fainekos & Pappas 2009）。**空间鲁棒性**（spatial robustness）
$\rho(\varphi, s, t)$ 递归定义：

$$
\rho(\mu, s, t) = f(s(t)), \qquad \rho(\neg\varphi, s, t) = -\rho(\varphi, s, t)
$$
$$
\rho(\varphi_1 \wedge \varphi_2, s, t) = \min(\rho(\varphi_1,s,t), \rho(\varphi_2,s,t))
$$
$$
\rho(\varphi_1 \vee \varphi_2, s, t) = \max(\rho(\varphi_1,s,t), \rho(\varphi_2,s,t))
$$
$$
\rho(\Box_{[a,b]}\varphi, s, t) = \inf_{t' \in [t+a,\, t+b]} \rho(\varphi, s, t')
$$
$$
\rho(\Diamond_{[a,b]}\varphi, s, t) = \sup_{t' \in [t+a,\, t+b]} \rho(\varphi, s, t')
$$
$$
\rho(\varphi_1 U_{[a,b]} \varphi_2, s, t) = \sup_{t' \in [t+a,t+b]} \min\left(\rho(\varphi_2, s, t'),\; \inf_{t'' \in [t,t')} \rho(\varphi_1, s, t'')\right)
$$

**核心性质（标准结果）**：

1. **鲁棒性语义正确性**：$\rho(\varphi, s, t) > 0 \implies s \models \varphi$，且
   $\rho(\varphi, s, t) < 0 \implies s \nvDash \varphi$。鲁棒性的符号决定可满足性。
2. **Lipschitz 连续性**：对信号扰动 $s'$，
   $|\rho(\varphi, s, t) - \rho(\varphi, s', t)| \leq L_\varphi \cdot \|s - s'\|_\infty$，
   其中 $L_\varphi$ 由公式结构决定（原子谓词 $f$ 的 Lipschitz 常数）。
3. **单调性**：$\rho$ 对"更安全"的信号单调不减。

## 2. EdgeSentinel 规则的 STL 形式化

EdgeSentinel 检测输出流符号化为五维信号，各规则可写为标准 STL 公式：

| 规则 | STL 公式 | 标准空间鲁棒性 | 现有实现 |
|---|---|---|---|
| R1 位置连续性 | $\varphi_{R1} = \Box_{[0,\tau]} (J_{max} - \vert\Delta cx\vert \geq 0)$ | $\rho_{R1} = \inf_{t'} (J_{max} - \vert\Delta cx(t')\vert)$ | $J_{max} - \vert\Delta cx\vert$ |
| R3 遮挡窗口 | $\varphi_{R3} = \Diamond_{[0,W_{max}]} \text{detected}$ | $\rho_{R3} = \sup_{t'} \rho(\text{detected}, t')$（丢失 $k$ 帧后余窗 $W_{max}-k$） | $W_{max} - \text{frames\_lost}$ |
| R4 重现位置 | $\varphi_{R4} = \Box (\vert\hat{x}_{pred} - x\vert \leq \varepsilon_{reacq})$ | $\rho_{R4} = \inf_t (\varepsilon_{reacq} - \Vert x - x_{pred}\Vert)$ | $\varepsilon_{reacq} - \text{err}$ |
| R5 马氏门控 | $\varphi_{R5} = \Box (\text{NIS} \leq \tau_g)$ | $\rho_{R5} = \inf_t (\tau_g - \text{NIS}(t))$ | $\tau_g - \text{NIS}$ |
| R6 持续丢失 | $\varphi_{R6} = \Diamond_{[0,N]} \text{gate}$ | $\rho_{R6} = N - \text{no\_gate\_frames}$ | $N - \text{counter}$ |
| R7 有界重捕获 | $\varphi_{R7} = \Diamond_{[0,W_{max}]}(\text{gate} \wedge \text{IsOriginalTrack})$ | $\rho_{R7} = W_{max} - \text{reacq\_wait}$ | $W_{max} - \text{frames}$ |
| 融合 | $\varphi_{fus} = \bigwedge_i \varphi_{Ri}$ | $\min_i \rho_{Ri}$（∧ 的空间鲁棒性） | $\min(n_{R3}, n_{R4}, n_{R5'})$ |

## 3. 定理 1：等价性

**定理 1**。对表 2 中每个规则 $Ri$，EdgeSentinel 现有鲁棒性度量 $\hat{\rho}_{Ri}$ 恰为
对应 STL 公式 $\varphi_{Ri}$ 的标准空间鲁棒性 $\rho(\varphi_{Ri}, \cdot, \cdot)$ 在
**单帧在线评估**（$\tau = 0$ 或离散单调窗口）下的值：

$$
\hat{\rho}_{Ri}(t) = \rho(\varphi_{Ri}, s, t), \quad \forall i
$$

**证明（以 R1 与 R5 为例，其余类推）**。
R1：$\varphi_{R1} = \Box_{[0,\tau]}(J_{max} - |\Delta cx| \geq 0)$，原子谓词 $f(s) = J_{max} - |\Delta cx|$。
单帧 $\tau = 0$ 时 $\Box_{[0,0]}$ 退化为恒等，由空间鲁棒性定义：
$\rho(\varphi_{R1}, s, t) = f(s(t)) = J_{max} - |\Delta cx(t)| = \hat{\rho}_{R1}(t)$。$\square$

R5：$\varphi_{R5} = \Box_{[0,T]}(\tau_g - \text{NIS} \geq 0)$。在线评估（时刻 $t$，未来窗口 $[t, t+T]$）：
$\rho(\varphi_{R5}, s, t) = \inf_{t' \in [t,t+T]}(\tau_g - \text{NIS}(t')) \leq \tau_g - \text{NIS}(t)$。
单帧评估 $T=0$ 时 $\rho = \tau_g - \text{NIS}(t)$，与融合层 R5′ 的
$\rho_{R5} = \tanh((\tau_g - \text{NIS})/\tau_g)$ 差一单调保号映射（$\tanh$ 保持符号与序）。$\square$

**推论 1.1（语义正确性）**。由于等价性，现有系统获得标准 STL 的**鲁棒性语义正确性**：

- $\hat{\rho}_{Ri}(t) > 0 \iff$ 规则 $Ri$ 在当前帧满足（合法）
- $\hat{\rho}_{Ri}(t) < 0 \iff$ 规则 $Ri$ 违例
- 硬否决（R1 瞬移 $\hat{\rho}_{R1}<0$、R4 严重 $\hat{\rho}_{R4} < -\varepsilon$）即标准鲁棒性取负号，语义为 STL 公式不可满足。

即系统现有行为**与严格时序逻辑语义一致**，这是论文可主张的"语义正确性"保证。

## 4. 定理 2：鲁棒性的 Lipschitz 连续性与采样率下界

**定理 2**。设目标图像位置最大速率为 $v_{max}$（px/帧），检测流以帧率 $f_s$（帧/秒）离散采样。
对 Lipschitz 常数为 $L_\varphi$ 的 STL 公式 $\varphi$，离散化鲁棒性与连续鲁棒性的偏差满足：

$$
|\rho_{disc} - \rho_{cont}| \leq L_\varphi \cdot \frac{v_{max}}{f_s}
$$

**证明**。空间鲁棒性对信号 $l_\infty$ 扰动是 Lipschitz 连续的（标准性质 2，见第 1 节）。
相邻采样点间目标最多移动 $v_{max}/f_s$ px（物理界），故离散信号与连续信号在该范数下相差
不超过 $v_{max}/f_s$。由 Lipschitz 连续性即得。$\square$

**推论 2.1（帧率下界）**。若要求所有规则鲁棒性误差 $\leq \varepsilon$，则帧率须满足

$$
f_s \geq \frac{L_\varphi \cdot v_{max}}{\varepsilon}
$$

对 R1（$L = 1$，位移命题）、R5（$L = \|S^{-1}\|_2$，马氏距离命题）等逐规则给界。
**工程语义**：这不是启发式，而是"为满足时序逻辑验证精度所需的最低采样率"——直接
回答帧率问题的理论层面：帧率不是越大越好，而是由目标运动带宽与鲁棒性精度要求决定。

**推论 2.2（与事件触发调度的结合）**。事件触发调度（见 theory-event-triggered-scheduling）
在 CV 帧间隙满足 $f_s^{CV} \geq L_\varphi v_{max}/\varepsilon$ 时，CV 路径的 STL 鲁棒性
仍满足精度要求；仅在 $P$ 超阈值（不确定性高）时插入 NN 权威观测——**两层理论闭环**：
采样率下界决定 CV 基线帧率，事件触发决定 NN 何时补充。

## 5. 定理 3：融合的语义正确性

**定理 3**。融合层取 $\min$ 合取 $\hat{\rho}_{fus} = \min_i \hat{\rho}_{Ri}$ 即标准 STL 合取
$\varphi_{fus} = \bigwedge_i \varphi_{Ri}$ 的空间鲁棒性：

$$
\hat{\rho}_{fus}(t) = \rho(\varphi_{fus}, s, t) = \min_i \rho(\varphi_{Ri}, s, t)
$$

且硬否决（$\hat{\rho}_{fus} < 0$）语义为"至少一条规则不可满足"。

**证明**。由空间鲁棒性定义中 $\wedge$ 的规则（$\min$）与定理 1 的逐项等价性直接得。$\square$

**推论 3.1（归一化保号）**。融合层先对每规则独立归一化到 $[-1,1]$ 再取 $\min$，
归一化映射 $\eta_i: \mathbb{R} \to [-1,1]$ 若为严格单调保号（如 $\tanh$、$\text{clip}$），
则 $\operatorname{sign}(\min_i \eta_i(\hat{\rho}_{Ri})) = \operatorname{sign}(\min_i \hat{\rho}_{Ri})$，
即归一化不改变可满足性判定。**这是融合公式合理性的严格依据**。

## 6. 理论提升的架构含义

| 现有架构 | 理论深化后 |
|---|---|
| 启发式线性鲁棒性（无语义保证） | 标准 STL 空间鲁棒性（语义正确性定理 1/3） |
| 帧率凭经验调参 | 采样率下界（定理 2）：$f_s \geq L_\varphi v_{max}/\varepsilon$ |
| 融合 min + 归一化（启发式） | STL ∧ 合取语义（定理 3）+ 保号归一化（推论 3.1） |
| 硬否决（经验） | 鲁棒性取负 = STL 不可满足（推论 1.1） |

**新闭环**：STL 鲁棒性反向驱动系统——

1. $\rho_{R5}$（NIS 门控）作为事件触发调度的触发信号（不确定性→NN 重锚）
2. $\rho_{R1}$（位移鲁棒性）随 $v_{max}$ 自适应 $J_{max}$（尺度自适应阈值）
3. 鲁棒性精度 $\varepsilon$ 直接决定帧率需求（定理 2）

## 7. 与符号语言学/逻辑学的延伸（待展开）

- **形式语言视角**：检测输出流（DET/LOST/REACQ）为 $\omega$-正则语言；STL 是其连续
  时序推广，R1-R7 是安全/活性属性的语言刻画（Büchi 自动机可达）。
- **多值逻辑视角**：空间鲁棒性是 STL 的"真值程度"——由布尔 $\{0,1\}$ 推广到 $\mathbb{R}$
  的多值时序逻辑，连接模糊逻辑的三角范数（$\min$ 是 Gödel 三角范数）。
- **语义信息视角**（Barwise-Seligman 信息流）：检测观测作为"通道"，STL 鲁棒性作为
  通道约束的满足度，量化观测的语义信息量。

## 8. 待验证项

- [ ] 板端 MiniKF + 规则引擎实现在线 STL 鲁棒性（语义正确性实测）
- [ ] $L_\varphi$、$v_{max}$ 标定 → 实测帧率下界 vs 定理 2
- [ ] 归一化保号（推论 3.1）在融合层的数值验证
- [ ] 事件触发阈值 $\delta$ 与鲁棒性精度 $\varepsilon$ 的联合标定

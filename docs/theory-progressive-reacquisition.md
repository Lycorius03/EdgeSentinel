# 理论：预测不确定性驱动的渐进式重捕获

对应 UDCAT 贡献 3。目标：目标暂时失去视觉观测时，系统不立即判定丢失，而是依据预测不确定性逐步扩大搜索，最终自主恢复轨迹。

## 1. 问题设定

连续跟踪的核心难题之一是「丢了以后找不回来」。传统二值逻辑（检测成功 / 目标丢失）在短暂视觉异常（遮挡、快速移出 ROI、外观退化）时会把目标过早判丢，随后全图搜索既昂贵又易锁定背景干扰物。

本方法改为五阶段渐进式失效恢复，短暂视觉异常先用卡尔曼预测维持轨迹，只有连续无法获得可靠观测时才逐步扩大搜索，最终才进入全局重捕获。

## 2. 五阶段状态

```text
TRACK
 ↓
DEGRADED
 ↓
PREDICT
 ↓
LOCAL REACQ
 ↓
REGIONAL REACQ
 ↓
GLOBAL REACQ
 ↓
LOST
```

各阶段的搜索区域与计算级别：

| 状态 | ROI | 行为 |
|---|---|---|
| TRACK | 小 ROI | 正常跟踪 |
| DEGRADED | 中 ROI | 短暂异常，KF 预测维持 |
| PREDICT | 大 ROI | 无可靠观测，纯预测外推 |
| LOCAL/REGIONAL/GLOBAL REACQ | 逐步扩大 → 全局 | 搜索重捕获 |
| LOST | — | 窗口耗尽，最终放弃 |

**LOST 是最后一步，而不是 CV 一帧失败后的第一反应。**

## 3. 搜索区域模型

搜索区域由状态协方差、运动状态与连续失观测时间共同决定：

$$
R_t = k\sqrt{\mathrm{tr}(P_{pos,t})} + \lambda_v \|v_t\| + \lambda_l N_{lost}
$$

- $k\sqrt{\mathrm{tr}(P_{pos,t})}$：位置不确定性主导项（协方差越大，目标可能越远）；
- $\lambda_v \|v_t\|$：运动外扩项（目标高速运动时搜索须前移）；
- $\lambda_l N_{lost}$：失观测时间惩罚项（丢失越久，须搜越广）。

即：**不确定性越大，搜索区域越大。** 一旦重新获得高质量观测，$P_t \downarrow$，ROI 自动缩小，形成：

$$
\boxed{不确定性\uparrow \rightarrow 搜索区域\uparrow \rightarrow 信息恢复 \rightarrow 不确定性\downarrow \rightarrow 搜索区域\downarrow}
$$

## 4. 恢复验证

重新发现候选后，必须通过验证才能恢复 TRACK，避免重新锁定到背景红色干扰物：

- **身份一致性**：候选尺寸/颜色与目标参考一致（$|\text{size} - \text{size}_{ref}| \le \varepsilon_{size}$，颜色分差 $\le \varepsilon_{color}$）；
- **运动一致性**：候选位置通过 NIS 门控（$d^2 \le \tau_g$）。

两者同时满足才视为原目标恢复，否则视为新干扰继续搜索。

## 5. 多线索置信度（SAMC 继承）

重捕获触发与恢复判据采用尺度自适应多线索置信度：

$$
C = w_{shape} \cdot S_{shape} + w_{color} \cdot S_{color} + w_{nis} \cdot \max\left(0, 1 - \frac{NIS}{2\tau_g}\right)
$$

线索权重随观测质量自适应（某线索不可靠时自动降权），避免单一特征误判。该置信度同时用于贡献 1 的 $U_C$ 分量与贡献 2 的动态权重。

## 6. 与 UDCAT 的关系

渐进式重捕获是闭环的「失效恢复」支路：状态不确定性（$P$、运动、$N_{lost}$）同时决定搜索区域与计算级别（贡献 1 的动作 $a_3/a_4$），恢复后的高质量观测反馈压低不确定性，完成闭环。

# tracking.gating — R5 Mahalanobis gating for candidate association (optimization-proposal Step 1)
# 用卡尔曼滤波的 NIS（马氏距离平方）对候选做门控，替换像素距离最近邻关联。
# 复用 KalmanCore 的 innovation/S/NIS 实现，保证与滤波核心数值一致。
import numpy as np
import numpy.linalg as npla

from udcat.tracking.kalman_core import KalmanCore

# 卡方分布 95% 分位数：测量自由度 2（位置 cx,cy）与 4（位置+尺寸）
CHI2_95_2DOF = 5.991
CHI2_95_4DOF = 9.4877
CHI2_95_2DOF_SQRT = 2.4477  # sqrt(CHI2_95_2DOF)，用于置信椭圆缩放


def nis_squared(candidate, x_pred, P_pred, H, R):
    # 计算单个候选相对 KF 预测的马氏距离平方（= NIS）
    y = KalmanCore.innovation(candidate, H, x_pred)
    S = KalmanCore.innovation_covariance(H, P_pred, R)
    return KalmanCore._compute_nis(y, S)


def nis_array(candidates, x_pred, P_pred, H, R):
    # 计算候选列表 (N, meas_dim) 每个候选的 NIS，返回 (N,) 数组
    S = KalmanCore.innovation_covariance(H, P_pred, R)
    try:
        S_inv = npla.inv(S)
    except npla.LinAlgError:
        S_inv = npla.pinv(S, hermitian=True)
    y = candidates - (H @ x_pred)
    return np.einsum("ni,ij,nj->n", y, S_inv, y)


def gate_candidates(candidates, x_pred, P_pred, H, R, tau_g=CHI2_95_2DOF):
    # R5: 返回 (可采纳候选索引数组, 全部候选 NIS 数组)。NIS <= tau_g 判定可采纳。
    # candidates: (N, meas_dim) 观测；x_pred: 状态向量；P_pred: 预测协方差；H: 观测矩阵；R: 测量噪声
    nis = nis_array(candidates, x_pred, P_pred, H, R)
    admissible = np.flatnonzero(nis <= tau_g)
    return admissible, nis


def gating_margin(nis, tau_g=CHI2_95_2DOF):
    # 门控裕度 m = tau_g - nis；m > 0 表示在门控范围内（可采纳）
    return tau_g - float(nis)


def normalized_margin(nis, tau_g=CHI2_95_2DOF):
    # R5': tanh 压缩到 (-1,1)，供 ρ_total 平滑融合通道使用
    return float(np.tanh(gating_margin(nis, tau_g) / tau_g))


def nis_consistency_rate(nis_history, chi2_low=0.103, chi2_high=CHI2_95_2DOF,
                         window=100):
    # V2 A1: 滑动窗口 NIS 门控一致性率 = 落在 [chi2_low, chi2_high] 内的帧比例。
    # 自适应 R 时变会使 NIS 偏离卡方分布（Chen 2023 / Barak Or 2025），
    # 理论命中率 ≈ 90%；低于阈值提示 R 标定漂移，供 Phase C 采集诊断。
    # nis_history: NIS 序列（最近窗口内的样本）。返回 [0,1] 比例；空历史返回 0.0。
    recent = list(nis_history)[-window:]
    if not recent:
        return 0.0
    inside = sum(1.0 for n in recent if chi2_low <= n <= chi2_high)
    return inside / len(recent)


def position_ellipse(P, center=(0.0, 0.0)):
    # 从 KF 协方差 P 的位置分量提取 95% 置信椭圆参数（optimization-proposal Step 6）。
    # 返回 dict：center_cx/center_cy/semi_major/semi_minor/angle_rad。
    # 仅供数据采集日志（Phase C 诊断字段），不占 UART 冻结接口。
    Pxy = np.asarray(P[:2, :2], dtype=float)
    eigvals, eigvecs = np.linalg.eigh(Pxy)
    eigvals = np.clip(eigvals, 0.0, None)
    semi_major = float(np.sqrt(eigvals[1]) * CHI2_95_2DOF_SQRT)
    semi_minor = float(np.sqrt(eigvals[0]) * CHI2_95_2DOF_SQRT)
    angle_rad = float(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
    return {
        "center_cx": float(center[0]),
        "center_cy": float(center[1]),
        "semi_major": semi_major,
        "semi_minor": semi_minor,
        "angle_rad": angle_rad,
    }

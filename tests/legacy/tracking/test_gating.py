"""
Tests for tracking.gating — R5 Mahalanobis gating (optimization-proposal Step 1).
"""
import numpy as np
import pytest

from udcat.tracking.gating import (
    CHI2_95_2DOF,
    CHI2_95_4DOF,
    gate_candidates,
    gating_margin,
    nis_array,
    nis_consistency_rate,
    nis_squared,
    normalized_margin,
    position_ellipse,
)


class TestMahalanobisNIS:
    # 验证马氏距离平方（NIS）计算与门控阈值语义

    def test_nis_zero_at_prediction(self):
        # 候选恰好等于预测观测位置 H@x_pred 时 NIS 为 0
        x_pred = np.array([160.0, 120.0, 1.0, -0.5])
        P_pred = np.diag([10.0, 10.0, 1.0, 1.0])
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.diag([5.0, 5.0])
        z = H @ x_pred  # 预测观测位置 = [160, 120]
        nis = nis_squared(z, x_pred, P_pred, H, R)
        assert nis < 1e-8

    def test_nis_grows_with_distance(self):
        # 距离预测越远，NIS 越大
        x_pred = np.array([160.0, 120.0, 0.0, 0.0])
        P_pred = np.diag([10.0, 10.0, 1.0, 1.0])
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.diag([5.0, 5.0])
        near = nis_squared(np.array([161.0, 120.0]), x_pred, P_pred, H, R)
        far = nis_squared(np.array([200.0, 120.0]), x_pred, P_pred, H, R)
        assert far > near

    def test_threshold_semantics_2dof(self):
        # 2 自由度测量：χ²₀.₉₅(2)≈5.991 为边界
        # 构造协方差使 NIS 恰在阈值附近：单位协方差下，距预测 sqrt(5.991) 处 NIS=5.991
        x_pred = np.array([0.0, 0.0, 0.0, 0.0])
        P_pred = np.diag([1.0, 1.0, 1.0, 1.0])
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.diag([0.0, 0.0]) + np.eye(2) * 1e-8  # 让 S≈P 位置分量
        # 距离 sqrt(5.991) 处 NIS ≈ 5.991
        d = np.sqrt(CHI2_95_2DOF)
        nis = nis_squared(np.array([d, 0.0]), x_pred, P_pred, H, R)
        assert abs(nis - CHI2_95_2DOF) < 0.1


class TestGateCandidates:
    # 验证门控可采纳集合

    def test_in_gate_accepted(self):
        x_pred = np.array([160.0, 120.0, 1.0, 0.0])
        P_pred = np.diag([10.0, 10.0, 1.0, 1.0])
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.diag([5.0, 5.0])
        candidates = np.array([[162.0, 119.0], [120.0, 80.0]])  # 近 + 远
        admissible, nis = gate_candidates(candidates, x_pred, P_pred, H, R)
        assert 0 in admissible.tolist()
        assert 1 not in admissible.tolist()
        assert len(nis) == 2

    def test_all_far_rejected(self):
        x_pred = np.array([160.0, 120.0, 0.0, 0.0])
        P_pred = np.diag([10.0, 10.0, 1.0, 1.0])
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.diag([5.0, 5.0])
        candidates = np.array([[50.0, 40.0], [280.0, 200.0]])
        admissible, _ = gate_candidates(candidates, x_pred, P_pred, H, R)
        assert len(admissible) == 0

    def test_empty_candidates(self):
        x_pred = np.array([160.0, 120.0, 0.0, 0.0])
        P_pred = np.diag([10.0, 10.0, 1.0, 1.0])
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.diag([5.0, 5.0])
        admissible, nis = gate_candidates(
            np.zeros((0, 2)), x_pred, P_pred, H, R)
        assert len(admissible) == 0
        assert len(nis) == 0

    def test_four_dof_threshold_bigger(self):
        # 4 自由度门限应大于 2 自由度门限（DeepSORT 用 9.4877）
        assert CHI2_95_4DOF > CHI2_95_2DOF


class TestMargins:
    # 验证门控裕度与归一化（供 R5′ 使用）

    def test_margin_sign(self):
        # 门内裕度 >0，门外裕度 <0
        assert gating_margin(3.0, CHI2_95_2DOF) > 0
        assert gating_margin(10.0, CHI2_95_2DOF) < 0

    def test_normalized_margin_range(self):
        # tanh 输出恒在 (-1, 1)
        for nis in [-10.0, 0.0, 5.0, 10.0, 100.0]:
            r = normalized_margin(nis, CHI2_95_2DOF)
            assert -1.0 < r < 1.0

    def test_normalized_margin_zero_at_threshold(self):
        # NIS == tau_g 时裕度 0，tanh(0)=0
        r = normalized_margin(CHI2_95_2DOF, CHI2_95_2DOF)
        assert abs(r) < 1e-9


class TestPositionEllipse:
    # 协方差置信椭圆（optimization-proposal Step 6，Phase C 采集诊断字段）
    def test_isotropic_circle(self):
        # 各向同性 P → 长短轴近似相等（圆）
        P = np.diag([100.0, 100.0, 10.0, 10.0])
        e = position_ellipse(P, center=(160, 120))
        assert e["center_cx"] == 160 and e["center_cy"] == 120
        assert abs(e["semi_major"] - e["semi_minor"]) < 1e-9

    def test_elongated_x(self):
        # cx 方差远大于 cy → 长轴在 x 方向（|angle|≈0）
        P = np.diag([400.0, 100.0, 10.0, 10.0])
        e = position_ellipse(P)
        assert e["semi_major"] > e["semi_minor"]
        assert abs(e["angle_rad"]) < 1e-6

    def test_scale_matches_chi2(self):
        # 单位方差位置 → 半轴 ≈ sqrt(chi2_0.95(2)) = 2.4477
        P = np.diag([1.0, 1.0, 0.0, 0.0])
        e = position_ellipse(P)
        assert abs(e["semi_major"] - 2.4477) < 1e-3


class TestNisConsistency:
    # A1 NIS 门控一致性诊断（优化方案 V2）
    # 自适应 R 时变破坏 NIS 卡方假设（Chen 2023 / Barak Or 2025），
    # 用滑动窗口一致性率检测 R 标定漂移。理论命中率 ≈ 90%。
    CHI2_LOW = 0.103     # χ²₀.₀₅(2)
    CHI2_HIGH = 5.991    # χ²₀.₉₅(2)

    def test_all_inside_is_one(self):
        # 全部落在 [χ²0.05, χ²0.95] → 一致性率 1.0
        assert nis_consistency_rate(
            [1.0, 2.0, 3.0, 4.0], self.CHI2_LOW, self.CHI2_HIGH, 100) == 1.0

    def test_partial_inside(self):
        # 部分越界 → 一致性率 = 命中数 / 总数
        rate = nis_consistency_rate(
            [0.01, 1.0, 2.0, 10.0], self.CHI2_LOW, self.CHI2_HIGH, 100)
        assert rate == 0.5

    def test_empty_returns_zero(self):
        # 空历史 → 0.0（无数据可判断）
        assert nis_consistency_rate([], self.CHI2_LOW, self.CHI2_HIGH, 100) == 0.0

    def test_window_slides(self):
        # 只统计最近 window 个样本
        history = [0.01] * 200 + [1.0] * 100  # 前 200 越界，后 100 命中
        rate = nis_consistency_rate(history, self.CHI2_LOW, self.CHI2_HIGH, 100)
        assert rate == 1.0

    def test_boundary_inclusive(self):
        # NIS 恰等于下/上边界 → 计入命中（区间含端点）
        assert nis_consistency_rate(
            [self.CHI2_LOW], self.CHI2_LOW, self.CHI2_HIGH, 100) == 1.0
        assert nis_consistency_rate(
            [self.CHI2_HIGH], self.CHI2_LOW, self.CHI2_HIGH, 100) == 1.0

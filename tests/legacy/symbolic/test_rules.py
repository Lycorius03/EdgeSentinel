"""
Tests for symbolic rule engine and STL robustness.
"""
import pytest
from udcat.symbolic.rules import RuleEngine
from udcat.symbolic.rules_robustness import (
    rho_not, rho_and, rho_or, rho_always, rho_eventually, rho_implies,
)


class TestSTLRobustness:
    def test_negation(self):
        assert rho_not(0.5) == -0.5
        assert rho_not(-0.3) == 0.3

    def test_conjunction(self):
        assert rho_and(0.3, 0.8) == 0.3
        assert rho_and(-0.1, 0.5) == -0.1

    def test_disjunction(self):
        assert rho_or(0.3, 0.8) == 0.8
        assert rho_or(-0.1, 0.5) == 0.5

    def test_always(self):
        assert rho_always([0.5, 0.3, 0.8], 0, 2) == 0.3
        assert rho_always([-1.0, 0.5], 0, 1) == -1.0

    def test_eventually(self):
        assert rho_eventually([0.5, 0.3, 0.8], 0, 2) == 0.8
        assert rho_eventually([-0.5, -0.2], 0, 1) == -0.2

    def test_implies(self):
        # rho(a -> b) = max(-rho(a), rho(b))
        assert rho_implies(0.2, 0.7) == max(-0.2, 0.7)

    def test_empty_sequence(self):
        import math
        assert rho_always([], 0, 0) == -math.inf
        assert rho_eventually([], 0, 0) == -math.inf


class TestRuleEngine:
    def setup_method(self):
        self.engine = RuleEngine()

    def test_R1_normal(self):
        # delta_cx = 5, J_max = 60 → rho = 55
        rho, hard = self.engine.evaluate_R1(5.0)
        assert rho == 55.0
        assert not hard

    def test_R1_teleport_hard_violation(self):
        # delta_cx = 100 > J_max = 48 → hard violation
        rho, hard = self.engine.evaluate_R1(100.0)
        assert hard
        assert rho < 0

    def test_R1_no_movement(self):
        # delta_cx = 0 → rho = 60
        rho, hard = self.engine.evaluate_R1(0.0)
        assert rho == 60.0
        assert not hard

    def test_R3_within_window(self):
        assert self.engine.evaluate_R3(0) == 20.0
        assert self.engine.evaluate_R3(3) == 17.0

    def test_R3_exceeded_window(self):
        assert self.engine.evaluate_R3(20) == 0.0
        assert self.engine.evaluate_R3(22) == -2.0

    def test_R4_normal(self):
        rho, hard = self.engine.evaluate_R4(10)
        assert rho == 140.0
        assert not hard

    def test_R4_severe_hard_violation(self):
        rho, hard = self.engine.evaluate_R4(350)
        assert hard
        assert rho < -20

    def test_evaluate_all_rules(self):
        # evaluate(symbol_history, current_cx, prev_cx, frames_since_lost)
        from udcat.core.types import SymbolTuple, PositionBin, AreaBin, DeltaBin, DetectState
        history = [SymbolTuple(PositionBin.C, AreaBin.MED, DeltaBin.STABLE, DeltaBin.STABLE,
                               DetectState.DET, 0)]
        result = self.engine.evaluate(history, 100.0, 95.0, 0)
        # delta_cx = 5 → rho_R1 = 60-5 = 55
        assert result.rho_R1 == 55.0
        # frames_since_lost = 0 → rho_R3 = 5-0 = 5
        assert result.rho_R3 == 20.0
        # Not a reacquisition frame → trivially satisfied = eps_reacq
        assert result.rho_R4 == 150.0
        assert not result.R1_hard_violation
        assert not result.R4_hard_violation

    def test_config_override(self):
        config = {"symbolic": {"J_max": 100, "W_max": 8, "eps_reacq": 30}}
        eng = RuleEngine(config)
        assert eng.J_max == 100
        assert eng.W_max == 8
        assert eng.eps_reacq == 30


class TestRuleEngineR6R7:
    # R6 持续丢失确认 / R7 有界重捕获（optimization-proposal Step 3）
    def setup_method(self):
        self.eng = RuleEngine({"symbolic": {"W_max": 5, "r6_n": 3, "eps_size": 30.0}})

    # --- R6 ---
    def test_r6_not_confirmed_early(self):
        # 连续无候选帧数 < N 时不确认丢失
        rho, confirmed = self.eng.evaluate_R6(1)
        assert rho > 0
        assert not confirmed

    def test_r6_confirmed_after_n(self):
        # 连续 N 帧无候选才确认丢失（恰好 N 帧触发）
        rho, confirmed = self.eng.evaluate_R6(3)
        assert confirmed
        assert rho <= 0

    def test_r6_rho_decreases(self):
        # 越久无候选，鲁棒性越低
        r1, _ = self.eng.evaluate_R6(0)
        r2, _ = self.eng.evaluate_R6(2)
        assert r2 < r1

    # --- R7 ---
    def test_r7_positive_inside_window(self):
        # 窗口内重捕获：鲁棒性为正（越快越大）
        assert self.eng.evaluate_R7(1) > 0
        assert self.eng.evaluate_R7(1) > self.eng.evaluate_R7(4)

    def test_r7_negative_at_window_exhaust(self):
        # 窗口耗尽（≥W_max）：鲁棒性转负/零，触发 RE-INIT
        assert self.eng.evaluate_R7(5) <= 0
        assert self.eng.evaluate_R7(6) < 0
        assert self.eng.evaluate_R7(10) < self.eng.evaluate_R7(6)

    # --- IsOriginalTrack ---
    def test_original_track_size_ok(self):
        # 尺寸一致 + 门控满足 = 原目标
        assert self.eng.is_original_track(150, 140, gated=True)
        assert not self.eng.is_original_track(200, 140, gated=True)  # 尺寸超差

    def test_original_track_requires_gate(self):
        # 门控不满足 = 非原目标（即使尺寸接近）
        assert not self.eng.is_original_track(145, 140, gated=False)


class TestIsOriginalTrackColor:
    # A3 IsOriginalTrack 颜色一致性（优化方案 V2，多球身份区分）
    def setup_method(self):
        self.eng = RuleEngine({"symbolic": {
            "W_max": 5, "r6_n": 3, "eps_size": 30.0, "eps_color": 0.2,
        }})

    def test_color_match_accepts(self):
        # 尺寸 + 门控 + 颜色都满足 = 原目标
        assert self.eng.is_original_track(
            150, 140, gated=True, color_score=0.8, ref_color=0.9)

    def test_color_mismatch_rejects(self):
        # 尺寸门控满足但颜色超差 = 非原目标（多球场景区分）
        assert not self.eng.is_original_track(
            150, 140, gated=True, color_score=0.5, ref_color=0.9)

    def test_color_absent_backward_compat(self):
        # 未提供颜色分数 = 颜色判据缺席（向后兼容，行为不变）
        assert self.eng.is_original_track(150, 140, gated=True)

    def test_color_match_at_boundary(self):
        # |color - ref| 恰等于 eps_color → 接受（边界含等号）。
        # 用可精确表示的边界值（0.8 vs 1.0 的差在浮点下为 0.199...96 ≤ 0.2），
        # 避免 0.7/0.9 这类差略大于 0.2 的浮点表示伪影。
        assert self.eng.is_original_track(
            150, 140, gated=True, color_score=0.8, ref_color=1.0)


class TestR4KFprediction:
    # A2 R4 重现位置基准升级：改用 KF 预测位置（优化方案 V2）
    def setup_method(self):
        self.engine = RuleEngine({"symbolic": {
            "J_max": 48, "W_max": 5, "eps_reacq": 20.0,
        }})

    def _reacq_history(self):
        from udcat.core.types import (
            SymbolTuple, PositionBin, AreaBin, DeltaBin, DetectState,
        )
        # 上一帧 LOST、当前帧 DET → 重现帧
        return [SymbolTuple(PositionBin.C, AreaBin.MED,
                            DeltaBin.STABLE, DeltaBin.STABLE, DetectState.LOST, 0)]

    def test_r4_uses_predicted_position(self):
        # 提供 predicted_cx 时用它作预测基准，而非 prev_cx
        history = self._reacq_history()
        # prev_cx=100 但 KF 预测位置=160 → 位置误差 = |150-160| = 10
        result = self.engine.evaluate(history, 150.0, 100.0, 0, predicted_cx=160.0)
        assert result.rho_R4 == 10.0

    def test_r4_defaults_to_prev_cx(self):
        # 未提供 predicted_cx → 回退 prev_cx（向后兼容）
        history = self._reacq_history()
        result = self.engine.evaluate(history, 150.0, 100.0, 0)
        # 位置误差 = |150-100| = 50 → rho = 20-50 = -30，硬否决
        assert result.rho_R4 == -30.0
        assert result.R4_hard_violation

    def test_r4_custom_tolerance(self):
        # r4_tolerance 覆盖默认 ε_reacq（可由置信椭圆自适应）
        history = self._reacq_history()
        result = self.engine.evaluate(
            history, 150.0, 100.0, 0, predicted_cx=160.0, r4_tolerance=15.0)
        assert result.rho_R4 == 5.0

    def test_r4_custom_tolerance_with_prev_cx(self):
        # 无 predicted_cx + 自定义 r4_tolerance → prev_cx 基准 + 自定义容差
        history = self._reacq_history()
        result = self.engine.evaluate(history, 150.0, 100.0, 0, r4_tolerance=30.0)
        # 位置误差 = |150-100| = 50 → rho = 30-50 = -20，未到硬否决（-20 > -30）
        assert result.rho_R4 == -20.0
        assert not result.R4_hard_violation

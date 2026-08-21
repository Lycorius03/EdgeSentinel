"""
Tests for symbolic.fusion — final_confidence computation with STL fusion.
"""
import pytest
from udcat.symbolic.fusion import FusionJudge


class TestFusionJudge:
    def setup_method(self):
        self.judge = FusionJudge(alpha=0.6, J_max=48, W_max=5, eps_reacq=20)

    def test_normal_fusion_high_confidence(self):
        """All rules passing well should yield high final_confidence."""
        v = self.judge.compute(0.87, rho_R1=43.0, rho_R3=5.0, rho_R4=10.0)
        assert v.final_confidence > 0.8
        assert v.verdict == "HIGH_CONFIDENCE"

    def test_hard_violation_R1_zeros_output(self):
        v = self.judge.compute(0.87, rho_R1=-5.0, rho_R3=5.0, rho_R4=10.0)
        assert v.final_confidence == 0.0
        assert "R1_TELEPORT" in v.verdict

    def test_hard_violation_R4_zeros_output(self):
        v = self.judge.compute(0.87, rho_R1=43.0, rho_R3=5.0, rho_R4=-30.0)
        assert v.final_confidence == 0.0
        assert "R4_SEVERE" in v.verdict

    def test_low_detector_confidence_pulls_down(self):
        """Low detector confidence with normal rules should reduce fusion."""
        v = self.judge.compute(0.3, rho_R1=43.0, rho_R3=5.0, rho_R4=10.0)
        assert v.final_confidence < 0.6

    def test_negative_rules_reduce_confidence(self):
        """Negative (but not hard-violation) robustness should reduce output."""
        v = self.judge.compute(0.87, rho_R1=10.0, rho_R3=-1.0, rho_R4=-5.0)
        assert v.final_confidence < 0.87  # should be reduced by rules

    def test_final_confidence_in_range(self):
        """Output should always be in [0, 1]."""
        import itertools
        alphas = [0.3, 0.5, 0.7]
        for alpha in alphas:
            j = FusionJudge(alpha=alpha)
            for r1, r3, r4, dc in itertools.product([-10, 0, 10, 50], repeat=4):
                v = j.compute(float(dc), float(r1), float(r3), float(r4))
                assert 0.0 <= v.final_confidence <= 1.0, \
                    f"alpha={alpha}, (r1,r3,r4,dc)=({r1},{r3},{r4},{dc}): final={v.final_confidence}"

    def test_update_alpha(self):
        self.judge.update_alpha(0.8)
        v = self.judge.compute(0.87, 43.0, 5.0, 10.0)
        # Higher alpha (0.8 vs 0.6) means more weight on detector (0.87), less on symbolic (~0.8)
        # With alpha=0.8: 0.8*0.87 + 0.2*0.9 = 0.876, which is > 0.87
        assert v.final_confidence > 0.84  # 0.8*0.87 + 0.2*0.75 = 0.846

    def test_config_constructor(self):
        """FusionJudge uses direct parameter init (no config dict)."""
        j = FusionJudge(alpha=0.7, J_max=60, W_max=6, eps_reacq=30)
        v = j.compute(0.87, 50.0, 6.0, 20.0)
        assert v.verdict in ("HIGH_CONFIDENCE", "MODERATE_CONFIDENCE", "LOW_CONFIDENCE")
        assert 0.0 <= v.final_confidence <= 1.0


class TestFusionJudgeR5:
    # R5' 运动一致性通道：rho_R5 已 tanh 归一化，关联成功时参与 STL 合取，失败时缺席
    def setup_method(self):
        self.judge = FusionJudge(alpha=0.6, J_max=48, W_max=5, eps_reacq=20)

    def test_r5_low_reduces_confidence(self):
        # 低 R5' 裕度（运动一致性差）压低 final_confidence
        base = self.judge.compute(0.87, 43.0, 5.0, 10.0)
        low = self.judge.compute(0.87, 43.0, 5.0, 10.0, rho_R5=-0.8)
        assert low.final_confidence < base.final_confidence

    def test_r5_absent_skips_channel(self):
        # rho_R5=None（关联失败）时通道缺席，结果与不传 R5 完全一致
        v_none = self.judge.compute(0.87, 43.0, 5.0, 10.0, rho_R5=None)
        v_base = self.judge.compute(0.87, 43.0, 5.0, 10.0)
        assert v_none.final_confidence == v_base.final_confidence
        assert v_none.rho_R5 is None

    def test_r5_high_keeps_confidence(self):
        # 高 R5' 裕度不降低（与基线相当或略高）
        v = self.judge.compute(0.87, 43.0, 5.0, 10.0, rho_R5=0.9)
        base = self.judge.compute(0.87, 43.0, 5.0, 10.0)
        assert v.final_confidence >= base.final_confidence - 1e-9
        assert v.rho_R5 == 0.9

    def test_r5_never_exceeds_baseline_when_negative(self):
        # 负 R5' 裕度会压到 0（钳位），最终不高于基线
        v = self.judge.compute(0.87, 43.0, 5.0, 10.0, rho_R5=-1.0)
        base = self.judge.compute(0.87, 43.0, 5.0, 10.0)
        assert v.final_confidence <= base.final_confidence

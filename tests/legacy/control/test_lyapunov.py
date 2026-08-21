"""
Tests for control.lyapunov — bounded-disturbance Lyapunov analysis (V2 B2).
"""
import pytest

from udcat.control.lyapunov import LyapunovAnalyzer


class TestLyapunovCompletion:
    # V2 B2: 对增益律 K(t)=K_base*(1-u_t)*g(area_t) 的有界扰动分析补全
    def setup_method(self):
        self.an = LyapunovAnalyzer()

    def test_gain_lower_bound_formula(self):
        # K_min = K_base * (1 - u_max) * g_min；u_max<1 时恒正
        assert self.an.gain_lower_bound(1.0, 0.5, 0.3) == pytest.approx(0.15)
        assert self.an.gain_lower_bound(2.0, 0.9, 0.5) == pytest.approx(0.1)

    def test_gain_lower_bound_positive(self):
        # K_min > 0（u_max ∈ [0,1)，g_min > 0）
        assert self.an.gain_lower_bound(1.0, 1.0, 0.5) == pytest.approx(0.0)  # u_max=1 → 0
        assert self.an.gain_lower_bound(1.0, 0.9, 0.5) > 0.0

    def test_critical_radius(self):
        # 临界半径 r* = d_max / K_min：|e| > r* 时 V̇ < 0
        b = self.an.convergence_bound(k_min=1.0, d_max=0.5)
        assert b["critical_radius"] == pytest.approx(0.5)

    def test_dv_negative_when_error_large(self):
        # 大误差：-K_min e² + |e| d_max < 0 → 能量下降
        assert self.an.bound_dv(error=2.0, k_min=1.0, d_max=0.5) < 0

    def test_dv_positive_when_error_small(self):
        # 小误差：扰动主导 → 不保证收缩（诚实标注，非全局稳定）
        assert self.an.bound_dv(error=0.2, k_min=1.0, d_max=0.5) > 0

    def test_is_dv_negative_matches_radius(self):
        # is_dv_negative 与临界半径一致：e > r* 收缩，e < r* 不收缩
        assert self.an.is_dv_negative(2.0, k_min=1.0, d_max=0.5)
        assert not self.an.is_dv_negative(0.2, k_min=1.0, d_max=0.5)

    def test_dv_negative_requires_positive_kmin(self):
        # k_min <= 0 无下界可言 → 抛错
        with pytest.raises(ValueError):
            self.an.convergence_bound(k_min=0.0, d_max=0.5)

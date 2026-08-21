"""
Tests for symbolic discretization modules.
"""
import pytest
from udcat.symbolic.discretize_position import PositionDiscretizer
from udcat.symbolic.discretize_area import AreaDiscretizer
from udcat.symbolic.discretize_motion import MotionDiscretizer
from udcat.symbolic.discretize import Discretizer
from udcat.core.types import PositionBin, AreaBin, DeltaBin


class TestPositionDiscretizer:
    def test_all_bins(self):
        pd_ = PositionDiscretizer()
        assert pd_.discretize(-120) == PositionBin.LF
        assert pd_.discretize(-50) == PositionBin.LN
        assert pd_.discretize(0) == PositionBin.C
        assert pd_.discretize(50) == PositionBin.RN
        assert pd_.discretize(120) == PositionBin.RF

    def test_boundary_edges(self):
        pd_ = PositionDiscretizer([-160, -80, -20, 20, 80, 160])
        assert pd_.discretize(-80) == PositionBin.LN  # -80 >= b[1], < b[2]
        assert pd_.discretize(-20) == PositionBin.C   # -20 >= b[2], <= b[3]
        assert pd_.discretize(20) == PositionBin.C    # 20 <= b[3] → C
        assert pd_.discretize(25) == PositionBin.RN   # 25 > b[3], <= b[4]
        assert pd_.discretize(80) == PositionBin.RN   # 80 <= b[4]
        assert pd_.discretize(85) == PositionBin.RF   # 85 > b[4]

    def test_clamp_extremes(self):
        pd_ = PositionDiscretizer()
        assert pd_.discretize(-500) == PositionBin.LF
        assert pd_.discretize(500) == PositionBin.RF

    def test_invalid_boundaries(self):
        with pytest.raises(ValueError):
            PositionDiscretizer([0, 1, 2])

    def test_non_increasing_boundaries(self):
        with pytest.raises(ValueError):
            PositionDiscretizer([5, 4, 3, 2, 1, 0])


class TestAreaDiscretizer:
    def test_all_bins(self):
        ad = AreaDiscretizer()
        assert ad.discretize(200) == AreaBin.TINY
        assert ad.discretize(800) == AreaBin.SMALL
        assert ad.discretize(2500) == AreaBin.MED
        assert ad.discretize(6000) == AreaBin.LARGE
        assert ad.discretize(15000) == AreaBin.HUGE


class TestMotionDiscretizer:
    def setup_method(self):
        self.md = MotionDiscretizer()

    def test_delta_p_all(self):
        assert self.md.discretize_delta_p(3) == DeltaBin.STABLE
        assert self.md.discretize_delta_p(10) == DeltaBin.DRIFT
        assert self.md.discretize_delta_p(25) == DeltaBin.JUMP
        assert self.md.discretize_delta_p(50) == DeltaBin.TELEPORT

    def test_delta_a_stable(self):
        assert self.md.discretize_delta_a(0.05) == DeltaBin.STABLE

    def test_delta_a_grow(self):
        assert self.md.discretize_delta_a(0.5) == DeltaBin.GROW

    def test_delta_a_shrink(self):
        assert self.md.discretize_delta_a(-0.5) == DeltaBin.SHRINK

    def test_delta_a_burst(self):
        assert self.md.discretize_delta_a(0.8) == DeltaBin.BURST


class TestDiscretizer:
    def test_happy_path(self):
        d = Discretizer()
        sym = d.discretize(cx=10, area=3000, prev_cx=8, prev_area=2900,
                           detected=True, timestamp=0)
        assert sym.position == PositionBin.C
        assert sym.area == AreaBin.MED
        assert sym.delta_position == DeltaBin.STABLE
        assert sym.detected.value == "DET"

    def test_first_frame_no_previous(self):
        d = Discretizer()
        sym = d.discretize(cx=10, area=3000, prev_cx=None, prev_area=None,
                           detected=True, timestamp=0)
        assert sym.delta_position == DeltaBin.DRIFT  # default when no prev
        assert sym.delta_area == DeltaBin.STABLE

    def test_lost_symbol(self):
        d = Discretizer()
        sym = d.create_lost_symbol(42)
        assert sym.detected.value == "LOST"
        assert sym.timestamp == 42

    def test_teleport_detection(self):
        d = Discretizer()
        sym = d.discretize(cx=10, area=3000, prev_cx=160, prev_area=2900,
                           detected=True, timestamp=1)
        assert sym.delta_position == DeltaBin.TELEPORT

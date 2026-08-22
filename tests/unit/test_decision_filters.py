"""Unit tests for the five-layer decision filter and the APF obstacle planner."""

import numpy as np

from udcat.decision.apf import APFPlanner
from udcat.decision.five_layer_filter import FiveLayerFilter

_CONFIG = {
    "decision": {"conf_threshold_low": 0.2, "conf_threshold_mid": 0.5,
                 "min_distance": 0.3, "max_distance": 5.0, "risk_threshold": 0.7},
    "control": {"area_ref": 5000},
}


def _passing_args(**overrides) -> dict:
    """Baseline args that pass every layer; overrides flip one layer."""
    args = dict(final_confidence=0.9, cx=160.0, cy=120.0, area=2000.0,
                detector_confidence=0.8, cv_mask_ratio=0.7, uncertainty=0.1,
                nis=1.0, kalman_stable=True)
    args.update(overrides)
    return args


def test_five_layer_all_pass() -> None:
    result = FiveLayerFilter(_CONFIG).evaluate(**_passing_args())
    assert result["all_passed"] is True
    assert result["first_failure_layer"] is None


def test_five_layer_confidence_failure() -> None:
    result = FiveLayerFilter(_CONFIG).evaluate(**_passing_args(final_confidence=0.1))
    assert result["all_passed"] is False
    assert result["first_failure_layer"] == "confidence"


def test_five_layer_distance_failure() -> None:
    # area=100 -> distance = 5000/100 = 50 > max_distance 5.0.
    result = FiveLayerFilter(_CONFIG).evaluate(**_passing_args(area=100.0))
    assert result["first_failure_layer"] == "distance"


def test_five_layer_risk_failure() -> None:
    # High uncertainty + stale KF + NIS>5 -> risk 0.97 >= 0.7.
    result = FiveLayerFilter(_CONFIG).evaluate(
        **_passing_args(uncertainty=0.9, nis=6.0, kalman_stable=False))
    assert result["first_failure_layer"] == "risk"


def test_apf_attractive_pulls_toward_goal() -> None:
    planner = APFPlanner(attractive_gain=1.0, repulsive_gain=1.0, influence_distance=50.0)
    fx, fy = planner.compute_force((0.0, 0.0), (10.0, 0.0), [])
    assert fx > 0.0
    assert abs(fy) < 1e-9


def test_apf_repulsive_ignores_far_obstacle() -> None:
    planner = APFPlanner(attractive_gain=1.0, repulsive_gain=100.0, influence_distance=10.0)
    # Obstacle 100 px away is beyond the influence distance -> no repulsion.
    fx, fy = planner.compute_force((0.0, 0.0), (0.0, 0.0), [(100.0, 0.0)])
    assert abs(fx) < 1e-9 and abs(fy) < 1e-9


def test_apf_repulsive_steers_away_from_near_obstacle() -> None:
    planner = APFPlanner(attractive_gain=0.0, repulsive_gain=1.0, influence_distance=10.0)
    # Agent at origin, obstacle at +x -> repulsive force points away (-x).
    fx, fy = planner.compute_force((0.0, 0.0), (0.0, 0.0), [(2.0, 0.0)])
    assert fx < 0.0

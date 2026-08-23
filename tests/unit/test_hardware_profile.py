"""Tests for the hardware-calibrated compute policy (enhancement-plan section 5).

Covers C(a, H): a HardwareProfile carrying per-action costs with optional
uniform or non-uniform scaling, a CostModel query boundary, and a selector
factory that re-derives the optimal policy purely from the profile's costs.
"""

from udcat import ComputeAction, Uncertainty
from udcat.compute.hardware import (
    CostModel,
    HardwareProfile,
    build_selector,
    default_hardware_profile,
    hardware_profiles,
    scaled_profile,
)

HIGH = Uncertainty(0.9, 0.8, 0.8, 0.7)


def _base() -> HardwareProfile:
    return HardwareProfile(
        "base",
        {"local": 1.0, "expanded": 3.0, "enhanced": 8.0, "global": 15.0},
    )


def test_default_profile_reads_project_costs() -> None:
    from udcat.core.config import load_config

    profile = default_hardware_profile(load_config("configs/thresholds.yaml"))
    assert profile.cost(ComputeAction.LOCAL) == 1.0
    assert profile.cost(ComputeAction.GLOBAL) == 15.0


def test_profile_cost_with_uniform_scale() -> None:
    fast = scaled_profile(_base(), 0.5, "fast")
    assert fast.cost(ComputeAction.EXPANDED) == 1.5
    assert fast.cost(ComputeAction.GLOBAL) == 7.5


def test_profile_cost_with_nonuniform_scale() -> None:
    roi = scaled_profile(_base(), {"local": 0.5, "expanded": 0.25, "enhanced": 1.0, "global": 1.0}, "fast_roi")
    assert roi.cost(ComputeAction.EXPANDED) == 0.75
    assert roi.cost(ComputeAction.GLOBAL) == 15.0


def test_build_selector_uses_profile_costs() -> None:
    selector = build_selector(_base())
    decision = selector.select(HIGH, 4.0)
    assert decision.action is ComputeAction.EXPANDED
    assert decision.cost_ms <= 4.0


def test_decision_logic_recomputed_from_rescaled_costs() -> None:
    slow = scaled_profile(_base(), {"expanded": 2.0, "enhanced": 2.0, "global": 2.0}, "slow")
    selector = build_selector(slow)
    assert selector.select(HIGH, 4.0).action is ComputeAction.LOCAL


def test_cost_model_estimates_per_profile() -> None:
    model = CostModel(_base())
    assert model.estimate(ComputeAction.ENHANCED) == 8.0
    slow = scaled_profile(_base(), 2.0, "slow")
    assert model.estimate(ComputeAction.ENHANCED, profile=slow) == 16.0


def test_hardware_profiles_builds_presets() -> None:
    from udcat.core.config import load_config

    profiles = hardware_profiles(load_config("configs/thresholds.yaml"))
    assert set(profiles) >= {"base", "fast", "slow", "fast_roi"}
    assert profiles["fast"].cost(ComputeAction.GLOBAL) < profiles["base"].cost(ComputeAction.GLOBAL)
    assert profiles["slow"].cost(ComputeAction.GLOBAL) > profiles["base"].cost(ComputeAction.GLOBAL)

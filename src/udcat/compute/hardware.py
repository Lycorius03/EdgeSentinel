"""Hardware-calibrated action costs C(a, H).

The compute policy must not hard-code millisecond numbers; instead it is built
from a :class:`HardwareProfile` so that re-calibrating the profile re-derives
the optimal strategy (Hardware-Calibrated Compute Policy).
"""

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Tuple

from udcat.compute.action_selector import ComputeAction, ComputeActionSelector

DEFAULT_ACTION_COSTS: dict[str, float] = {
    "local": 1.0,
    "expanded": 3.0,
    "enhanced": 8.0,
    "global": 15.0,
}

# Cross-over benefit tables (same as experiments.runner) so a profile-built
# selector reproduces the runner's budget-sensitive behavior.
DEFAULT_REDUCTIONS: dict[str, Tuple[float, ...]] = {
    "local": (0.06, 0.08, 0.10, 0.12, 0.14),
    "expanded": (0.17, 0.30, 0.33, 0.42, 0.46),
    "enhanced": (0.30, 0.48, 0.72, 0.90, 0.96),
    "global": (0.40, 0.70, 1.16, 1.60, 2.00),
}

DEFAULT_UNCERTAINTY_WEIGHTS: Tuple[float, ...] = (0.30, 0.20, 0.20, 0.15, 0.15)


@dataclass(frozen=True)
class HardwareProfile:
    """Per-action costs for one hardware environment.

    ``action_costs_ms`` holds the base per-action cost and ``scale_factors`` an
    optional per-action multiplier (a uniform scalar or per-action mapping) so
    a profile can model platforms that are faster in some operations than in
    others.
    """

    name: str
    action_costs_ms: Mapping[str, float]
    scale_factors: Mapping[str, float] = field(default_factory=dict)

    def cost(self, action: object) -> float:
        """Return the effective cost of ``action`` on this hardware."""
        key = getattr(action, "value", str(action))
        return float(self.action_costs_ms[key]) * float(self.scale_factors.get(key, 1.0))


class CostModel:
    """Query boundary between the policy and the hardware cost table."""

    def __init__(self, profile: Optional[HardwareProfile] = None) -> None:
        self._profile = profile or HardwareProfile("base", dict(DEFAULT_ACTION_COSTS))

    def estimate(self, action: object, profile: Optional[HardwareProfile] = None) -> float:
        """Return the estimated cost of ``action`` on the given hardware."""
        return (profile or self._profile).cost(action)


def default_hardware_profile(config: Mapping[str, object] | None = None) -> HardwareProfile:
    """Build the base profile from ``udcat.compute.costs_ms`` (or defaults)."""
    costs = (config or {}).get("udcat", {}).get("compute", {}).get("costs_ms", DEFAULT_ACTION_COSTS)
    normalized = {str(key): float(value) for key, value in costs.items()}
    return HardwareProfile("base", normalized)


def scaled_profile(
    base: HardwareProfile,
    factors: object,
    name: str,
) -> HardwareProfile:
    """Return a profile whose costs are ``factors`` (scalar or per-action) times ``base``."""
    if isinstance(factors, (int, float)):
        scale = {action: float(factors) for action in base.action_costs_ms}
    else:
        scale = {str(key): float(value) for key, value in dict(factors).items()}
    return HardwareProfile(name, dict(base.action_costs_ms), scale)


def hardware_profiles(config: Mapping[str, object] | None = None) -> dict[str, HardwareProfile]:
    """Build the base profile plus every preset in ``hardware.scale_factors``."""
    base = default_hardware_profile(config)
    profiles: dict[str, HardwareProfile] = {"base": base}
    presets = (config or {}).get("hardware", {}).get("scale_factors", {})
    for name, factors in dict(presets).items():
        profiles[name] = scaled_profile(base, factors, name)
    return profiles


def build_selector(
    profile: HardwareProfile,
    reductions: Mapping[object, Sequence[float]] | None = None,
    uncertainty_weights: Sequence[float] | None = None,
    delta_gain: float = 0.5,
) -> ComputeActionSelector:
    """Build the policy from a hardware profile so no ms value is hard-coded."""
    costs = {action: profile.cost(action) for action in ComputeAction}
    table = reductions if reductions is not None else DEFAULT_REDUCTIONS
    reduction_map = {ComputeAction(key): tuple(float(v) for v in values) for key, values in table.items()}
    weights = tuple(uncertainty_weights) if uncertainty_weights is not None else DEFAULT_UNCERTAINTY_WEIGHTS
    return ComputeActionSelector(costs, reduction_map, weights, delta_gain)

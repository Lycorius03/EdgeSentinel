# Motion discretizer: maps inter-frame delta-position and delta-area to symbolic bins for the delta_P_t and delta_A_t dimensions in the 5D symbol tuple, classifying frame-to-frame change magnitude into discrete categories.
from typing import Dict, Optional
from udcat.core.types import DeltaBin
from udcat.core.constants import EPS


class MotionDiscretizer:
    # Discretizes inter-frame motion into symbolic delta bins: delta_P based on abs cx offset (STABLE <=5px, DRIFT <=15px, JUMP <=40px, TELEPORT >40px); delta_A based on area ratio (STABLE |ratio|<=10%, GROW >10%, SHRINK <-10%, BURST |ratio|>=60% overriding). Attributes: _dp_stable/drift/jump for position thresholds, _da_stable/burst for area thresholds.

    def __init__(self,
                 dp_thresholds: Optional[Dict[str, float]] = None,
                 da_thresholds: Optional[Dict[str, float]] = None):
        # Initialize with optional custom motion thresholds: dp_thresholds dict keys stable/drift/jump (default 5/15/40); da_thresholds dict keys stable/burst (default 0.10/0.60).
        if dp_thresholds is None:
            dp_thresholds = {}
        if da_thresholds is None:
            da_thresholds = {}

        self._dp_stable = float(dp_thresholds.get("stable", 5))
        self._dp_drift = float(dp_thresholds.get("drift", 15))
        self._dp_jump = float(dp_thresholds.get("jump", 40))

        self._da_stable = float(da_thresholds.get("stable", 0.10))
        self._da_burst = float(da_thresholds.get("burst", 0.60))

    def discretize_delta_p(self, abs_delta_cx: float) -> DeltaBin:
        # Categorize absolute position change into a motion bin: abs_delta_cx is absolute cx offset change between frames in pixels; returns STABLE, DRIFT, JUMP, or TELEPORT.
        if abs_delta_cx <= self._dp_stable:
            return DeltaBin.STABLE
        elif abs_delta_cx <= self._dp_drift:
            return DeltaBin.DRIFT
        elif abs_delta_cx <= self._dp_jump:
            return DeltaBin.JUMP
        else:
            return DeltaBin.TELEPORT

    def discretize_delta_a(self, area_ratio: float) -> DeltaBin:
        # Categorize area change ratio into a motion bin: area_ratio = (area_t - area_{t-1}) / max(area_{t-1}, 1), positive=growing negative=shrinking; returns STABLE, GROW, SHRINK, or BURST. BURST takes priority: extreme change in either direction.
        if abs(area_ratio) >= self._da_burst:
            return DeltaBin.BURST
        elif area_ratio > self._da_stable:
            return DeltaBin.GROW
        elif area_ratio < -self._da_stable:
            return DeltaBin.SHRINK
        else:
            return DeltaBin.STABLE

    def get_dp_thresholds(self) -> Dict[str, float]:
        # Return current delta-P thresholds as a dict.
        return {
            "stable": self._dp_stable,
            "drift": self._dp_drift,
            "jump": self._dp_jump,
        }

    def get_da_thresholds(self) -> Dict[str, float]:
        # Return current delta-A thresholds as a dict.
        return {
            "stable": self._da_stable,
            "burst": self._da_burst,
        }

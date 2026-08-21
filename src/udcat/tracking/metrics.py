"""
模块名: tracking.metrics
功能: Data collector for tracking module metrics (NSA-KF state, covariance,
      innovation, NIS, Kalman gain, adaptive noise, numerical stability)
所属系统: EdgeSentinel
创建日期: 2026-07-21
最后修改: 2026-07-21
"""
from typing import Any, Dict, Optional

from udcat.core.data_collector import BaseDataCollector

_NS = "tracking"


class TrackingMetrics(BaseDataCollector):
    """Collects per-frame tracking metrics with tracking_ namespace."""

    def __init__(self) -> None:
        self._data: Dict[str, Optional[Any]] = {
            "state_x": None,
            "covariance_diag": None,
            "covariance_trace": None,
            "innovation_raw": None,
            "nis_scalar": None,
            "nis_in_bounds": None,
            "kalman_gain_norm": None,
            "R_base": None,
            "R_adapted": None,
            "numerical_stability_ok": None,
        }

    # ------------------------------------------------------------------
    def update(self, **kwargs: Any) -> None:
        """Store latest tracking metric values.

        Only keys that match the defined fields are accepted; unrecognised
        keys are silently ignored.
        """
        for key, value in kwargs.items():
            if key in self._data:
                self._data[key] = value

    # ------------------------------------------------------------------
    def collect(self) -> Dict[str, Any]:
        """Return a flat dict with tracking_-prefixed keys.

        Returns:
            dict: e.g. {"tracking_state_x": [...], ...}
        """
        return {f"{_NS}_{k}": v for k, v in self._data.items()}

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Clear all stored metrics back to None."""
        for key in self._data:
            self._data[key] = None

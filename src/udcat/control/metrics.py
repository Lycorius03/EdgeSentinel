# control.metrics: Data collector for control module metrics (adaptive gain, area tracking, offset filtering, Lyapunov stability analysis), EdgeSentinel, 2026-07-21
from typing import Any, Dict, Optional

from udcat.core.data_collector import BaseDataCollector

_NS = "control"


class ControlMetrics(BaseDataCollector):
    # Collects per-frame control metrics with control_ namespace.

    def __init__(self) -> None:
        self._data: Dict[str, Optional[Any]] = {
            "K_base": None,
            "K_gain": None,
            "u_t_input": None,
            "area_current": None,
            "area_ref": None,
            "g_area": None,
            "cx_offset_raw": None,
            "cx_offset_filtered": None,
            "lyapunov_V": None,
            "lyapunov_dV": None,
            "lyapunov_decreasing": None,
        }

    # ------------------------------------------------------------------
    def update(self, **kwargs: Any) -> None:
        # Store latest control metric values; only keys matching defined fields are accepted, unrecognised keys are silently ignored.
        for key, value in kwargs.items():
            if key in self._data:
                self._data[key] = value

    # ------------------------------------------------------------------
    def collect(self) -> Dict[str, Any]:
        # Return a flat dict with control_-prefixed keys, e.g. {"control_K_base": 1.0, ...}
        return {f"{_NS}_{k}": v for k, v in self._data.items()}

    # ------------------------------------------------------------------
    def reset(self) -> None:
        # Clear all stored metrics back to None.
        for key in self._data:
            self._data[key] = None

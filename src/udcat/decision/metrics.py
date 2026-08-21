# 模块名: decision.metrics | 功能: Data collector for decision module metrics (FSM state, five-layer filter pass/fail, APF forces, transition tracking) | 所属系统: EdgeSentinel | 创建日期: 2026-07-21 | 最后修改: 2026-07-21
from typing import Any, Dict, Optional

from udcat.core.data_collector import BaseDataCollector

_NS = "decision"


class DecisionMetrics(BaseDataCollector):
    # Collects per-frame decision metrics with decision_ namespace.
    def __init__(self) -> None:
        self._data: Dict[str, Optional[Any]] = {
            "current_state": None,
            "previous_state": None,
            "state_duration_frames": None,
            "transition_triggered": None,
            "layer_1_passed": None,
            "layer_2_passed": None,
            "layer_3_passed": None,
            "layer_4_passed": None,
            "layer_5_passed": None,
            "all_passed": None,
            "first_failure_layer": None,
            "apf_force_x": None,
            "apf_force_y": None,
        }

    # ------------------------------------------------------------------
    def update(self, **kwargs: Any) -> None:
        # Store latest decision metric values. Only keys that match the defined fields are accepted; unrecognised keys are silently ignored.
        for key, value in kwargs.items():
            if key in self._data:
                self._data[key] = value

    # ------------------------------------------------------------------
    def collect(self) -> Dict[str, Any]:
        # Return a flat dict with decision_-prefixed keys, e.g. {"decision_current_state": "TRACKING", ...}
        return {f"{_NS}_{k}": v for k, v in self._data.items()}

    # ------------------------------------------------------------------
    def reset(self) -> None:
        # Clear all stored metrics back to None.
        for key in self._data:
            self._data[key] = None

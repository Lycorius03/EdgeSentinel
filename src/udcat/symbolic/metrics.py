# 模块名: symbolic.metrics — Data collector for symbolic module metrics (sigma, rho, fusion confidence, verdict, target-switch), EdgeSentinel, 2026-07-21.
from typing import Any, Dict, Optional

from udcat.core.data_collector import BaseDataCollector

_NS = "symbolic"


class SymbolicMetrics(BaseDataCollector):
    # Collects per-frame symbolic reasoning metrics with symbolic_ namespace.
    def __init__(self) -> None:
        self._data: Dict[str, Optional[Any]] = {
            "sigma_P": None,
            "sigma_A": None,
            "sigma_delta_P": None,
            "sigma_delta_A": None,
            "sigma_D": None,
            "R1_rho_raw": None,
            "R1_hard_violation": None,
            "R3_rho_raw": None,
            "R4_rho_raw": None,
            "R4_hard_violation": None,
            "n_R3": None,
            "n_R4": None,
            "symbolic_margin": None,
            "symbolic_margin_unit": None,
            "alpha": None,
            "final_confidence": None,
            "verdict": None,
            "switch_active": None,
            "switch_verdict": None,
        }

    # ------------------------------------------------------------------ Store latest symbolic metric values; only matching keys accepted, unrecognised keys silently ignored.
    def update(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if key in self._data:
                self._data[key] = value

    # ------------------------------------------------------------------ Return flat dict with symbolic_-prefixed keys, e.g. {"symbolic_sigma_P": 0.5, ...}.
    def collect(self) -> Dict[str, Any]:
        return {f"{_NS}_{k}": v for k, v in self._data.items()}

    # ------------------------------------------------------------------ Clear all stored metrics back to None.
    def reset(self) -> None:
        for key in self._data:
            self._data[key] = None

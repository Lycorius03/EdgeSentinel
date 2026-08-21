# calibration.stats_collector — Accumulate and analyse per-frame statistics for EdgeSentinel calibration
import json
import os
from typing import Any, Optional

import numpy as np


class StatsCollector:
    # Collects inter-frame delta magnitudes, area-change rates, reacquisition errors, and lost-object durations across a KITTI sequence; provides percentile queries and JSON persistence for calibration parameters: J_max (p99.5 of |Δcx|), area_change_rate_max (p99.5 of |A_t/A_{t-1}-1|), eps_reacq (p95 of reacq L2 error), W_max (p95 of lost-duration histogram)

    def __init__(self) -> None:
        self.delta_cx_values: list[float] = []
        self.area_change_rates: list[float] = []
        self.reacq_errors: list[float] = []
        self.lost_durations: list[int] = []

    # --- Data feeders ---
    def add_inter_frame_delta(self, delta_cx: float) -> None:
        # Record an absolute inter-frame change in bounding-box centre-x (pixels).
        self.delta_cx_values.append(abs(delta_cx))

    def add_area_change_rate(self, rate: float) -> None:
        # Record an absolute relative area-change rate: |A_t / A_{t-1} - 1|.
        self.area_change_rates.append(rate)

    def add_reacq_error(self, error: float) -> None:
        # Record L2 error (pixels) between predicted and actual position at reacquisition.
        self.reacq_errors.append(error)

    def add_lost_duration(self, frames: int) -> None:
        # Record a contiguous lost-duration span (number of frames).
        self.lost_durations.append(frames)

    # --- Percentile computation ---
    @staticmethod
    def compute_percentile(values: list[float], p: float) -> float:
        # Linear-interpolation percentile (matches numpy 'linear' method); values: sorted/unsorted numeric list; p: percentile in [0,100]; returns value at p-th percentile, 0.0 for empty input
        if not values:
            return 0.0
        arr = np.asarray(values, dtype=np.float64)
        return float(np.percentile(arr, p, method="linear"))

    # --- Calibrated-parameter queries ---
    def get_J_max(self, percentile: float = 99.5) -> float:
        # J_max — the `percentile`-th percentile of |Δcx| (pixels).
        return self.compute_percentile(self.delta_cx_values, percentile)

    def get_area_change_max(self, percentile: float = 99.5) -> float:
        # p99.5 of the absolute relative area-change rate.
        return self.compute_percentile(self.area_change_rates, percentile)

    def get_eps_reacq(self, percentile: float = 95.0) -> float:
        # ε_reacq — p95 of reacquisition L2 error (pixels).
        return self.compute_percentile(self.reacq_errors, percentile)

    def get_W_max_candidate(self) -> int:
        # Suggest W_max from lost-duration data; uses p95 clamped to [1,30] rounded up, falls back to 5 when no data
        if not self.lost_durations:
            return 5
        p95 = self.compute_percentile(
            [float(d) for d in self.lost_durations], 95.0
        )
        return max(1, min(30, int(np.ceil(p95))))

    # --- Summary & persistence ---
    def get_summary(self) -> dict[str, Any]:
        # Return a dict with calibrated parameter values and sample counts.
        return {
            "num_delta_cx_samples": len(self.delta_cx_values),
            "num_area_change_samples": len(self.area_change_rates),
            "num_reacq_errors": len(self.reacq_errors),
            "num_lost_durations": len(self.lost_durations),
            "J_max": self.get_J_max(),
            "area_change_rate_max": self.get_area_change_max(),
            "eps_reacq": self.get_eps_reacq(),
            "W_max_candidate": self.get_W_max_candidate(),
        }

    def save(self, path: str) -> None:
        # Persist all raw arrays and summary to a JSON file.
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload: dict[str, Any] = {
            "delta_cx_values": self.delta_cx_values,
            "area_change_rates": self.area_change_rates,
            "reacq_errors": self.reacq_errors,
            "lost_durations": self.lost_durations,
            "summary": self.get_summary(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @staticmethod
    def load(path: str) -> "StatsCollector":
        # Restore a StatsCollector from a JSON file previously created by save().
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        sc = StatsCollector()
        sc.delta_cx_values = payload["delta_cx_values"]
        sc.area_change_rates = payload["area_change_rates"]
        sc.reacq_errors = payload["reacq_errors"]
        sc.lost_durations = payload["lost_durations"]
        return sc

"""Expand the search window gradually as prediction uncertainty grows."""

from dataclasses import dataclass
from enum import Enum
from math import sqrt
from typing import Tuple


class ReacquisitionStage(str, Enum):
    TRACK = "track"
    DEGRADED = "degraded"
    PREDICT = "predict"
    LOCAL = "local_reacq"
    REGIONAL = "regional_reacq"
    GLOBAL = "global_reacq"
    LOST = "lost"


@dataclass(frozen=True)
class SearchWindow:
    """Square search window centered on the predicted target."""

    center: Tuple[float, float]
    radius: float
    stage: ReacquisitionStage


class ProgressiveReacquisition:
    """State machine for bounded, progressively wider reacquisition.

    Besides the stage/radius mapping, it carries a multi-frame CONFIRMING
    confirmation counter and a recovery down-ramp so a reacquired target does
    not snap straight back to the cheapest search level.
    """

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self._thresholds = tuple(int(x) for x in cfg.get("stage_thresholds", (0, 1, 2, 4, 8, 15)))
        if len(self._thresholds) != 6 or tuple(sorted(self._thresholds)) != self._thresholds:
            raise ValueError("stage_thresholds must contain six ascending values")
        self._radius_gain = float(cfg.get("radius_gain", 2.5))
        self._velocity_gain = float(cfg.get("velocity_gain", 1.0))
        self._lost_gain = float(cfg.get("lost_gain", 6.0))
        self._max_radius = float(cfg.get("max_radius", 320.0))
        self._lost_after = int(cfg.get("lost_after", 30))
        self._confirm_frames = int(cfg.get("confirm_frames", 3))
        self._confirm_threshold = float(cfg.get("confirm_threshold", 0.5))
        self._recovery_ramp = tuple(
            ReacquisitionStage(str(x))
            for x in cfg.get("recovery_ramp", ("global_reacq", "regional_reacq", "local_reacq", "track"))
        )
        self._confirm_count = 0

    def window(self, center: Tuple[float, float], covariance: float, speed: float, lost_frames: int) -> SearchWindow:
        """Compute the stage and radius for the current prediction."""
        stage = self.stage(lost_frames)
        radius = self._radius_gain * sqrt(max(0.0, covariance)) + self._velocity_gain * max(0.0, speed) + self._lost_gain * max(0, lost_frames)
        return SearchWindow(center, min(self._max_radius, max(1.0, radius)), stage)

    def stage(self, lost_frames: int) -> ReacquisitionStage:
        """Map consecutive misses to the progressive reacquisition stage."""
        n = max(0, int(lost_frames))
        if n >= self._lost_after:
            return ReacquisitionStage.LOST
        stages = (ReacquisitionStage.TRACK, ReacquisitionStage.DEGRADED, ReacquisitionStage.PREDICT,
                  ReacquisitionStage.LOCAL, ReacquisitionStage.REGIONAL, ReacquisitionStage.GLOBAL)
        for index in range(len(self._thresholds) - 1, -1, -1):
            if n >= self._thresholds[index]:
                return stages[index]
        return ReacquisitionStage.TRACK

    def accept(self, identity_score: float, nis: float, gate_threshold: float) -> bool:
        """Accept reacquisition only when identity and motion evidence agree."""
        return float(identity_score) >= 0.5 and float(nis) <= float(gate_threshold)

    def confirm_recovery(self, identity_score: float, nis: float, gate_threshold: float) -> bool:
        """Require ``confirm_frames`` consecutive identity-plus-motion passes."""
        if float(identity_score) >= self._confirm_threshold and float(nis) <= float(gate_threshold):
            self._confirm_count += 1
        else:
            self._confirm_count = 0
        if self._confirm_count >= self._confirm_frames:
            self._confirm_count = 0
            return True
        return False

    def reset_recovery(self) -> None:
        """Clear the confirmation counter (e.g. when the track re-lost)."""
        self._confirm_count = 0

    def ramp(self, stage: ReacquisitionStage) -> ReacquisitionStage:
        """Return the next cheaper stage after a confirmed recovery (hysteresis)."""
        if stage in self._recovery_ramp and self._recovery_ramp.index(stage) < len(self._recovery_ramp) - 1:
            return self._recovery_ramp[self._recovery_ramp.index(stage) + 1]
        return stage

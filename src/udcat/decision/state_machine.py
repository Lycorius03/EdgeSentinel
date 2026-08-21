"""Finite-state decisions for tracking, degradation, recovery, and loss."""

from enum import Enum


class TrackMode(str, Enum):
    """Public high-level track modes."""

    TRACK = "track"
    DEGRADED = "degraded"
    PREDICT = "predict"
    REACQUIRE = "reacquire"
    LOST = "lost"


class TrackStateMachine:
    """Apply confidence and association outcomes with explicit hysteresis."""

    def __init__(self, degraded_threshold: float = 0.5, lost_after: int = 15) -> None:
        self.degraded_threshold = float(degraded_threshold)
        self.lost_after = int(lost_after)
        self.mode = TrackMode.PREDICT

    def update(self, confidence: float, associated: bool, lost_frames: int) -> TrackMode:
        """Return the next mode without making output or hardware decisions."""
        if lost_frames >= self.lost_after:
            self.mode = TrackMode.LOST
        elif associated and confidence >= self.degraded_threshold:
            self.mode = TrackMode.TRACK
        elif associated:
            self.mode = TrackMode.DEGRADED
        elif lost_frames > 0:
            self.mode = TrackMode.REACQUIRE
        else:
            self.mode = TrackMode.PREDICT
        return self.mode

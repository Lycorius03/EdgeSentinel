"""Stable state contracts shared by UDCAT pipeline stages."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class TrackEstimate:
    """Predicted track state consumed by observation and recovery stages."""

    center: Tuple[float, float]
    velocity: Tuple[float, float]
    covariance: np.ndarray
    area: float
    uncertainty: float
    lost_frames: int = 0
    signature: Tuple[float, float] | None = None  # tracked target (color, shape) reference
    velocity_delta: float = 0.0  # per-frame image-plane speed change dv_t

    @property
    def speed(self) -> float:
        """Return image-plane speed in pixels per frame."""
        return float(np.hypot(*self.velocity))

    @property
    def position_variance(self) -> float:
        """Return the trace of the 2D position covariance."""
        return float(np.trace(np.asarray(self.covariance)[:2, :2]))


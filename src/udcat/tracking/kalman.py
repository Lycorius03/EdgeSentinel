"""Constant-velocity Kalman tracker with adaptive observation noise."""

from typing import Tuple

import numpy as np

from udcat.core.state import TrackEstimate


class KalmanTracker:
    """Small 2D constant-velocity estimator suitable for PC and MCU adapters."""

    def __init__(self, measurement_var: float = 8.0, process_var: float = 0.5, uncertainty_gain: float = 2.0) -> None:
        self.measurement_var = float(measurement_var)
        self.process_var = float(process_var)
        self.uncertainty_gain = float(uncertainty_gain)
        self._state: np.ndarray | None = None
        self._covariance: np.ndarray | None = None

    def initialize(self, center: Tuple[float, float], area: float = 0.0) -> TrackEstimate:
        """Initialize position and zero velocity."""
        self._state = np.array([center[0], center[1], 0.0, 0.0], dtype=float)
        self._covariance = np.diag([100.0, 100.0, 10.0, 10.0])
        return self.estimate(area, 0.0)

    def predict(self, area: float = 0.0, uncertainty: float = 0.0) -> TrackEstimate:
        """Advance the state one frame without an observation."""
        self._require_initialized()
        transition = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        process = np.eye(4, dtype=float) * self.process_var
        self._state = transition @ self._state
        self._covariance = transition @ self._covariance @ transition.T + process
        return self.estimate(area, uncertainty, lost_frames=1)

    def update(self, center: Tuple[float, float], area: float, uncertainty: float) -> TrackEstimate:
        """Fuse one observed center with adaptive measurement noise."""
        self._require_initialized()
        measurement = np.asarray(center, dtype=float)
        observation = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        noise = np.eye(2) * self.measurement_var * (1.0 + self.uncertainty_gain * float(uncertainty))
        innovation = measurement - observation @ self._state
        innovation_covariance = observation @ self._covariance @ observation.T + noise
        gain = self._covariance @ observation.T @ np.linalg.pinv(innovation_covariance)
        self._state = self._state + gain @ innovation
        self._covariance = (np.eye(4) - gain @ observation) @ self._covariance
        return self.estimate(area, uncertainty)

    def estimate(self, area: float, uncertainty: float, lost_frames: int = 0) -> TrackEstimate:
        """Return a copy of the current tracking estimate."""
        self._require_initialized()
        return TrackEstimate(tuple(self._state[:2]), tuple(self._state[2:]), self._covariance.copy(), float(area), float(uncertainty), lost_frames)

    def _require_initialized(self) -> None:
        if self._state is None or self._covariance is None:
            raise RuntimeError("KalmanTracker is not initialized")

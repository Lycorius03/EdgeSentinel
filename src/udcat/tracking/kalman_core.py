# EdgeSentinel NSA-KF tracking pipeline: Standard Kalman filter predict/update loop with numerical stability checks.
from typing import Tuple

import numpy as np
import numpy.linalg as npla

from udcat.core.constants import EPS
from udcat.core.exceptions import KalmanStabilityError


class KalmanCore:
    # Standard Kalman filter providing predict, update, health-monitoring, NIS diagnostics, and pseudo-inverse fallback for numerical stability.

    # --- Thresholds ---
    MAX_CONDITION: float = 1e10

    def __init__(self, state_dim: int, meas_dim: int) -> None:
        # Initialise dimensions: state_dim (typically 4) and meas_dim (typically 2).
        self.state_dim = state_dim
        self.meas_dim = meas_dim

    # --- Predict ---
    @staticmethod
    def predict(
        x: np.ndarray, P: np.ndarray, F: np.ndarray, Q: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Kalman predict step: x_pred = F @ x, P_pred = F @ P @ F.T + Q.
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        return x_pred, P_pred

    # --- Update ---
    def update(
        self,
        x_pred: np.ndarray,
        P_pred: np.ndarray,
        z: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        # Kalman update step with NIS and gain-norm diagnostics; returns (x_upd, P_upd, nis, gain_norm).

        # 1. Innovation
        y = self.innovation(z, H, x_pred)

        # 2. Innovation covariance (with regularisation)
        S = self.innovation_covariance(H, P_pred, R)

        # 3. Kalman gain (robust inversion)
        K = self.kalman_gain(P_pred, H, S)

        # 4. State update
        x_upd = x_pred + K @ y

        # 5. Joseph-form covariance update (numerically stable)
        I_KH = np.eye(self.state_dim) - K @ H
        P_upd = I_KH @ P_pred @ I_KH.T + K @ R @ K.T
        P_upd = 0.5 * (P_upd + P_upd.T)  # enforce symmetry

        # 6. Diagnostics
        nis = self._compute_nis(y, S)
        gain_norm = float(npla.norm(K, ord="fro"))

        return x_upd, P_upd, nis, gain_norm

    # --- Sub-steps (public for inspection) ---
    @staticmethod
    def innovation(z: np.ndarray, H: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
        # Measurement residual: y = z - H @ x_pred.
        return z - H @ x_pred

    @staticmethod
    def innovation_covariance(
        H: np.ndarray, P_pred: np.ndarray, R: np.ndarray
    ) -> np.ndarray:
        # S = H @ P_pred @ H.T + R, regularised with EPS * I for safety.
        S = H @ P_pred @ H.T + R
        S += np.eye(S.shape[0]) * EPS
        return S

    def kalman_gain(
        self, P_pred: np.ndarray, H: np.ndarray, S: np.ndarray
    ) -> np.ndarray:
        # K = P_pred @ H.T @ inv(S), with pseudo-inverse fallback when cond > MAX_CONDITION.

        # Check conditioning
        cond = np.linalg.cond(S)  # type: ignore[no-untyped-call]
        try:
            if cond <= self.MAX_CONDITION:
                S_inv = npla.inv(S)
            else:
                S_inv = npla.pinv(S, hermitian=True)
        except npla.LinAlgError:
            S_inv = npla.pinv(S, hermitian=True)

        return P_pred @ H.T @ S_inv

    @staticmethod
    def _compute_nis(innovation: np.ndarray, S: np.ndarray) -> float:
        # Normalised Innovation Squared: nis = y.T @ inv(S) @ y, with pseudo-inverse fallback.
        try:
            S_inv = npla.inv(S)
        except npla.LinAlgError:
            S_inv = npla.pinv(S, hermitian=True)
        return float(innovation.T @ S_inv @ innovation)

    # --- Health check ---
    @staticmethod
    def check_numerical_stability(P: np.ndarray) -> bool:
        # Return True if covariance P is well-conditioned (cond <= MAX_CONDITION and all eigenvalues > 0).
        eigvals = npla.eigvalsh(P)
        if np.any(eigvals <= 0.0):
            return False
        cond = eigvals[-1] / eigvals[0]
        return cond <= KalmanCore.MAX_CONDITION

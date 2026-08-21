# tracking.state_model: Kalman state vector definition and motion model factory methods for EdgeSentinel NSA-KF tracking pipeline (created 2026-07-21, modified 2026-07-21)

from typing import Tuple

import numpy as np

from udcat.core.constants import KALMAN_STATE_DIM, KALMAN_MEAS_DIM


class StateModel:
    # Defines the Kalman state vector [cx, cy, vx, vy] and its constant-velocity motion model (position-only measurement, dt * velocity advance).

    # Class-level constants
    STATE_DIM: int = KALMAN_STATE_DIM   # 4: [cx, cy, vx, vy]
    MEAS_DIM: int = KALMAN_MEAS_DIM     # 2: [cx, cy]

    # Default process-noise covariance (tunable per application)
    DEFAULT_Q: np.ndarray = np.diag([0.1, 0.1, 0.5, 0.5])

    # Initial covariance default values
    DEFAULT_INITIAL_POS_VAR: float = 100.0
    DEFAULT_INITIAL_VEL_VAR: float = 10.0

    # Public API

    @staticmethod
    def create_initial_state(cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray]:
        # Build initial state vector [cx, cy, 0, 0] and diagonal covariance P0 (pos_var=100, vel_var=10); returns (x0, P0) tuple.
        x0 = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        P0 = np.diag([
            StateModel.DEFAULT_INITIAL_POS_VAR,   # var_cx
            StateModel.DEFAULT_INITIAL_POS_VAR,   # var_cy
            StateModel.DEFAULT_INITIAL_VEL_VAR,   # var_vx
            StateModel.DEFAULT_INITIAL_VEL_VAR,   # var_vy
        ])
        return x0, P0

    @staticmethod
    def state_transition_matrix(dt: float = 1.0) -> np.ndarray:
        # Constant-velocity state transition matrix F (4x4): [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]].
        F = np.eye(StateModel.STATE_DIM, dtype=np.float64)
        F[0, 2] = dt
        F[1, 3] = dt
        return F

    @staticmethod
    def measurement_matrix() -> np.ndarray:
        # Observation matrix H (2x4) extracting [cx, cy] position: [[1,0,0,0],[0,1,0,0]].
        H = np.zeros((StateModel.MEAS_DIM, StateModel.STATE_DIM), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        return H

    @staticmethod
    def get_position(state: np.ndarray) -> Tuple[float, float]:
        # Extract (cx, cy) position from state vector, returned as tuple of floats.
        return (float(state[0]), float(state[1]))

    @staticmethod
    def get_velocity(state: np.ndarray) -> Tuple[float, float]:
        # Extract (vx, vy) velocity from state vector, returned as tuple of floats.
        return (float(state[2]), float(state[3]))

    @staticmethod
    def predict_state(state: np.ndarray, F: np.ndarray) -> np.ndarray:
        # Advance state by one time-step: x_pred = F @ x, returns predicted state vector (4,).
        return F @ state

    @staticmethod
    def predict_covariance(P: np.ndarray, F: np.ndarray, Q: np.ndarray) -> np.ndarray:
        # Project error covariance forward: P_pred = F @ P @ F.T + Q, returns predicted covariance (4,4).
        return F @ P @ F.T + Q

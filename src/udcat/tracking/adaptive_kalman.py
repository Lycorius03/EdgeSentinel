"""
模块名: tracking.adaptive_kalman
功能: NSA-KF enhanced adaptive Kalman filter — main entry point
所属系统: EdgeSentinel — NSA-KF tracking pipeline
创建日期: 2026-07-21
最后修改: 2026-07-21

Workflow per measurement
------------------------
1. Adapt R_t based on uncertainty u_t via NoiseAdapter.
2. Predict state and covariance (KalmanCore.predict).
3. Update with adapted R_t (KalmanCore.update), computing NIS.
4. Check numerical stability of the resulting covariance.
5. Return a populated TrackingState.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from udcat.core.constants import KALMAN_STATE_DIM, KALMAN_MEAS_DIM, EPS
from udcat.core.exceptions import KalmanStabilityError
from udcat.core.types import TrackingState

from udcat.tracking.state_model import StateModel
from udcat.tracking.kalman_core import KalmanCore
from udcat.tracking.noise_adapter import NoiseAdapter


class AdaptiveKalmanFilter:
    """NSA-KF enhanced adaptive Kalman filter.

    Combines a constant-velocity motion model with an uncertainty-driven
    measurement-noise adapter.  Designed for embedded deployment (frozen
    perception frontend, zero NN training cost per deployment).

    Typical usage::

        config = {
            "R_base_diag": 25.0,
            "k_R": 1.5,
        }
        akf = AdaptiveKalmanFilter(config)
        akf.initialize(center_x, center_y)

        for measurement, u_t in stream:
            state = akf.update(measurement.cx, measurement.cy, u_t)
            print(state.position, state.velocity)
    """

    # Default configuration values
    DEFAULT_R_BASE_DIAG: float = 25.0
    DEFAULT_K_R: float = 1.0

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialise the adaptive Kalman filter from a configuration dict.

        Args:
            config: Dictionary with optional keys:
                - R_base_diag (float): Diagonal value for base measurement
                  noise covariance.  Default 25.0.
                - k_R (float): Adaptive coefficient for uncertainty scaling.
                  Default 1.0.

        Raises:
            KalmanStabilityError: If the initial covariance is already
                ill-conditioned.
        """
        cfg = config or {}

        # --- extract configuration ---
        # Config is passed as the full pipeline config (nested "tracking" section)
        # by all callers (pipeline_runner / gui / kitti test / unit tests).
        # Fall back to the whole dict for legacy flat usage, and accept both
        # "R_base" (thresholds.yaml / tests) and "R_base_diag" (docstring).
        tracking_cfg = cfg.get("tracking", cfg)
        if not isinstance(tracking_cfg, dict):
            tracking_cfg = cfg
        R_base_val = tracking_cfg.get(
            "R_base", tracking_cfg.get("R_base_diag", self.DEFAULT_R_BASE_DIAG)
        )
        R_base_diag = float(R_base_val)
        k_R = float(tracking_cfg.get("k_R", self.DEFAULT_K_R))

        # --- ORU recapture covariance (optimization-proposal Step 4) ---
        # 重捕获时位置/速度先验方差：小于初始 P（因有虚拟轨迹隐含速度估计）
        self._recap_pos_var = float(tracking_cfg.get("recap_pos_var", 25.0))
        self._recap_vel_var = float(tracking_cfg.get("recap_vel_var", 5.0))

        # --- Occlusion divergence control (optimization-proposal V2 A4) ---
        # 遮挡期纯外推会让预测发散（速度不变、P 无限增长）。三个轻量机制：
        # occl_damp_factor: 每遮挡帧速度衰减因子；occl_q_inflate: 过程噪声放大；
        # occl_p_cap: 位置方差上限（像素²），防 R7 位置门控范围无限扩大。
        self._occl_damp_factor = float(tracking_cfg.get("occl_damp_factor", 0.9))
        self._occl_q_inflate = float(tracking_cfg.get("occl_q_inflate", 1.5))
        self._occl_p_cap = float(tracking_cfg.get("occl_p_cap", 400.0))

        # --- sub-modules ---
        self.state_model = StateModel()
        self.kalman_core = KalmanCore(KALMAN_STATE_DIM, KALMAN_MEAS_DIM)

        R_base = np.diag([R_base_diag, R_base_diag])
        self.noise_adapter = NoiseAdapter(R_base, k_R=k_R)

        # --- mutable filter state ---
        self._x: Optional[np.ndarray] = None
        self._P: Optional[np.ndarray] = None
        self._initialized: bool = False
        self._stable: bool = True
        # ORU 遮挡回溯状态（遮挡前最后一次观测 + 时间戳）
        self._occlusion_z: Optional[np.ndarray] = None
        self._occlusion_t: int = 0

    # ------------------------------------------------------------------
    #  Lifecycle
    # ------------------------------------------------------------------
    def initialize(self, cx: float, cy: float) -> None:
        """Set the filter's initial state from a detection.

        Args:
            cx: Initial x-position of the target (pixels).
            cy: Initial y-position of the target (pixels).
        """
        self._x, self._P = self.state_model.create_initial_state(cx, cy)
        self._initialized = True
        self._stable = True
        self.noise_adapter.reset()

    def reset(self) -> None:
        """Re-initialise the filter to an uninitialised state.

        The next call to update() will raise until initialize() is called.
        """
        self._x = None
        self._P = None
        self._initialized = False
        self._stable = True
        self.noise_adapter.reset()
        self._occlusion_z = None
        self._occlusion_t = 0

    # ------------------------------------------------------------------
    #  Prediction
    # ------------------------------------------------------------------
    def predict(self, dt: float = 1.0) -> Tuple[float, float]:
        """Predict the next position without incorporating a measurement.

        Args:
            dt: Time step in seconds.  Default 1.0.

        Returns:
            (cx_pred, cy_pred) -- predicted position tuple.

        Raises:
            RuntimeError: If the filter has not been initialised.
        """
        self._require_initialized()

        F = self.state_model.state_transition_matrix(dt)
        Q = StateModel.DEFAULT_Q

        self._x, self._P = self.kalman_core.predict(self._x, self._P, F, Q)

        # Re-check stability after prediction
        self._stable = self.kalman_core.check_numerical_stability(self._P)

        return self.state_model.get_position(self._x)

    def predict_occluded(
        self, dt: float = 1.0, occluded_frames: int = 1
    ) -> Tuple[float, float]:
        """Predict during occlusion with divergence control (V2 A4).

        During pure extrapolation the constant-velocity model is unreliable:
        velocity is damped by occl_damp_factor^occluded_frames, process noise
        is inflated by occl_q_inflate, and position variance is capped at
        occl_p_cap so the R7 gating ellipse does not grow without bound.

        Args:
            dt: Time step in seconds.
            occluded_frames: Consecutive frames without a measurement so far.

        Returns:
            (cx_pred, cy_pred) -- damped predicted position tuple.

        Raises:
            RuntimeError: If the filter has not been initialised.
        """
        self._require_initialized()

        damp = self._occl_damp_factor ** float(occluded_frames)
        self._x[2] *= damp
        self._x[3] *= damp

        F = self.state_model.state_transition_matrix(dt)
        Q = StateModel.DEFAULT_Q * self._occl_q_inflate
        self._x, self._P = self.kalman_core.predict(self._x, self._P, F, Q)

        # Cap position variance (prevents unbounded ellipse inflation)
        self._P[0, 0] = min(self._P[0, 0], self._occl_p_cap)
        self._P[1, 1] = min(self._P[1, 1], self._occl_p_cap)

        self._stable = self.kalman_core.check_numerical_stability(self._P)

        return self.state_model.get_position(self._x)

    # ------------------------------------------------------------------
    #  Update (the main workhorse)
    # ------------------------------------------------------------------
    def update(
        self, measurement_cx: float, measurement_cy: float, u_t: float
    ) -> TrackingState:
        """Full NSA-KF predict+update cycle with adaptive R.

        Steps:
            1. Adapt R_t = R_base * (1 + k_R * u_t).
            2. Predict state and covariance (constant-velocity model).
            3. Kalman update using the adapted R_t.
            4. Numerical stability check.
            5. Return TrackingState.

        Args:
            measurement_cx: Measured x-position (pixels).
            measurement_cy: Measured y-position (pixels).
            u_t:            Detection uncertainty ∈ [0, 1].

        Returns:
            TrackingState with filtered position, velocity, and covariance.

        Raises:
            RuntimeError: If the filter has not been initialised.
            KalmanStabilityError: If the covariance becomes ill-conditioned
                after the update.
        """
        self._require_initialized()

        # 1. Adapt measurement noise
        R_t = self.noise_adapter.update(u_t)

        # 2. Predict
        F = self.state_model.state_transition_matrix(dt=1.0)
        Q = StateModel.DEFAULT_Q
        x_pred, P_pred = self.kalman_core.predict(self._x, self._P, F, Q)

        # 3. Update
        H = self.state_model.measurement_matrix()
        z = np.array([measurement_cx, measurement_cy], dtype=np.float64)
        x_upd, P_upd, nis, gain_norm = self.kalman_core.update(
            x_pred, P_pred, z, H, R_t
        )

        # 4. Store new state
        self._x = x_upd
        self._P = P_upd

        # 5. Stability check
        self._stable = self.kalman_core.check_numerical_stability(self._P)
        if not self._stable:
            raise KalmanStabilityError(
                "Covariance became ill-conditioned after update "
                f"(cond ~ {np.linalg.cond(self._P):.1e})"
            )

        # 6. Build tracking state
        position = self.state_model.get_position(self._x)
        velocity = self.state_model.get_velocity(self._x)

        return TrackingState(
            position=position,
            velocity=velocity,
            covariance=self._P.copy(),
        )

    # ------------------------------------------------------------------
    #  ORU back-correction (optimization-proposal Step 4)
    # ------------------------------------------------------------------
    def begin_occlusion(self, meas_cx: float, meas_cy: float, timestamp_ms: int) -> None:
        # 记录遮挡开始前的最后一次观测与时间戳，供重捕获时回溯修正。
        # 调用时机：R6 确认丢失、进入 REACQ 之前。
        self._occlusion_z = np.array([meas_cx, meas_cy], dtype=np.float64)
        self._occlusion_t = int(timestamp_ms)

    def recapture_correction(self, meas_cx: float, meas_cy: float, timestamp_ms: int) -> None:
        # ORU 轻量版：用遮挡前最后观测 + 重捕获观测构造虚拟轨迹，反算隐含速度并重置状态。
        # 只在重捕获事件触发一次（MCU 上开销可忽略）；无遮挡记录时退化为 initialize。
        # 效果：遮挡期纯外推累积的位置误差不被带入未来（OC-SORT 指出传统 SORT 的缺陷）。
        if self._occlusion_z is not None:
            dt_s = max((timestamp_ms - self._occlusion_t) / 1000.0, 1.0)
            vx = (meas_cx - self._occlusion_z[0]) / dt_s
            vy = (meas_cy - self._occlusion_z[1]) / dt_s
        else:
            vx, vy = 0.0, 0.0
        self._x = np.array([meas_cx, meas_cy, vx, vy], dtype=np.float64)
        self._P = np.diag([self._recap_pos_var, self._recap_pos_var,
                           self._recap_vel_var, self._recap_vel_var])
        self._initialized = True
        self._stable = True
        self.noise_adapter.reset()
        self._occlusion_z = None
        self._occlusion_t = 0

    # ------------------------------------------------------------------
    #  Query
    # ------------------------------------------------------------------
    def get_state(self) -> TrackingState:
        """Return the current tracking state without performing any filtering.

        Returns:
            TrackingState with the current position, velocity, and covariance.

        Raises:
            RuntimeError: If the filter has not been initialised.
        """
        self._require_initialized()
        position = self.state_model.get_position(self._x)
        velocity = self.state_model.get_velocity(self._x)
        return TrackingState(
            position=position,
            velocity=velocity,
            covariance=self._P.copy(),
        )

    @property
    def is_stable(self) -> bool:
        """Check whether the current covariance is well-conditioned.

        Returns:
            True if the filter is numerically stable.
        """
        return self._stable

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------
    def _require_initialized(self) -> None:
        """Raise RuntimeError if the filter has not been initialised."""
        if not self._initialized or self._x is None or self._P is None:
            raise RuntimeError(
                "AdaptiveKalmanFilter is not initialized. "
                "Call initialize(cx, cy) first."
            )

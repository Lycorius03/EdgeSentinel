"""
Tests for tracking module — Kalman filter core, noise adapter, adaptive Kalman.
"""
import numpy as np
import pytest
from udcat.tracking.state_model import StateModel
from udcat.tracking.kalman_core import KalmanCore
from udcat.tracking.noise_adapter import NoiseAdapter
from udcat.tracking.adaptive_kalman import AdaptiveKalmanFilter


class TestStateModel:
    def setup_method(self):
        self.sm = StateModel()

    def test_initial_state(self):
        x0, P0 = self.sm.create_initial_state(160, 120)
        assert x0.shape == (4,)
        assert x0[0] == 160 and x0[1] == 120
        assert np.all(np.diag(P0) == [100, 100, 10, 10])

    def test_transition_matrix(self):
        F = self.sm.state_transition_matrix(1.0)
        assert F.shape == (4, 4)
        assert F[0, 2] == 1.0  # vx contributes to cx

    def test_measurement_matrix(self):
        H = self.sm.measurement_matrix()
        assert H.shape == (2, 4)
        assert H[0, 0] == 1 and H[1, 1] == 1

    def test_position_velocity(self):
        x = np.array([160, 120, 5, -3], dtype=np.float64)
        assert self.sm.get_position(x) == (160.0, 120.0)
        assert self.sm.get_velocity(x) == (5.0, -3.0)


class TestKalmanCore:
    def setup_method(self):
        self.kc = KalmanCore(4, 2)

    def test_predict_update_cycle(self):
        x0 = np.array([160, 120, 0, 0], dtype=np.float64)
        P0 = np.diag([100.0, 100, 10, 10])
        F = StateModel().state_transition_matrix(1.0)
        Q = np.diag([0.1, 0.1, 0.5, 0.5])
        H = StateModel().measurement_matrix()
        R = np.diag([5.0, 5.0])

        x_pred, P_pred = self.kc.predict(x0, P0, F, Q)
        assert x_pred.shape == (4,)
        assert P_pred.shape == (4, 4)

        z = np.array([162.0, 118.0])
        x_upd, P_upd, nis, kg_norm = self.kc.update(x_pred, P_pred, z, H, R)
        assert x_upd.shape == (4,)
        assert nis >= 0
        assert self.kc.check_numerical_stability(P_upd)

    def test_numerical_stability_check(self):
        good_P = np.diag([1.0, 1, 0.1, 0.1])
        assert self.kc.check_numerical_stability(good_P)

        bad_P = np.zeros((4, 4))
        assert not self.kc.check_numerical_stability(bad_P)


class TestNoiseAdapter:
    def test_adapt_float(self):
        na = NoiseAdapter(R_base=5.0, k_R=1.0)
        R = na.adapt(5.0, 0.3, 1.0)
        assert R.shape == (2, 2)
        assert np.diag(R)[0] == 5.0 * (1 + 0.3)  # 6.5

    def test_adapt_array(self):
        na = NoiseAdapter(R_base=np.diag([3.0, 3.0]), k_R=2.0)
        R = na.adapt(na.R_base, 0.5, 2.0)
        assert R.shape == (2, 2)
        assert np.diag(R)[0] == 3.0 * (1 + 2.0 * 0.5)  # 6.0

    def test_update_and_reset(self):
        na = NoiseAdapter(R_base=5.0)
        na.update(0.5)
        assert np.diag(na.get_current_R())[0] == 7.5
        na.reset()
        assert np.diag(na.get_current_R())[0] == 5.0


class TestAdaptiveKalmanFilter:
    def setup_method(self):
        config = {"tracking": {
            "adaptive_noise": True, "k_R": 1.0, "R_base": 5.0,
            "Q_diag": [0.1, 0.1, 0.5, 0.5],
            "P_initial_diag": [100.0, 100.0, 10.0, 10.0],
        }}
        self.akf = AdaptiveKalmanFilter(config)

    def test_initialize_and_update(self):
        self.akf.initialize(160, 120)
        state = self.akf.update(162, 118, 0.3)
        assert state.position[0] != 160  # should be filtered
        assert self.akf.is_stable

    def test_motion_prediction(self):
        """With velocity, prediction should move the state."""
        self.akf.initialize(160, 120)
        # Multiple updates to build velocity
        for cx in [162, 164, 166]:
            self.akf.update(cx, 120, 0.1)
        cx_pred, cy_pred = self.akf.predict(dt=1.0)
        assert cx_pred > 160  # should predict forward motion

    def test_high_uncertainty_reduces_trust(self):
        """High uncertainty should increase R, making filter trust prediction more."""
        self.akf.initialize(160, 120)
        s1 = self.akf.update(180, 120, 0.1)   # low uncertainty, big jump
        self.akf.initialize(160, 120)           # reset
        s2 = self.akf.update(180, 120, 0.9)   # high uncertainty, big jump
        # High uncertainty: filter trusts measurement less → filtered position closer to prediction
        assert abs(s2.position[0] - 160) < abs(s1.position[0] - 160)


class TestORURecapture:
    # ORU 回溯修正（optimization-proposal Step 4）
    def setup_method(self):
        self.akf = AdaptiveKalmanFilter({"tracking": {"R_base": 5.0, "k_R": 1.0}})

    def test_recapture_implied_velocity(self):
        # 遮挡前 (160,120)@t=0 → 5 秒后重捕获 (200,130)@t=5000 → 隐含速度 (8, 2) px/s
        self.akf.initialize(160, 120)
        self.akf.begin_occlusion(160, 120, 0)
        self.akf.recapture_correction(200, 130, 5000)
        state = self.akf.get_state()
        assert state.position == (200.0, 130.0)
        assert abs(state.velocity[0] - 8.0) < 1e-6
        assert abs(state.velocity[1] - 2.0) < 1e-6

    def test_recapture_without_occlusion_falls_back(self):
        # 无遮挡记录时退化：位置=新观测，速度=0（等价 initialize）
        self.akf.initialize(160, 120)
        self.akf.recapture_correction(200, 130, 1000)
        state = self.akf.get_state()
        assert state.position == (200.0, 130.0)
        assert state.velocity == (0.0, 0.0)

    def test_recapture_one_shot(self):
        # 一次性：第二次调用不再使用旧遮挡记录
        self.akf.initialize(160, 120)
        self.akf.begin_occlusion(160, 120, 0)
        self.akf.recapture_correction(200, 130, 5000)
        self.akf.recapture_correction(205, 135, 6000)
        state = self.akf.get_state()
        assert state.velocity == (0.0, 0.0)


class TestOcclusionExtrapolation:
    # A4 遮挡期外推发散控制（优化方案 V2）：速度阻尼 + Q 通胀 + P 上限
    def setup_method(self):
        self.akf = AdaptiveKalmanFilter({"tracking": {
            "R_base": 5.0, "k_R": 1.0,
            "occl_damp_factor": 0.5,
            "occl_q_inflate": 2.0,
            "occl_p_cap": 400.0,
        }})

    def test_predict_occluded_damps_velocity(self):
        # 遮挡 2 帧：速度按 damp^2 = 0.25 衰减
        self.akf.initialize(160, 120)
        self.akf._x[2] = 10.0
        self.akf._x[3] = -8.0
        self.akf.predict_occluded(dt=1.0, occluded_frames=2)
        vx, vy = self.akf.get_state().velocity
        assert abs(vx - 10.0 * 0.25) < 1e-9
        assert abs(vy - (-8.0) * 0.25) < 1e-9

    def test_predict_occluded_advances_by_damped_velocity(self):
        # 位置按阻尼后的速度外推：cx += vx*damp*dt
        self.akf.initialize(160, 120)
        self.akf._x[2] = 10.0
        self.akf._x[3] = 0.0
        cx, cy = self.akf.predict_occluded(dt=1.0, occluded_frames=1)
        assert abs(cx - 165.0) < 1e-9
        assert abs(cy - 120.0) < 1e-9

    def test_predict_occluded_inflates_q(self):
        # Q 通胀：同初始状态下遮挡外推的协方差增长快于普通 predict
        self.akf.initialize(160, 120)
        self.akf.predict_occluded(dt=1.0, occluded_frames=1)
        P_occl = self.akf.get_state().covariance
        self.akf.initialize(160, 120)
        self.akf.predict(dt=1.0)
        P_norm = self.akf.get_state().covariance
        assert P_occl[0, 0] > P_norm[0, 0]
        assert P_occl[2, 2] > P_norm[2, 2]

    def test_predict_occluded_caps_position_var(self):
        # P 上限：长时间遮挡后位置方差不超 occl_p_cap
        self.akf.initialize(160, 120)
        for _ in range(50):
            self.akf.predict_occluded(dt=1.0, occluded_frames=1)
        P = self.akf.get_state().covariance
        assert P[0, 0] <= 400.0 + 1e-9
        assert P[1, 1] <= 400.0 + 1e-9

    def test_predict_occluded_not_initialized_raises(self):
        # 未初始化调用应抛错
        with pytest.raises(RuntimeError):
            self.akf.predict_occluded()

    def test_predict_occluded_zero_frames_no_damp(self):
        # occluded_frames=0：damp^0=1，速度不变，但仍做一次外推
        self.akf.initialize(160, 120)
        self.akf._x[2] = 10.0
        self.akf._x[3] = -8.0
        self.akf.predict_occluded(dt=1.0, occluded_frames=0)
        vx, vy = self.akf.get_state().velocity
        assert abs(vx - 10.0) < 1e-9
        assert abs(vy - (-8.0)) < 1e-9

    def test_predict_occluded_below_cap_not_clipped(self):
        # P 本就低于上限 → 不触发裁剪（值不变）
        self.akf.initialize(160, 120)
        self.akf.predict_occluded(dt=1.0, occluded_frames=1)
        P = self.akf.get_state().covariance
        assert P[0, 0] < 400.0

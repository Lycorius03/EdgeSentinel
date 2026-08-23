"""
Tests for firmware.mini_pipeline — numpy-free embedded pipeline sync (V2 A3/A4).
"""
from firmware.openmv.mini_pipeline import MiniKF, MiniRules, fuse


class TestMiniKFOcclusion:
    # V2 A4: 遮挡期外推发散控制（无 numpy 版，与 PC 端 predict_occluded 语义一致）
    def setup_method(self):
        self.kf = MiniKF(r_base=8.0, k_r=2.0, q_acc=0.5,
                         occl_damp_factor=0.5, occl_q_inflate=2.0, occl_p_cap=400.0)

    def test_predict_occluded_damps_velocity(self):
        # 遮挡 2 帧：速度按 damp^2 = 0.25 衰减
        self.kf.reset(160.0, 120.0)
        self.kf.x[2] = 10.0
        self.kf.x[3] = -8.0
        self.kf.predict_occluded(occluded_frames=2)
        assert abs(self.kf.x[2] - 10.0 * 0.25) < 1e-9
        assert abs(self.kf.x[3] - (-8.0) * 0.25) < 1e-9

    def test_predict_occluded_advances_position(self):
        # 位置按阻尼后的速度外推：cx += vx*damp*dt
        self.kf.reset(160.0, 120.0)
        self.kf.x[2] = 10.0
        self.kf.x[3] = 0.0
        out = self.kf.predict_occluded(occluded_frames=1)
        assert abs(out["cx"] - 165.0) < 1e-9
        assert abs(out["cy"] - 120.0) < 1e-9

    def test_predict_occluded_caps_position_var(self):
        # P 上限：长时间遮挡后位置方差不超 occl_p_cap
        self.kf.reset(160.0, 120.0)
        for _ in range(50):
            self.kf.predict_occluded(occluded_frames=1)
        assert self.kf.P[0] <= 400.0 + 1e-9
        assert self.kf.P[1] <= 400.0 + 1e-9

    def test_predict_occluded_returns_gating_fields(self):
        # 遮挡帧输出应包含门控所需字段（nis 超出门限 → 不可门控）
        self.kf.reset(160.0, 120.0)
        out = self.kf.predict_occluded(occluded_frames=1)
        assert out["nis"] > 5.991
        assert "cx" in out and "cy" in out


class TestMiniRulesColor:
    # V2 A3: IsOriginalTrack 颜色一致性（无 numpy 版，与 PC 端 is_original_track 语义一致）
    def setup_method(self):
        self.rules = MiniRules(j_max=60.0, w_max=5, eps_reacq=20.0,
                               r6_n=3, eps_size=30.0, eps_color=0.2)

    def test_color_match_accepts(self):
        # 尺寸 + 门控 + 颜色都满足 = 原目标
        out = self.rules.evaluate(5.0, 0, 1.0, 150, 140, 0,
                                  color_score=0.8, ref_color=0.9)
        assert out["is_original"] is True

    def test_color_mismatch_rejects(self):
        # 颜色超差 → 非原目标（多球场景区分）
        out = self.rules.evaluate(5.0, 0, 1.0, 150, 140, 0,
                                  color_score=0.5, ref_color=0.9)
        assert out["is_original"] is False

    def test_color_absent_backward_compat(self):
        # 未提供颜色分数 → 颜色判据缺席（行为不变）
        out = self.rules.evaluate(5.0, 0, 1.0, 150, 140, 0)
        assert out["is_original"] is True


class TestMiniFuseParity:
    # V2: fuse() 归一化参数化 + R4 硬否决（与 PC 端 fusion.FusionJudge 对齐）

    def test_fuse_r4_hard_violation(self):
        # R4 严重偏离（< -eps_reacq）→ 硬否决 (0.0, HARD)
        conf, code = fuse(0.9, 10.0, 5.0, -50.0, 0.5, eps_reacq=20.0)
        assert code == 3
        assert conf == 0.0

    def test_fuse_custom_windows_normalize(self):
        # 自定义 w_max/eps_reacq 时归一化使用传入值（不再硬编码 5/20）
        # n_R3 = 8/10 = 0.8；n_R4 = 15/30 = 0.5；rho_R5 = 0.2
        # alpha=0 → conf = (min(0.8,0.5,0.2)+1)/2 = 0.6
        conf, code = fuse(0.5, 10.0, 8.0, 15.0, 0.2,
                          alpha=0.0, w_max=10.0, eps_reacq=30.0)
        assert conf == 0.6

    def test_fuse_calibrated_defaults(self):
        # 不传 w_max/eps_reacq → 校准默认 20/90（2026-08-23 静止遮挡口径重标定）
        conf, code = fuse(0.5, 10.0, 3.0, 10.0, 0.2, alpha=0.0)
        # n_R3 = 3/20 = 0.15；n_R4 = 10/90 ≈ 0.111 → sym = 0.111 → conf ≈ 0.556
        assert abs(conf - 0.5556) < 1e-3


class TestMiniKF_CA:
    # CA-KF（二阶）无 numpy 实现的稳定性与跟踪验证（2026-08-22）。
    # 说明：修复 F·P·F^T / 协方差解包 bug 后，1312 帧真机滚动球数据上 CA gate
    # 通过率 0.767 vs CV 0.757、中位创新 2.02 vs 8.65 px——CA 不劣且主要指标更优
    # （早前「CA 0.60 < CV 0.726」为修复前旧数据，已更正）。此处验证数值稳定 +
    # 平滑轨迹跟踪正常。

    def test_ca_tracks_smooth_constant_velocity(self):
        from firmware.openmv.mini_pipeline import MiniKF_CA
        kf = MiniKF_CA(r_base=32.0, q_acc=1.0)
        # 匀速直线运动：每帧 +5px
        errs = []
        cx = 160.0
        for i in range(100):
            cx += 5.0
            out = kf.update(cx, 120.0, u_t=0.1)
            errs.append(abs(out["cx"] - cx))
        assert max(errs) < 2.0          # 平滑匀速下收敛
        assert kf.Px[0] < 100.0         # 协方差收敛
        assert out["nis"] < 5.991       # 平滑段门内

    def test_ca_predict_occluded_damps_and_advances(self):
        from firmware.openmv.mini_pipeline import MiniKF_CA
        kf = MiniKF_CA()
        kf.sx = [100.0, 10.0, 1.0]
        out = kf.predict_occluded(occluded_frames=1)
        assert out["cx"] > 100.0        # 位置前推
        assert out["nis"] > 5.991       # 遮挡帧置超门限

    def test_ca_numerical_stability_over_long_run(self):
        from firmware.openmv.mini_pipeline import MiniKF_CA
        kf = MiniKF_CA(r_base=32.0, q_acc=1.0)
        cx, cy = 160.0, 120.0
        for i in range(500):
            cx += (i % 20) - 9          # 来回摆动（含机动）
            cy += (i % 11) - 5
            out = kf.update(cx, cy, u_t=0.5)
            assert out["cx"] == out["cx"]  # 无 NaN
            assert kf.Px[0] < 1e4        # 协方差不爆

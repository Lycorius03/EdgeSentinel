"""
V2 全链路集成测试：遮挡 → R6 确认丢失 → REACQ → R7 重捕获 / 窗口耗尽。
Wiring: firmware.mini_pipeline(MiniKF/MiniRules/fuse) + decision.fsm.FSMManager，
验证"规则引擎驱动状态机"叙事在运行时管线上成立（A4 外推受控、A3 颜色一致性、B1 接线）。
"""
from udcat.core.types import FSMState
from udcat.decision.fsm import FSMManager
from firmware.openmv.mini_pipeline import MiniKF, MiniRules, fuse, CHI2_95_2DOF


def _make_pipeline():
    kf = MiniKF(r_base=8.0, k_r=2.0, q_acc=0.5,
                occl_damp_factor=0.9, occl_q_inflate=1.5, occl_p_cap=400.0)
    rules = MiniRules(j_max=60.0, w_max=5, eps_reacq=20.0,
                      r6_n=3, eps_size=30.0, eps_color=0.2)
    fsm = FSMManager({"decision": {"conf_threshold_low": 0.3, "conf_threshold_mid": 0.6}})
    return kf, rules, fsm


def test_occlusion_reacquire_cycle():
    # 正常跟踪 → 遮挡（R6 确认）→ REACQ → 重捕获（IsOriginalTrack 满足）→ 恢复 TRACKING
    kf, rules, fsm = _make_pipeline()
    kf.reset(160.0, 120.0)
    no_gate = 0
    reacq_frames = 0
    size_pred = 500.0
    prev_cx = 160.0

    # --- 阶段1: 正常跟踪 4 帧 → FSM TRACKING ---
    for cx in (162, 164, 166, 168):
        out = kf.update(float(cx), 120.0, 0.1)
        ro = rules.evaluate(abs(out["cx"] - prev_cx), no_gate, out["nis"],
                            500.0, size_pred, reacq_frames)
        conf, _ = fuse(0.9, ro["rho_R1"], ro["rho_R3"], ro["rho_R4"], ro["rho_R5"],
                       color_match=0.9, shape_score=0.8)
        fsm.update(conf)
        prev_cx = out["cx"]
    assert fsm.current_state == FSMState.TRACKING

    # --- 阶段2: 遮挡 5 帧 → R6 确认丢失 → FSM REACQ（A4 外推受控）---
    for _ in range(5):
        out = kf.predict_occluded(occluded_frames=no_gate + 1)
        no_gate += 1
        if no_gate >= 3:
            reacq_frames += 1
        ro = rules.evaluate(0.0, no_gate, out["nis"], 0.0, size_pred, reacq_frames)
        conf, _ = fuse(0.0, ro["rho_R1"], ro["rho_R3"], ro["rho_R4"], ro["rho_R5"])
        fsm.update(conf, r6_confirmed_lost=no_gate >= 3)
    assert fsm.current_state == FSMState.TARGET_REACQUIRE
    assert kf.P[0] <= 400.0 + 1e-9   # A4: 位置方差封顶

    # --- 阶段3: 重捕获（位置=外推预测 + 尺寸/颜色一致）→ 恢复 TRACKING ---
    reacq_cx, reacq_cy = kf.x[0], kf.x[1]
    for _ in range(2):   # 离开 REACQ 需 2 帧高置信
        out = kf.update(reacq_cx, reacq_cy, 0.1)
        gated = out["nis"] <= CHI2_95_2DOF
        assert gated
        ro = rules.evaluate(abs(out["cx"] - prev_cx), no_gate, out["nis"],
                            500.0, size_pred, reacq_frames,
                            color_score=0.9, ref_color=0.9)
        assert ro["is_original"] is True   # A3: 颜色一致性参与 IsOriginalTrack
        conf, _ = fuse(0.9, ro["rho_R1"], ro["rho_R3"], ro["rho_R4"], ro["rho_R5"],
                       color_match=0.9, shape_score=0.8)
        fsm.update(conf)
        no_gate = 0
        prev_cx = out["cx"]
    assert fsm.current_state == FSMState.TRACKING


def test_occlusion_r7_window_exhaustion():
    # 长时间遮挡：R6 确认 → REACQ → R7 窗口耗尽（reacq_frames ≥ W_max）→ LOST
    kf, rules, fsm = _make_pipeline()
    kf.reset(160.0, 120.0)
    no_gate = 0
    reacq_frames = 0
    size_pred = 500.0

    # 进入 TRACKING
    out = kf.update(162.0, 120.0, 0.1)
    ro = rules.evaluate(2.0, 0, out["nis"], 500.0, size_pred, 0)
    conf, _ = fuse(0.9, ro["rho_R1"], ro["rho_R3"], ro["rho_R4"], ro["rho_R5"],
                   color_match=0.9, shape_score=0.8)
    fsm.update(conf)
    assert fsm.current_state == FSMState.TRACKING

    # 7 帧遮挡：R6 第 3 帧确认，R7 在 reacq_frames≥5 时耗尽
    for _ in range(7):
        out = kf.predict_occluded(occluded_frames=no_gate + 1)
        no_gate += 1
        if no_gate >= 3:
            reacq_frames += 1
        ro = rules.evaluate(0.0, no_gate, out["nis"], 0.0, size_pred, reacq_frames)
        conf, _ = fuse(0.0, ro["rho_R1"], ro["rho_R3"], ro["rho_R4"], ro["rho_R5"])
        r6_confirmed = no_gate >= 3
        r7_exhausted = reacq_frames >= rules.w_max
        fsm.update(conf, r6_confirmed_lost=r6_confirmed,
                   r7_window_exhausted=r7_exhausted)
    assert fsm.current_state == FSMState.LOST
    assert kf.P[0] <= 400.0 + 1e-9   # A4: 长时间遮挡位置方差仍封顶

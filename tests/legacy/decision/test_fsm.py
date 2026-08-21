"""
Tests for decision.fsm — FSM state machine incl. R6/R7 rule injection (V2 B1).
"""
import pytest

from udcat.core.types import FSMState
from udcat.decision.fsm import FSMManager


def _make_fsm():
    return FSMManager({"decision": {"conf_threshold_low": 0.3, "conf_threshold_mid": 0.6}})


class TestFSMBasics:
    def setup_method(self):
        self.fsm = _make_fsm()

    def test_init_to_tracking(self):
        # 高置信度从 INIT 进入 TRACKING
        self.fsm.update(0.9)
        assert self.fsm.current_state == FSMState.TRACKING

    def test_low_conf_enters_reacq_after_hysteresis(self):
        # 连续 3 帧低置信度才进入 TARGET_REACQUIRE（迟滞）
        self.fsm.update(0.9)
        for _ in range(2):
            self.fsm.update(0.1)
        assert self.fsm.current_state == FSMState.TRACKING
        self.fsm.update(0.1)
        assert self.fsm.current_state == FSMState.TARGET_REACQUIRE

    def test_should_suppress_output_in_lost(self):
        # LOST 状态抑制电机输出
        self.fsm.update(0.9)
        for _ in range(3):
            self.fsm.update(0.1)
        # TARGET_REACQUIRE + TIMEOUT → LOST
        self.fsm.update(0.1, r7_window_exhausted=True)
        assert self.fsm.current_state == FSMState.LOST
        assert not self.fsm.should_output()


class TestR6R7Injection:
    # V2 B1: 规则引擎 R6（持续丢失）/ R7（重捕获窗口耗尽）注入 FSM 事件
    def setup_method(self):
        self.fsm = _make_fsm()
        self.fsm.update(0.9)  # INIT → TRACKING

    def test_r6_confirmed_forces_reacq(self):
        # 即使置信度高，R6 确认丢失也强制走 REACQ 路径（3 帧迟滞）
        for _ in range(3):
            self.fsm.update(0.9, r6_confirmed_lost=True)
        assert self.fsm.current_state == FSMState.TARGET_REACQUIRE

    def test_r7_exhausted_forces_lost(self):
        # 重捕获窗口耗尽（R7）→ TIMEOUT → LOST，触发 RE-INIT
        for _ in range(3):
            self.fsm.update(0.1)
        assert self.fsm.current_state == FSMState.TARGET_REACQUIRE
        self.fsm.update(0.1, r7_window_exhausted=True)
        assert self.fsm.current_state == FSMState.LOST

    def test_r7_overrides_r6(self):
        # 同帧 R6 与 R7 同时满足：R7 语义更晚，优先 → LOST
        for _ in range(3):
            self.fsm.update(0.1)
        assert self.fsm.current_state == FSMState.TARGET_REACQUIRE
        self.fsm.update(0.1, r6_confirmed_lost=True, r7_window_exhausted=True)
        assert self.fsm.current_state == FSMState.LOST

    def test_single_r6_frame_no_transition(self):
        # 单帧 R6 标志不越过迟滞（防抖：对应 R6 连续 N 帧才确认丢失）
        self.fsm.update(0.9, r6_confirmed_lost=True)
        assert self.fsm.current_state == FSMState.TRACKING

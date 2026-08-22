"""Unit tests for the public UDCAT contracts."""

import numpy as np

from udcat.core.types import UARTFrame
from udcat.output.frame_encoder import FrameEncoder as PublicFrameEncoder
from udcat import FrameEncoder, KalmanTracker, UARTProtocol
from udcat.core.config import load_config
from udcat.decision import TrackMode, TrackStateMachine
from udcat.tracking import mahalanobis_distance


def test_uart_contract_remains_seven_bytes() -> None:
    frame = UARTProtocol.pack_frame(999, True, 70000)
    encoded = FrameEncoder().encode(frame)
    assert len(encoded) == 7
    assert FrameEncoder().decode(encoded) == frame
    assert FrameEncoder().encode(frame) == PublicFrameEncoder().encode(
        UARTFrame(frame.cx_offset, frame.detected, frame.area)
    )


def test_kalman_tracker_updates_and_gating_handles_nonfinite_values() -> None:
    tracker = KalmanTracker()
    tracker.initialize((10, 10), area=100)
    estimate = tracker.update((12, 10), area=105, uncertainty=0.2)
    assert estimate.center[0] > 10
    assert mahalanobis_distance(np.array([np.nan, 0]), np.eye(2)) == float("inf")


def test_state_machine_has_explicit_lost_hysteresis() -> None:
    machine = TrackStateMachine(lost_after=3)
    assert machine.update(0.9, True, 0) is TrackMode.TRACK
    assert machine.update(0.1, False, 1) is TrackMode.REACQUIRE
    assert machine.update(0.1, False, 3) is TrackMode.LOST


def test_config_loader_reads_project_thresholds() -> None:
    config = load_config("configs/thresholds.yaml")
    assert config["tracking"]["tau_g"] == 15.0  # 2026-08-22 真机标定（恒速模型机动 NIS p95≈15）

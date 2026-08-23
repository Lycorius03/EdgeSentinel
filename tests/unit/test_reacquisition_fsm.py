"""Tests for the hardened progressive-reacquisition FSM (plan sections 2/3).

Covers the reachable LOST state, the multi-frame CONFIRMING confirmation stage,
and the recovery down-ramp hysteresis so a reacquired target does not snap back
to the cheapest search level.
"""

import numpy as np

from udcat import (
    Candidate,
    ComputeAction,
    ComputeActionSelector,
    MultiCandidateAssociator,
    PipelineConfig,
    ProgressiveReacquisition,
    ReacquisitionStage,
    TrackEstimate,
    UDCATPipeline,
)


def _selector() -> ComputeActionSelector:
    return ComputeActionSelector(
        {ComputeAction.LOCAL: 1.0, ComputeAction.EXPANDED: 3.0},
        {ComputeAction.LOCAL: [0.1] * 5, ComputeAction.EXPANDED: [0.1, 0.2, 0.4, 0.6, 0.8]},
    )


def test_lost_stage_is_reachable() -> None:
    controller = ProgressiveReacquisition({"lost_after": 30})
    assert controller.stage(0) is ReacquisitionStage.TRACK
    assert controller.stage(16) is ReacquisitionStage.GLOBAL
    assert controller.stage(30) is ReacquisitionStage.LOST
    assert controller.stage(100) is ReacquisitionStage.LOST


def test_confirm_recovery_requires_consecutive_frames() -> None:
    controller = ProgressiveReacquisition({"confirm_frames": 3, "confirm_threshold": 0.5})
    assert not controller.confirm_recovery(0.9, 2.0, 5.991)
    assert not controller.confirm_recovery(0.9, 2.0, 5.991)
    assert controller.confirm_recovery(0.9, 2.0, 5.991)  # third consecutive pass
    # An interrupting weak frame resets the counter.
    assert not controller.confirm_recovery(0.9, 2.0, 5.991)
    assert not controller.confirm_recovery(0.2, 2.0, 5.991)  # weak identity resets
    assert not controller.confirm_recovery(0.9, 99.0, 5.991)  # gated-out resets


def test_confirm_recovery_reset() -> None:
    controller = ProgressiveReacquisition({"confirm_frames": 2})
    assert not controller.confirm_recovery(0.9, 2.0, 5.991)
    controller.reset_recovery()
    assert not controller.confirm_recovery(0.9, 2.0, 5.991)  # count restarted from zero


def test_recovery_ramp_downshifts_gradually() -> None:
    controller = ProgressiveReacquisition()
    assert controller.ramp(ReacquisitionStage.GLOBAL) is ReacquisitionStage.REGIONAL
    assert controller.ramp(ReacquisitionStage.REGIONAL) is ReacquisitionStage.LOCAL
    assert controller.ramp(ReacquisitionStage.LOCAL) is ReacquisitionStage.TRACK
    assert controller.ramp(ReacquisitionStage.TRACK) is ReacquisitionStage.TRACK


def test_pipeline_confirms_and_downramps_after_recovery() -> None:
    pipeline = UDCATPipeline(
        _selector(),
        MultiCandidateAssociator(),
        ProgressiveReacquisition({"confirm_frames": 3, "confirm_threshold": 0.5}),
        PipelineConfig(budget_ms=20.0),
    )
    lost = TrackEstimate((0.0, 0.0), (0.0, 0.0), np.diag([32.0, 32.0]), 100.0, 0.2, lost_frames=5)
    recovered = TrackEstimate((0.0, 0.0), (0.0, 0.0), np.diag([32.0, 32.0]), 100.0, 0.2, lost_frames=0)
    good = Candidate((10.0, 10.0), 100.0, 0.8, 0.9, signature=0.8, quality=0.9)
    # Three consecutive reacquisition frames confirm recovery.
    for _ in range(3):
        assert pipeline.step(lost, [good]).association.candidate is not None
    # Once tracking resumes, the search stage down-ramps instead of snapping to TRACK.
    decision = pipeline.step(recovered, [good])
    assert decision.search_window.stage is ReacquisitionStage.REGIONAL


def test_ramp_completes_to_track_then_releases() -> None:
    controller = ProgressiveReacquisition()
    stage = ReacquisitionStage.GLOBAL
    sequence = []
    for _ in range(6):
        stage = controller.ramp(stage)
        sequence.append(stage)
    assert sequence == [
        ReacquisitionStage.REGIONAL,
        ReacquisitionStage.LOCAL,
        ReacquisitionStage.TRACK,
        ReacquisitionStage.TRACK,
        ReacquisitionStage.TRACK,
        ReacquisitionStage.TRACK,
    ]

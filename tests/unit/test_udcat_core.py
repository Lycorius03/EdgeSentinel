"""Tests for the public UDCAT core package."""

import numpy as np

from udcat import (
    Candidate,
    ComputeAction,
    ComputeActionSelector,
    MultiCandidateAssociator,
    ProgressiveReacquisition,
    ReacquisitionStage,
    Uncertainty,
)


def test_compute_selector_respects_budget_and_optimizes_value() -> None:
    selector = ComputeActionSelector(
        costs_ms={ComputeAction.LOCAL: 1, ComputeAction.EXPANDED: 3, ComputeAction.GLOBAL: 15},
        reductions={
            ComputeAction.LOCAL: [0.1] * 5,
            ComputeAction.EXPANDED: [0.1, 0.2, 0.4, 0.6, 0.8],
            ComputeAction.GLOBAL: [0.1] * 5,
        },
    )
    decision = selector.select(Uncertainty(0.9, 0.8, 0.8, 0.7), budget_ms=4)
    assert decision.action is ComputeAction.EXPANDED
    assert decision.cost_ms <= 4


def test_association_gates_outlier_and_selects_motion_consistent_candidate() -> None:
    associator = MultiCandidateAssociator()
    result = associator.associate(
        predicted_center=(10, 10),
        position_covariance=np.eye(2),
        predicted_area=100,
        candidates=[Candidate((10.2, 10.1), 102, 0.8, 0.9), Candidate((100, 100), 100, 1, 1)],
        uncertainty=0.2,
    )
    assert result.candidate is not None
    assert result.candidate.center == (10.2, 10.1)
    assert result.nis is not None and result.nis <= associator.gate_threshold


def test_progressive_reacquisition_expands_and_caps_window() -> None:
    controller = ProgressiveReacquisition({"max_radius": 50})
    assert controller.stage(0) is ReacquisitionStage.TRACK
    assert controller.stage(4) is ReacquisitionStage.LOCAL
    assert controller.stage(16) is ReacquisitionStage.GLOBAL
    window = controller.window((10, 10), covariance=400, speed=20, lost_frames=20)
    assert window.radius == 50
    assert controller.accept(0.8, 2.0, 5.991)
    assert not controller.accept(0.2, 2.0, 5.991)

"""Tests for the public UDCAT core package."""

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
    Uncertainty,
)


def _selector() -> ComputeActionSelector:
    actions = list(ComputeAction)
    return ComputeActionSelector(
        {action: index + 1 for index, action in enumerate(actions)},
        {action: [0.1, 0.2, 0.3, 0.4, 0.5] for action in actions},
    )


def _runner_selector(adaptive: bool):
    """Import the experiment runner's calibrated selector table."""
    from experiments.runner import _selector as runner_selector
    return runner_selector(adaptive)


CAPS = {"local": 15.0, "expanded": 30.0, "enhanced": 60.0, "global": 120.0}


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


def test_reacquisition_relaxes_association_gate_as_search_grows() -> None:
    """A far candidate rejected while tracking is accepted once the search window grows."""
    pipeline = UDCATPipeline(_selector(), MultiCandidateAssociator(), ProgressiveReacquisition(),
                             PipelineConfig(budget_ms=20))
    far = Candidate((20.0, 20.0), 100, 0.9, 0.8)
    # Normal tracking: NIS of the far candidate exceeds the tight 5.991 gate.
    tracking = TrackEstimate((0.0, 0.0), (0.0, 0.0), np.diag([12.0, 12.0]), 100.0, 0.2, lost_frames=0)
    decision_tracking = pipeline.step(tracking, [far])
    assert decision_tracking.association.candidate is None
    # After 5 lost frames the reacquisition search grows and the gate relaxes.
    lost = TrackEstimate((0.0, 0.0), (0.0, 0.0), np.diag([32.0, 32.0]), 100.0, 0.2, lost_frames=5)
    decision_lost = pipeline.step(lost, [far])
    assert decision_lost.association.candidate is not None


def test_runner_selector_budget_selects_progressive_actions() -> None:
    """The calibrated table makes each budget level unlock one more action."""
    selector = _runner_selector(adaptive=True)
    uncertainty = Uncertainty(0.9, 0.8, 0.8, 0.7)
    assert selector.select(uncertainty, 5.0).action is ComputeAction.LOCAL
    assert selector.select(uncertainty, 10.0).action is ComputeAction.EXPANDED
    assert selector.select(uncertainty, 15.0).action is ComputeAction.ENHANCED
    assert selector.select(uncertainty, 20.0).action is ComputeAction.GLOBAL
    # Non-adaptive mode is always LOCAL regardless of budget.
    fixed = _runner_selector(adaptive=False)
    assert fixed.select(uncertainty, 20.0).action is ComputeAction.LOCAL


def test_budget_caps_search_radius_via_action() -> None:
    """A tighter budget forces a smaller action, which caps the reacquisition search."""
    low = UDCATPipeline(_runner_selector(True), MultiCandidateAssociator(), ProgressiveReacquisition(),
                        PipelineConfig(budget_ms=5.0, action_radius_caps=CAPS))
    high = UDCATPipeline(_runner_selector(True), MultiCandidateAssociator(), ProgressiveReacquisition(),
                         PipelineConfig(budget_ms=20.0, action_radius_caps=CAPS))
    # High-uncertainty state: with the crossover table this lands in the bin
    # where EXPANDED (cost 6) is the argmax, so budget 5 is stuck at LOCAL.
    lost = TrackEstimate((0.0, 0.0), (0.0, 0.0), np.diag([32.0, 32.0]), 100.0, 0.9, lost_frames=20)
    far = Candidate((20.0, 20.0), 100, 0.9, 0.8)
    # Budget 5 -> LOCAL, search capped at 15 px, far target not recovered.
    decision_low = low.step(lost, [far])
    assert decision_low.search_window.radius <= 15.0
    assert decision_low.association.candidate is None
    # Budget 20 -> EXPANDED, search reaches 30 px and the far target recovers.
    decision_high = high.step(lost, [far])
    assert decision_high.search_window.radius > 15.0
    assert decision_high.association.candidate is not None


def test_selector_falls_back_to_cheapest_when_budget_below_all_costs() -> None:
    """A budget below every action cost falls back to the cheapest action."""
    selector = ComputeActionSelector(
        {ComputeAction.LOCAL: 5.0, ComputeAction.EXPANDED: 8.0},
        {ComputeAction.LOCAL: [0.1] * 5, ComputeAction.EXPANDED: [0.2] * 5},
    )
    decision = selector.select(Uncertainty(0.5, 0.5, 0.5, 0.5), budget_ms=2.0)
    assert decision.action is ComputeAction.LOCAL
    assert decision.cost_ms == 5.0


def test_association_identity_verification_rejects_signature_mismatch() -> None:
    """A near lookalike that wins on score is rejected once identity is verified."""
    associator = MultiCandidateAssociator()
    target = Candidate((10.0, 10.0), 90, 0.7, 0.7, signature=0.9)
    twin = Candidate((10.5, 10.5), 105, 0.95, 0.9, signature=0.1)
    plain = associator.associate((10, 10), np.eye(2), 100, [target, twin], 0.2)
    assert plain.candidate is twin
    verified = associator.associate((10, 10), np.eye(2), 100, [target, twin], 0.2,
                                    identity_ref=(0.9, 0.85), verify_identity=True)
    assert verified.candidate is target


def test_reacquisition_stages_differ_in_growth() -> None:
    """Adaptive ROI (covariance only) vs progressive reacquisition (lost-time bonus)."""
    roi = ProgressiveReacquisition({"velocity_gain": 0.0, "lost_gain": 0.0})
    progressive = ProgressiveReacquisition()
    w_roi = roi.window((0, 0), covariance=400, speed=20, lost_frames=10)
    w_prog = progressive.window((0, 0), covariance=400, speed=20, lost_frames=10)
    assert w_prog.radius > w_roi.radius

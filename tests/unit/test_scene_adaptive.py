"""Tests for scene-ambiguity uncertainty, the U_t trend, and the adaptive NIS gate.

Implements enhancement-plan section 4: U_t^scene = f(N_cand, A_ambiguity,
N_false), joint (U_t, dU_t) action selection, and the state-dependent gate
tau_t = tau_0 * f(U_t, dv_t, U_scene).
"""

import numpy as np

from udcat import (
    Candidate,
    ComputeAction,
    ComputeActionSelector,
    MultiCandidateAssociator,
    PipelineConfig,
    ProgressiveReacquisition,
    TrackEstimate,
    UDCATPipeline,
    Uncertainty,
)
from udcat.core.scene import scene_uncertainty
from udcat.tracking.adaptive_gate import adaptive_gate


def test_uncertainty_accepts_five_components_and_five_weights() -> None:
    uncertainty = Uncertainty(0.5, 0.3, 0.2, 0.1, scene=0.8)
    total = uncertainty.total([0.2, 0.2, 0.2, 0.2, 0.2])
    assert abs(total - 0.38) < 1e-9


def test_uncertainty_four_weights_ignore_scene_for_backward_compat() -> None:
    uncertainty = Uncertainty(0.5, 0.3, 0.2, 0.1, scene=0.8)
    total = uncertainty.total([0.25, 0.25, 0.25, 0.25])
    assert abs(total - 0.275) < 1e-9


def test_scene_uncertainty_scales_with_candidate_count() -> None:
    assert scene_uncertainty([]) == 0.0
    few = [Candidate((i, i), 100.0, 0.8, 0.9) for i in range(2)]
    many = [Candidate((i, i), 100.0, 0.8, 0.9) for i in range(10)]
    assert 0.0 < scene_uncertainty(few) < scene_uncertainty(many) <= 1.0


def test_scene_uncertainty_penalizes_low_quality_candidates() -> None:
    weak = [Candidate((i, i), 100.0, 0.8, 0.9, quality=0.1) for i in range(5)]
    strong = [Candidate((i, i), 100.0, 0.8, 0.9, quality=0.9) for i in range(5)]
    assert scene_uncertainty(weak) > scene_uncertainty(strong)


def test_adaptive_gate_relaxes_with_uncertainty_and_speed() -> None:
    base = 5.991
    assert adaptive_gate(base, 0.0, 0.0) == base
    assert adaptive_gate(base, 0.9, 0.0) > base
    assert adaptive_gate(base, 0.9, 30.0) > adaptive_gate(base, 0.9, 0.0)


def test_adaptive_gate_respects_scene_and_clips_to_tau_max() -> None:
    gate = adaptive_gate(5.991, 0.9, 50.0, scene=0.9, config={"tau_max": 15.0})
    assert 5.991 <= gate <= 15.0
    low = adaptive_gate(5.991, 0.2, 5.0, scene=0.0)
    high = adaptive_gate(5.991, 0.2, 5.0, scene=0.9)
    assert low < high <= 15.0


def test_selector_uses_uncertainty_trend() -> None:
    costs = {ComputeAction.LOCAL: 1.0, ComputeAction.EXPANDED: 3.0}
    reductions = {
        ComputeAction.LOCAL: [0.1, 0.1, 0.12, 0.12, 0.15],
        ComputeAction.EXPANDED: [0.1, 0.1, 0.10, 0.45, 0.6],
    }
    selector = ComputeActionSelector(costs, reductions)
    uncertainty = Uncertainty(0.5, 0.5, 0.5, 0.5, scene=0.5)
    rising = selector.select(uncertainty, 4.0, previous_total=0.2)
    falling = selector.select(uncertainty, 4.0, previous_total=0.8)
    assert rising.action is ComputeAction.EXPANDED
    assert falling.action is ComputeAction.LOCAL


def test_pipeline_scene_uncertainty_relaxes_association_gate() -> None:
    selector = ComputeActionSelector(
        {ComputeAction.LOCAL: 1.0, ComputeAction.EXPANDED: 3.0},
        {ComputeAction.LOCAL: [0.1] * 5, ComputeAction.EXPANDED: [0.1, 0.2, 0.4, 0.6, 0.8]},
    )
    pipeline = UDCATPipeline(
        selector,
        MultiCandidateAssociator(),
        ProgressiveReacquisition(),
        PipelineConfig(budget_ms=20.0),
    )
    # NIS of the target ~10.0 exceeds the tight 5.991 gate but fits a relaxed one.
    track = TrackEstimate((0.0, 0.0), (0.0, 0.0), np.diag([12.0, 12.0]), 100.0, 0.2, lost_frames=0)
    target = Candidate((10.0, 10.0), 100.0, 0.8, 0.9, width=10.0, height=10.0, quality=0.9)
    alone = pipeline.step(track, [target])
    assert alone.association.candidate is None
    distractors = [Candidate((i, i), 100.0, 0.8, 0.9, quality=0.1) for i in range(60, 68)]
    cluttered = pipeline.step(track, [target] + distractors)
    assert cluttered.association.candidate is target


def test_track_estimate_carries_velocity_delta() -> None:
    track = TrackEstimate((1.0, 2.0), (2.0, 0.0), np.eye(2), 100.0, 0.2)
    assert track.velocity_delta == 0.0
    track2 = TrackEstimate((1.0, 2.0), (2.0, 0.0), np.eye(2), 100.0, 0.2, velocity_delta=5.0)
    assert track2.velocity_delta == 5.0

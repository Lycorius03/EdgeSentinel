"""Contract tests for the public UDCAT orchestration boundary."""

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
)


def test_pipeline_returns_one_coherent_decision() -> None:
    actions = list(ComputeAction)
    selector = ComputeActionSelector(
        {action: index + 1 for index, action in enumerate(actions)},
        {action: [0.1, 0.2, 0.3, 0.4, 0.5] for action in actions},
    )
    pipeline = UDCATPipeline(
        selector,
        MultiCandidateAssociator(),
        ProgressiveReacquisition(),
        PipelineConfig(budget_ms=20),
    )
    decision = pipeline.decide(
        TrackEstimate((10, 10), (2, 0), np.eye(2), 100, 0.2),
        [Candidate((10.1, 10), 100, 0.9, 0.8)],
    )
    assert decision.association.candidate is not None
    assert decision.search_window.center == (10, 10)
    assert decision.action.cost_ms <= 20

"""Tests for building a UDCAT pipeline from the project thresholds config."""

import numpy as np

from udcat import Candidate, TrackEstimate
from udcat.compute import ComputeAction, Uncertainty
from udcat.core.builder import build_pipeline
from udcat.core.config import load_config


def test_build_pipeline_consumes_project_config() -> None:
    config = load_config("configs/thresholds.yaml")
    pipeline = build_pipeline(config)
    assert pipeline.config.budget_ms == 20.0
    assert pipeline.config.gate_config is not None
    assert pipeline.config.gate_config["tau_max"] == 15.0
    # The yaml cost table (local=1, global=15) is what the selector actually uses.
    decision = pipeline.selector.select(Uncertainty(0.9, 0.8, 0.8, 0.7), 4.0)
    assert decision.cost_ms <= 4.0
    assert decision.cost_ms in (1.0, 3.0)  # yaml udcat.compute.costs_ms


def test_build_pipeline_runs_a_decision_cycle() -> None:
    config = load_config("configs/thresholds.yaml")
    pipeline = build_pipeline(config)
    track = TrackEstimate((0.0, 0.0), (0.0, 0.0), np.diag([12.0, 12.0]), 100.0, 0.2)
    decision = pipeline.step(track, [Candidate((1.0, 1.0), 100.0, 0.8, 0.9)])
    assert decision.association.candidate is not None


def test_build_pipeline_accepts_budget_override() -> None:
    config = load_config("configs/thresholds.yaml")
    pipeline = build_pipeline(config, budget_ms=5.0)
    assert pipeline.config.budget_ms == 5.0

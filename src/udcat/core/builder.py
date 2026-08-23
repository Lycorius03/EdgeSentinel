"""Build a UDCAT pipeline from the project thresholds config (single source)."""

from typing import Optional

from udcat.association import MultiCandidateAssociator
from udcat.compute.hardware import build_selector, default_hardware_profile
from udcat.pipeline import PipelineConfig, UDCATPipeline
from udcat.reacquisition import ProgressiveReacquisition


def build_pipeline(config: dict | None = None, budget_ms: Optional[float] = None) -> UDCATPipeline:
    """Construct the full UDCAT pipeline from a project config mapping.

    Reads ``udcat.compute`` (costs/reductions/weights/delta_gain/budget),
    ``udcat.association`` (gate/measurement/adaptive-gate) and
    ``udcat.reacquisition`` so thresholds.yaml is the single source of truth.
    """
    udcat = (config or {}).get("udcat", {})
    compute = udcat.get("compute", {})
    association = udcat.get("association", {})

    profile = default_hardware_profile(config)
    selector = build_selector(
        profile,
        compute.get("reductions") or None,
        compute.get("uncertainty_weights"),
        float(compute.get("delta_gain", 0.5)),
    )
    associator = MultiCandidateAssociator(
        gate_threshold=float(association.get("gate_threshold", 5.991)),
        measurement_var=float(association.get("measurement_var", 8.0)),
    )
    reacquisition = ProgressiveReacquisition(udcat.get("reacquisition"))
    pipeline_config = PipelineConfig(
        budget_ms=float(budget_ms) if budget_ms is not None else float(compute.get("budget_ms", 20.0)),
        scene_config=udcat.get("scene") or None,
        gate_config=association.get("adaptive_gate") or None,
    )
    return UDCATPipeline(selector, associator, reacquisition, pipeline_config)

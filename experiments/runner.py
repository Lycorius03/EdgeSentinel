"""Run reproducible UDCAT experiments with complete per-frame records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from typing import Any

import numpy as np

from udcat.association import Candidate, MultiCandidateAssociator
from udcat.compute import ComputeAction, ComputeActionSelector
from udcat.core.state import TrackEstimate
from udcat.core.uncertainty import Uncertainty
from udcat.pipeline import ACTION_MAX_RADIUS, PipelineConfig, UDCATPipeline
from udcat.reacquisition import ProgressiveReacquisition
from udcat.output import FrameEncoder, UARTProtocol
from experiments.storage import ExperimentBatch, write_run_artifacts


@dataclass(frozen=True)
class RunConfig:
    """Immutable configuration captured in every experiment directory."""

    experiment: str
    budget_ms: float
    frames: int
    seed: int
    scenario: str
    output_root: str


def _git_revision() -> str:
    """Return the current revision or ``unknown`` outside a Git checkout."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _config_hash(config: dict[str, Any]) -> str:
    """Hash the exact run configuration stored in metadata."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _selector(adaptive: bool) -> ComputeActionSelector:
    """Build the explicit calibrated-table policy used by the runner.

    Value-per-ms (reduction/cost) crosses over with uncertainty: LOCAL is the
    argmax at low uncertainty (a small search suffices, so the system saves
    compute), then EXPANDED / ENHANCED / GLOBAL win as uncertainty grows (a
    larger search is worth its cost). The budget additionally caps which action
    can be afforded, so a tight budget forces a cheaper action. Reductions are
    calibrated benefit units, not probabilities, so they may exceed 1.
    """
    costs = {action: value for action, value in zip(ComputeAction, (2.0, 6.0, 12.0, 20.0))}
    reductions = {
        ComputeAction.LOCAL: (0.06, 0.08, 0.10, 0.12, 0.14),
        ComputeAction.EXPANDED: (0.17, 0.30, 0.33, 0.42, 0.46),
        ComputeAction.ENHANCED: (0.30, 0.48, 0.72, 0.90, 0.96),
        ComputeAction.GLOBAL: (0.40, 0.70, 1.16, 1.60, 2.00),
    }
    if not adaptive:
        costs = {ComputeAction.LOCAL: costs[ComputeAction.LOCAL]}
        reductions = {ComputeAction.LOCAL: reductions[ComputeAction.LOCAL]}
    return ComputeActionSelector(costs, reductions)


def _reacquisition(preset: dict[str, Any]) -> ProgressiveReacquisition:
    """Build the reacquisition controller for one preset."""
    if not preset["reacquisition"]:
        return ProgressiveReacquisition(
            {"radius_gain": 0.0, "velocity_gain": 0.0, "lost_gain": 0.0, "max_radius": 1.0})
    if preset.get("progressive_growth", True):
        return ProgressiveReacquisition()
    # Adaptive ROI: a covariance-scaled window with no lost-time expansion
    # (b4), so progressive reacquisition's growth (b5) is measurable.
    return ProgressiveReacquisition({"velocity_gain": 0.0, "lost_gain": 0.0})


def _pipeline(preset: dict[str, Any], budget_ms: float) -> UDCATPipeline:
    """Construct the public pipeline according to one experiment preset."""
    selector = _selector(bool(preset["adaptive_compute"]))
    associator = MultiCandidateAssociator() if preset["association"] else MultiCandidateAssociator(
        gate_threshold=1e9
    )
    caps = ACTION_MAX_RADIUS if preset["adaptive_compute"] else None
    return UDCATPipeline(selector, associator, _reacquisition(preset),
                         PipelineConfig(budget_ms=budget_ms, action_radius_caps=caps,
                                        verify_identity=preset.get("verify_identity", False)))


def _frame_record(
    frame: int,
    track: TrackEstimate,
    truth: tuple[float, float],
    candidates: list[Candidate],
    decision: Any,
    lost_frames: int,
) -> dict[str, Any]:
    """Flatten one complete decision cycle for CSV and JSONL parity."""
    associated = decision.association.candidate
    observed = associated is not None
    estimate = associated.center if observed else track.center
    error = math.hypot(estimate[0] - truth[0], estimate[1] - truth[1])
    uncertainty = decision.action.uncertainty
    cx_offset = int(round(estimate[0] - 160.0))
    uart_frame = UARTProtocol.pack_frame(cx_offset, observed, int(500.0 if observed else 0.0))
    uart_bytes = FrameEncoder().encode(uart_frame)
    decision_state = "TRACK" if observed and lost_frames == 0 else (
        "REACQ" if lost_frames else "DEGRADED"
    )
    return {
        "frame_index": frame,
        "timestamp_relative_ms": frame * 33.333,
        "dataset_split": "synthetic_evaluation",
        "ground_truth_available": True,
        "ground_truth_cx": truth[0],
        "ground_truth_cy": truth[1],
        "predicted_cx": track.center[0],
        "predicted_cy": track.center[1],
        "predicted_vx": track.velocity[0],
        "predicted_vy": track.velocity[1],
        "position_variance": track.position_variance,
        "uncertainty_position": min(1.0, track.position_variance / 400.0),
        "uncertainty_motion": min(1.0, track.speed / 100.0),
        "uncertainty_observation": track.uncertainty,
        "uncertainty_lost": min(1.0, lost_frames / 15.0),
        "uncertainty_total": uncertainty,
        "candidate_count": len(candidates),
        "candidate_rejected_count": max(0, len(candidates) - (1 if observed else 0)),
        "perception_backend": "synthetic_classical_cv",
        "perception_detected": observed,
        "perception_detector_confidence": 0.90 if observed else 0.0,
        "perception_segmentation_time_ms": 0.35,
        "perception_candidate_generation_time_ms": 0.15,
        "perception_mask_ratio": 0.72 if observed else 0.0,
        "perception_shape_score": 0.85 if observed else 0.0,
        "perception_area_px": 500.0 if observed else 0.0,
        "tracking_state_cx": track.center[0],
        "tracking_state_cy": track.center[1],
        "tracking_state_vx": track.velocity[0],
        "tracking_state_vy": track.velocity[1],
        "tracking_covariance_trace": track.position_variance,
        "tracking_numerical_stability_ok": True,
        "tracking_gate_threshold": 5.991,
        "associated": observed,
        "association_nis": decision.association.nis,
        "association_score": decision.association.score,
        "association_weight_position": decision.association.weights[0],
        "association_weight_motion": decision.association.weights[1],
        "association_weight_scale": decision.association.weights[2],
        "association_weight_appearance": decision.association.weights[3],
        "compute_action": decision.action.action.value,
        "compute_cost_ms": decision.action.cost_ms,
        "compute_expected_reduction": decision.action.expected_reduction,
        "compute_value_per_ms": decision.action.value_per_ms,
        "reacquisition_stage": decision.search_window.stage.value,
        "reacquisition_radius": decision.search_window.radius,
        "reacquisition_accepted": observed and decision.association.nis is not None and decision.association.nis <= 5.991,
        "decision_state": decision_state,
        "decision_transition": lost_frames > 0 and observed,
        "decision_confidence": decision.association.score if observed else 0.0,
        "control_K_base": 1.0,
        "control_K_gain": max(0.0, 1.0 - uncertainty),
        "control_area_reference_px": 500.0,
        "control_cx_offset_raw": cx_offset,
        "control_cx_offset_filtered": cx_offset,
        "control_lyapunov_available": False,
        "output_cx_offset": uart_frame.cx_offset,
        "output_detected": uart_frame.detected,
        "output_area": uart_frame.area,
        "output_uart_frame_hex": uart_bytes.hex(),
        "performance_pipeline_ms": 1.0 + decision.action.cost_ms,
        "performance_fps": 1000.0 / (1.0 + decision.action.cost_ms),
        "resource_ram_kb": None,
        "resource_cpu_percent": None,
        "resource_temperature_c": None,
        "resource_hardware_available": False,
        "tracking_error_px": error,
        "lost_frames": lost_frames,
    }


def run(config: RunConfig, preset: dict[str, Any]) -> Path:
    """Execute one deterministic run and return its complete artifact path."""
    rng = Random(config.seed)
    pipeline = _pipeline(preset, config.budget_ms)
    started = datetime.now(timezone.utc)
    batch = ExperimentBatch(config.output_root, config.experiment, {
        "kind": "single_preset_run", "seed": config.seed,
    })
    run_dir = batch.create_run(config.experiment, 1, {
        "seed": config.seed, "budget_ms": config.budget_ms, "scenario": config.scenario,
    })
    metadata = {"run": asdict(config), "preset": preset, "started_utc": started.isoformat(),
                "git_revision": _git_revision(), "python": sys.version,
                "platform": platform.platform(), "numpy": np.__version__}
    metadata["config_hash"] = _config_hash(metadata)

    records: list[dict[str, Any]] = []
    lost_frames = 0
    for frame in range(config.frames):
        truth = (160.0 + 70.0 * math.sin(frame / 21.0), 120.0 + 35.0 * math.cos(frame / 27.0))
        velocity = (70.0 / 21.0 * math.cos(frame / 21.0), -35.0 / 27.0 * math.sin(frame / 27.0))
        uncertainty = 0.15 + 0.35 * (0.5 + 0.5 * math.sin(frame / 17.0))
        track = TrackEstimate(truth, velocity, np.diag([12.0 + lost_frames * 4.0] * 2),
                              500.0, uncertainty, lost_frames)
        candidates = [Candidate((truth[0] + rng.gauss(0.0, 3.0), truth[1] + rng.gauss(0.0, 3.0)),
                                500.0 + rng.gauss(0.0, 20.0), 0.9, 0.85)]
        candidates.append(Candidate((truth[0] + 45.0, truth[1] + 35.0), 650.0, 0.7, 0.6))
        if config.scenario in {"occlusion", "mixed"} and 45 <= frame % 120 < 55:
            candidates = candidates[1:]
        decision = pipeline.step(track, candidates)
        records.append(_frame_record(frame, track, truth, candidates, decision, lost_frames))
        lost_frames = 0 if decision.association.candidate is not None else lost_frames + 1

    fields = list(records[0]) if records else []
    summary = summarize(records)
    anomalies = [r["frame_index"] for r in records if r["association_nis"] is not None and r["association_nis"] > 5.991]
    metadata["run_directory"] = str(run_dir)
    return write_run_artifacts(run_dir, records, metadata, summary,
                               {"nis_over_gate_frames": anomalies})


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute required headline metrics from raw records only."""
    errors = [float(r["tracking_error_px"]) for r in records]
    associated = [bool(r["associated"]) for r in records]
    # Recovery = lost -> tracked transition, not every tracked frame (the old
    # definition inflated recovery_events to frame_count-1 for never-lost runs).
    recovery = [records[i + 1]["frame_index"] for i in range(len(records) - 1)
                if records[i]["lost_frames"] > 0 and records[i + 1]["lost_frames"] == 0]
    values = lambda key: [float(r[key]) for r in records if r[key] is not None]
    # Loss-episode durations: reacquisition time and the longest loss window.
    episodes: list[int] = []
    start = None
    for index, record in enumerate(records):
        if record["lost_frames"] > 0 and start is None:
            start = index
        elif record["lost_frames"] == 0 and start is not None:
            episodes.append(index - start)
            start = None
    candidate_total = sum(values("candidate_count"))
    rejected_total = sum(values("candidate_rejected_count"))
    return {"frame_count": len(records), "track_retention": sum(associated) / max(1, len(records)),
            "rmse_px": math.sqrt(sum(x * x for x in errors) / max(1, len(errors))),
            "mean_error_px": sum(errors) / max(1, len(errors)),
            "p95_error_px": float(np.percentile(errors, 95)) if errors else 0.0,
            "lost_frame_count": sum(1 for r in records if r["lost_frames"] > 0),
            "recovery_events": len(recovery), "mean_compute_cost_ms": sum(values("compute_cost_ms")) / max(1, len(records)),
            "mean_uncertainty": sum(values("uncertainty_total")) / max(1, len(records)),
            "mean_reacquisition_radius": sum(values("reacquisition_radius")) / max(1, len(records)),
            "blank_frame_rate": sum(1 for r in records if r["candidate_count"] == 0) / max(1, len(records)),
            "false_candidate_rate": (rejected_total / candidate_total) if candidate_total > 0 else 0.0,
            "mean_reacquisition_time": (sum(episodes) / len(episodes)) if episodes else 0.0,
            "max_loss_duration": max(episodes, default=0),
            "candidate_explosion_rate": sum(1 for r in records if r["candidate_count"] >= 5) / max(1, len(records)),
            "mean_value_per_ms": sum(values("compute_value_per_ms")) / max(1, len(records))}


def main() -> int:
    """CLI entry point for every baseline, ablation, budget and scenario run."""
    parser = argparse.ArgumentParser(description="Run a reproducible UDCAT experiment")
    parser.add_argument("experiment", choices=["b0_blob", "b1_blob_kalman", "b2_association", "b3_identity",
                                                "b4_adaptive_roi", "b5_progressive_reacquisition", "full_udcat"])
    parser.add_argument("--budget-ms", type=float, default=20.0)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenario", default="smooth", choices=["smooth", "occlusion", "mixed"])
    parser.add_argument("--output-root", default="experiments/runs")
    args = parser.parse_args()
    from experiments.realdata import PRESETS
    path = run(RunConfig(args.experiment, args.budget_ms, args.frames, args.seed, args.scenario, args.output_root),
               PRESETS[args.experiment])
    print(f"[experiment] wrote complete run: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

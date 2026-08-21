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
from udcat.pipeline import PipelineConfig, UDCATPipeline
from udcat.reacquisition import ProgressiveReacquisition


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
    """Build the explicit calibrated-table policy used by the runner."""
    costs = {action: value for action, value in zip(ComputeAction, (2.0, 5.0, 10.0, 18.0))}
    reductions = {
        ComputeAction.LOCAL: (0.05, 0.06, 0.07, 0.08, 0.09),
        ComputeAction.EXPANDED: (0.08, 0.12, 0.18, 0.24, 0.30),
        ComputeAction.ENHANCED: (0.10, 0.18, 0.30, 0.42, 0.55),
        ComputeAction.GLOBAL: (0.12, 0.25, 0.40, 0.58, 0.72),
    }
    if not adaptive:
        costs = {ComputeAction.LOCAL: costs[ComputeAction.LOCAL]}
        reductions = {ComputeAction.LOCAL: reductions[ComputeAction.LOCAL]}
    return ComputeActionSelector(costs, reductions)


def _pipeline(preset: dict[str, Any], budget_ms: float) -> UDCATPipeline:
    """Construct the public pipeline according to one experiment preset."""
    selector = _selector(bool(preset["adaptive_compute"]))
    associator = MultiCandidateAssociator() if preset["association"] else MultiCandidateAssociator(
        gate_threshold=1e9
    )
    reacquisition = ProgressiveReacquisition() if preset["reacquisition"] else ProgressiveReacquisition(
        {"radius_gain": 0.0, "velocity_gain": 0.0, "lost_gain": 0.0, "max_radius": 1.0}
    )
    return UDCATPipeline(selector, associator, reacquisition, PipelineConfig(budget_ms))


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
    return {
        "frame_index": frame,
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
        "tracking_error_px": error,
        "lost_frames": lost_frames,
    }


def run(config: RunConfig, preset: dict[str, Any]) -> Path:
    """Execute one deterministic run and return its complete artifact path."""
    rng = Random(config.seed)
    pipeline = _pipeline(preset, config.budget_ms)
    started = datetime.now(timezone.utc)
    run_name = f"{started.strftime('%Y-%m-%d_%H%M%S')}_{config.experiment}"
    run_dir = Path(config.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {"run": asdict(config), "preset": preset, "started_utc": started.isoformat(),
                "git_revision": _git_revision(), "python": sys.version,
                "platform": platform.platform(), "numpy": np.__version__}
    metadata["config_hash"] = _config_hash(metadata)
    (run_dir / "experiment_meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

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
    with (run_dir / "frame_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    with (run_dir / "frame_log.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    summary = summarize(records)
    (run_dir / "summary_statistics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    anomalies = [r["frame_index"] for r in records if r["association_nis"] is not None and r["association_nis"] > 5.991]
    (run_dir / "anomalies.json").write_text(json.dumps({"nis_over_gate_frames": anomalies}, indent=2), encoding="utf-8")
    return run_dir


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute required headline metrics from raw records only."""
    errors = [float(r["tracking_error_px"]) for r in records]
    associated = [bool(r["associated"]) for r in records]
    recovery = [r["frame_index"] for r in records if r["lost_frames"] == 0 and r["frame_index"] > 0]
    values = lambda key: [float(r[key]) for r in records if r[key] is not None]
    return {"frame_count": len(records), "track_retention": sum(associated) / max(1, len(records)),
            "rmse_px": math.sqrt(sum(x * x for x in errors) / max(1, len(errors))),
            "mean_error_px": sum(errors) / max(1, len(errors)),
            "p95_error_px": float(np.percentile(errors, 95)) if errors else 0.0,
            "lost_frame_count": sum(1 for r in records if r["lost_frames"] > 0),
            "recovery_events": len(recovery), "mean_compute_cost_ms": sum(values("compute_cost_ms")) / max(1, len(records)),
            "mean_uncertainty": sum(values("uncertainty_total")) / max(1, len(records)),
            "mean_reacquisition_radius": sum(values("reacquisition_radius")) / max(1, len(records))}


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
    presets = {name: {"association": name not in {"b0_blob", "b1_blob_kalman"},
                      "reacquisition": name in {"b4_adaptive_roi", "b5_progressive_reacquisition", "full_udcat"},
                      "adaptive_compute": name == "full_udcat"} for name in [args.experiment]}
    path = run(RunConfig(args.experiment, args.budget_ms, args.frames, args.seed, args.scenario, args.output_root),
               presets[args.experiment])
    print(f"[experiment] wrote complete run: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

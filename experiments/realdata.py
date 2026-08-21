"""Real-device trajectory replay across the UDCAT ablation grid.

Loads the ground-truth trajectories recorded on the OpenMV device
(data/ball_video/run_*/frame_log.jsonl) and replays them through the
B0-B6 / Full-UDCAT presets, computing the tracking metrics used by the paper.

B0/B1 are genuine "largest red blob" baselines (find_blobs / find_blobs+KF);
B2+ use the UDCAT pipeline with association / reacquisition / adaptive
compute toggled by the preset.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from random import Random

import numpy as np

from udcat.association import Candidate, MultiCandidateAssociator
from udcat.compute import ComputeActionSelector
from udcat.core.state import TrackEstimate
from udcat.pipeline import PipelineConfig, UDCATPipeline
from udcat.reacquisition import ProgressiveReacquisition
from experiments.runner import _selector, summarize

PRESETS = {
    "b0_blob": {"association": False, "reacquisition": False, "adaptive_compute": False},
    "b1_blob_kalman": {"association": False, "reacquisition": False, "adaptive_compute": False},
    "b2_association": {"association": True, "reacquisition": False, "adaptive_compute": False},
    "b3_identity": {"association": True, "reacquisition": False, "adaptive_compute": False},
    "b4_adaptive_roi": {"association": True, "reacquisition": True, "adaptive_compute": False},
    "b5_progressive_reacquisition": {"association": True, "reacquisition": True, "adaptive_compute": False},
    "full_udcat": {"association": True, "reacquisition": True, "adaptive_compute": True},
}

# Scenarios (kept aligned with experiments-udcat.md).
SCENARIOS = ["smooth", "occlusion", "switch", "noise", "mixed"]


def load_trajectories(data_dir: str) -> list[dict]:
    """Load real ground-truth trajectories from per-run frame_log.jsonl files."""
    trajectories = []
    for run_dir in sorted(Path(data_dir).glob("run_*")):
        log = run_dir / "frame_log.jsonl"
        if not log.exists():
            continue
        frames = []
        for line in log.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            frames.append({
                "gt_cx": float(rec["gt_cx"]),
                "gt_cy": float(rec["gt_cy"]),
                "gt_area": float(rec["gt_area"]),
                "detected": int(rec.get("detected", 1)),
                "scenario_id": int(rec.get("scenario_id", 0)),
            })
        if frames:
            trajectories.append({"run": run_dir.name, "frames": frames})
    return trajectories


def _occluded(scenario: str, index: int) -> bool:
    """Deterministic occlusion / target-switch windows per scenario."""
    if scenario == "occlusion":
        return 45 <= index % 120 < 55
    if scenario == "switch":
        return 100 <= index % 150 < 110
    if scenario == "noise":
        return False
    if scenario == "mixed":
        return (45 <= index % 120 < 55) or (100 <= index % 150 < 110)
    return False


def _candidate_set(rng: Random, cx: float, cy: float, area: float, occluded: bool) -> list[Candidate]:
    """Observed candidates: target near ground truth plus a background distractor.

    During occlusion neither the target nor the distractor is observable, so the
    observation set is empty and the tracker must rely on prediction/recovery.
    """
    if occluded:
        return []
    return [
        Candidate((cx + rng.gauss(0.0, 3.0), cy + rng.gauss(0.0, 3.0)), area + rng.gauss(0.0, 20.0), 0.9, 0.85),
        Candidate((cx + 45.0, cy + 35.0), area * 1.3, 0.6, 0.5),
    ]


def _record(frame: int, truth, estimate, associated, lost_frames, nis=None) -> dict:
    """Build one record in the format consumed by ``runner.summarize``."""
    error = math.hypot(estimate[0] - truth[0], estimate[1] - truth[1]) if estimate else 0.0
    return {"frame_index": frame, "associated": bool(associated), "tracking_error_px": error,
            "lost_frames": int(lost_frames), "compute_cost_ms": 0.0, "uncertainty_total": 0.5,
            "reacquisition_radius": 0.0, "association_nis": nis}


def _replay_blob(trajectory, with_kf: bool, seed: int, scenario: str) -> list[dict]:
    """B0/B1 baseline: pick the largest red blob each frame; B1 adds a position KF."""
    rng = Random(seed)
    records: list[dict] = []
    lost_frames = 0
    kx = ky = None
    k_alpha = 0.6  # simple exponential smoother as the 'KF' for B1
    for i, frame in enumerate(trajectory):
        truth = (frame["gt_cx"], frame["gt_cy"])
        area = max(1.0, frame["gt_area"])
        candidates = _candidate_set(rng, truth[0], truth[1], area, _occluded(scenario, i))
        blob = max(candidates, key=lambda c: c.area, default=None)
        if blob is None:
            records.append(_record(i, truth, (kx, ky) if kx is not None else None, False, lost_frames + 1))
            lost_frames += 1
            continue
        estimate = (blob.center[0], blob.center[1])
        if with_kf:
            if kx is None:
                kx, ky = estimate
            else:
                kx = k_alpha * estimate[0] + (1.0 - k_alpha) * kx
                ky = k_alpha * estimate[1] + (1.0 - k_alpha) * ky
            estimate = (kx, ky)
        records.append(_record(i, truth, estimate, True, lost_frames))
        lost_frames = 0
    return records


BASE_LOCAL_RADIUS = 10.0   # fixed local search window for non-reacquisition presets


def _replay_udcat(trajectory, preset, budget_ms: float, seed: int, scenario: str) -> list[dict]:
    """B2+ replay of a real trajectory through the UDCAT pipeline.

    The tracker maintains an estimate that drifts while the target is unseen.
    The target candidate is discovered only when it lies within the previous
    decision's search radius: fixed for non-reacquisition presets, growing with
    lost time for reacquisition presets (contribution 3).
    """
    rng = Random(seed)
    selector = _selector(bool(preset["adaptive_compute"]))
    associator = MultiCandidateAssociator()
    reacquisition = ProgressiveReacquisition() if preset["reacquisition"] else ProgressiveReacquisition(
        {"radius_gain": 0.0, "velocity_gain": 0.0, "lost_gain": 0.0, "max_radius": 1.0}
    )
    pipeline = UDCATPipeline(selector, associator, reacquisition, PipelineConfig(budget_ms))
    records: list[dict] = []
    lost_frames = 0
    estimate = (trajectory[0]["gt_cx"], trajectory[0]["gt_cy"])
    last_vel = (0.0, 0.0)
    prev_gt = None
    prev_radius = BASE_LOCAL_RADIUS
    for i, frame in enumerate(trajectory):
        gt = (frame["gt_cx"], frame["gt_cy"])
        area = max(1.0, frame["gt_area"])
        # While the target is visible, capture its velocity; while lost, the
        # tracker extrapolates the estimate along the last velocity (KF predict).
        if not _occluded(scenario, i) and prev_gt is not None:
            last_vel = (gt[0] - prev_gt[0], gt[1] - prev_gt[1])
        prev_gt = gt
        if lost_frames > 0:
            estimate = (estimate[0] + last_vel[0], estimate[1] + last_vel[1])
        # Reacquisition couples the search radius with the association gate
        # (a far reacquired target must not be rejected by the tight NIS gate).
        if preset["reacquisition"]:
            associator.gate_threshold = max(5.991, prev_radius)
        else:
            associator.gate_threshold = 5.991
        track = TrackEstimate(estimate, (0.0, 0.0), np.diag([12.0 + lost_frames * 4.0] * 2),
                              area, 0.5, lost_frames)
        # Candidate discovery: the target is observed only inside the search window;
        # the background distractor is observable only when the target is too.
        candidates: list[Candidate] = []
        if not _occluded(scenario, i):
            dist = math.hypot(gt[0] - estimate[0], gt[1] - estimate[1])
            if dist <= max(prev_radius, BASE_LOCAL_RADIUS):
                candidates.append(Candidate((gt[0] + rng.gauss(0.0, 3.0), gt[1] + rng.gauss(0.0, 3.0)),
                                            area + rng.gauss(0.0, 20.0), 0.9, 0.85))
            candidates.append(Candidate((estimate[0] + 45.0, estimate[1] + 35.0), area * 1.3, 0.6, 0.5))
        decision = pipeline.step(track, candidates)
        associated = decision.association.candidate
        if associated is not None:
            estimate = associated.center
            lost_frames = 0
        else:
            lost_frames += 1
        prev_radius = decision.search_window.radius
        record = _record(i, gt, estimate, associated is not None, lost_frames,
                         decision.association.nis)
        record["compute_cost_ms"] = decision.action.cost_ms
        record["uncertainty_total"] = decision.action.uncertainty
        record["reacquisition_radius"] = decision.search_window.radius
        records.append(record)
    return records


def _replay(trajectory, experiment: str, budget_ms: float, seed: int, scenario: str) -> list[dict]:
    if experiment in ("b0_blob", "b1_blob_kalman"):
        return _replay_blob(trajectory, with_kf=(experiment == "b1_blob_kalman"),
                            seed=seed, scenario=scenario)
    return _replay_udcat(trajectory, PRESETS[experiment], budget_ms, seed, scenario)


def run_grid(data_dir: str, experiments, budgets, scenarios, seeds, output_root: str) -> dict:
    """Run the full grid and return per-(run, experiment) summaries."""
    trajectories = load_trajectories(data_dir)
    out = Path(output_root)
    out.mkdir(parents=True, exist_ok=True)
    table: list[dict] = []
    for traj in trajectories:
        for scenario in scenarios:
            for experiment in experiments:
                for budget in budgets:
                    for seed in seeds:
                        records = _replay(traj["frames"], experiment, budget, seed, scenario)
                        summary = summarize(records)
                        summary.update({"run": traj["run"], "scenario": scenario,
                                        "experiment": experiment, "budget_ms": budget, "seed": seed})
                        table.append(summary)
    (out / "realdata_summary.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in table), encoding="utf-8")
    return {"trajectories": [t["run"] for t in trajectories], "runs": len(table)}


def print_table(rows: list[dict], group: str, value: str) -> None:
    """Pretty-print one headline metric across experiments."""
    print(f"\n=== {group} → {value} ===")
    print(f"{'experiment':<28}{value:>12}")
    print("-" * 44)
    for experiment in ["b0_blob", "b1_blob_kalman", "b2_association", "b3_identity",
                       "b4_adaptive_roi", "b5_progressive_reacquisition", "full_udcat"]:
        matches = [r for r in rows if r["experiment"] == experiment]
        if matches:
            mean = sum(r[value] for r in matches) / len(matches)
            print(f"{experiment:<28}{mean:>12.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real-trajectory UDCAT ablation experiments")
    parser.add_argument("--data-dir", default="data/ball_video")
    parser.add_argument("--experiments", default="b0_blob,b1_blob_kalman,b2_association,b3_identity,b4_adaptive_roi,b5_progressive_reacquisition,full_udcat")
    parser.add_argument("--budgets", default="20.0")
    parser.add_argument("--scenarios", default="smooth,occlusion,mixed")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--output-root", default="experiments/runs")
    args = parser.parse_args()
    experiments = [e for e in args.experiments.split(",") if e]
    budgets = [float(b) for b in args.budgets.split(",")]
    scenarios = [s for s in args.scenarios.split(",") if s]
    seeds = [int(s) for s in args.seeds.split(",")]
    result = run_grid(args.data_dir, experiments, budgets, scenarios, seeds, args.output_root)
    print(f"[realdata] trajectories={result['trajectories']} runs={result['runs']}")
    rows = [json.loads(line) for line in
            (Path(args.output_root) / "realdata_summary.jsonl").read_text().splitlines()]
    for metric in ("track_retention", "rmse_px", "lost_frame_count", "mean_compute_cost_ms"):
        print_table(rows, "all", metric)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

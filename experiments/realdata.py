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
from udcat.pipeline import ACTION_MAX_RADIUS, PipelineConfig, UDCATPipeline
from udcat.reacquisition import ProgressiveReacquisition
from experiments.runner import _config_hash, _git_revision, _selector, summarize
from experiments.storage import ExperimentBatch, write_run_artifacts

PRESETS = {
    "b0_blob": {"association": False, "reacquisition": False, "verify_identity": False,
                "progressive_growth": False, "adaptive_compute": False},
    "b1_blob_kalman": {"association": False, "reacquisition": False, "verify_identity": False,
                       "progressive_growth": False, "adaptive_compute": False},
    "b2_association": {"association": True, "reacquisition": False, "verify_identity": False,
                       "progressive_growth": False, "adaptive_compute": False},
    "b3_identity": {"association": True, "reacquisition": False, "verify_identity": True,
                    "progressive_growth": False, "adaptive_compute": False},
    "b4_adaptive_roi": {"association": True, "reacquisition": True, "verify_identity": True,
                        "progressive_growth": False, "adaptive_compute": False},
    "b5_progressive_reacquisition": {"association": True, "reacquisition": True, "verify_identity": True,
                                     "progressive_growth": True, "adaptive_compute": False},
    "full_udcat": {"association": True, "reacquisition": True, "verify_identity": True,
                   "progressive_growth": True, "adaptive_compute": True},
}

# Scenarios (kept aligned with experiments-udcat.md).  candidate_explosion and
# fast_motion are the added robustness-pressure conditions (plan section 8):
# many fake candidates, and a target that outruns the previous search window.
SCENARIOS = ["smooth", "occlusion", "switch", "noise", "mixed",
             "candidate_explosion", "fast_motion"]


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
    if scenario in ("noise", "candidate_explosion", "fast_motion"):
        return False
    if scenario == "mixed":
        return (45 <= index % 120 < 55) or (100 <= index % 150 < 110)
    return False


def _candidate_set(rng: Random, cx: float, cy: float, area: float, occluded: bool,
                   scenario: str = "smooth") -> list[Candidate]:
    """Observed candidates: target near ground truth plus a background distractor.

    During occlusion neither the target nor the distractor is observable, so the
    observation set is empty and the tracker must rely on prediction/recovery.
    The noise scenario injects extra false candidates and larger measurement
    jitter (and occasionally drops the target candidate) so it is a genuinely
    distinct condition rather than a clone of smooth.
    """
    if occluded:
        return []
    jitter = 3.0 if scenario not in ("noise", "fast_motion") else (6.0 if scenario == "noise" else 10.0)
    candidates = [
        Candidate((cx + rng.gauss(0.0, jitter), cy + rng.gauss(0.0, jitter)),
                  area + rng.gauss(0.0, 20.0), 0.9, 0.85),
        Candidate((cx + 45.0, cy + 35.0), area * 1.3, 0.6, 0.5),
    ]
    if scenario == "noise":
        candidates.append(Candidate((cx + rng.gauss(0.0, 25.0), cy + rng.gauss(0.0, 25.0)),
                                    area * rng.uniform(0.6, 1.6), rng.uniform(0.4, 0.8),
                                    rng.uniform(0.3, 0.7)))
        if rng.random() < 0.1:
            candidates.pop(0)
    if scenario == "candidate_explosion":
        for _ in range(8):
            candidates.append(Candidate(
                (cx + rng.gauss(0.0, 40.0), cy + rng.gauss(0.0, 40.0)),
                area * rng.uniform(0.5, 2.0), rng.uniform(0.4, 0.85), rng.uniform(0.3, 0.8)))
    return candidates


def _record(frame: int, truth, estimate, associated, lost_frames, nis=None, area: float = 500.0,
            candidate_count: int = 0, effective_gate: float = 5.991, action=None) -> dict:
    """Build one record in the format consumed by ``runner.summarize``."""
    error = math.hypot(estimate[0] - truth[0], estimate[1] - truth[1]) if estimate else 0.0
    detected = bool(associated)
    cx = estimate[0] if estimate else truth[0]
    cy = estimate[1] if estimate else truth[1]
    rejected = max(0, candidate_count - (1 if detected else 0))
    action_name = action.action.value if action is not None else "replay_policy"
    action_reduction = action.expected_reduction if action is not None else 0.0
    action_value = action.value_per_ms if action is not None else 0.0
    position_var = COV_BASE + lost_frames * COV_PER_LOST
    return {
        "frame_index": frame, "timestamp_relative_ms": frame * 33.333,
        "dataset_split": "realdata_proxy_evaluation", "ground_truth_available": True,
        "ground_truth_cx": truth[0], "ground_truth_cy": truth[1],
        "predicted_cx": cx, "predicted_cy": cy, "predicted_vx": 0.0, "predicted_vy": 0.0,
        "position_variance": position_var,
        "uncertainty_position": min(1.0, position_var / 400.0),
        "uncertainty_motion": 0.0, "uncertainty_observation": 0.5,
        "uncertainty_lost": min(1.0, lost_frames / 15.0), "uncertainty_total": 0.5,
        "perception_backend": "replayed_classical_cv_proxy", "perception_detected": detected,
        "perception_detector_confidence": 0.9 if detected else 0.0,
        "perception_segmentation_time_ms": None, "perception_candidate_generation_time_ms": None,
        "perception_mask_ratio": 0.72 if detected else 0.0,
        "perception_shape_score": 0.85 if detected else 0.0,
        "perception_area_px": area, "tracking_state_cx": cx, "tracking_state_cy": cy,
        "tracking_state_vx": 0.0, "tracking_state_vy": 0.0,
        "tracking_covariance_trace": position_var,
        "tracking_numerical_stability_ok": True, "tracking_gate_threshold": 5.991,
        "effective_gate": effective_gate, "candidate_count": candidate_count,
        "candidate_rejected_count": rejected, "association_nis": nis,
        "association_score": 0.85 if detected else 0.0,
        "association_weight_position": 0.35, "association_weight_motion": 0.25,
        "association_weight_scale": 0.25, "association_weight_appearance": 0.15,
        "associated": detected, "compute_action": action_name,
        "compute_cost_ms": action.cost_ms if action is not None else 0.0,
        "compute_expected_reduction": action_reduction, "compute_value_per_ms": action_value,
        "reacquisition_stage": "track" if detected and not lost_frames else ("reacq" if lost_frames else "degraded"),
        "reacquisition_radius": 0.0, "reacquisition_accepted": detected,
        "decision_state": "TRACK" if detected and not lost_frames else "REACQ",
        "decision_transition": bool(detected and lost_frames), "decision_confidence": 0.85 if detected else 0.0,
        "control_K_base": 1.0, "control_K_gain": 0.5, "control_area_reference_px": area,
        "control_cx_offset_raw": cx - 160.0, "control_cx_offset_filtered": cx - 160.0,
        "control_lyapunov_available": False, "output_cx_offset": int(cx - 160.0),
        "output_detected": detected, "output_area": int(area if detected else 0),
        "output_uart_frame_hex": None, "performance_pipeline_ms": None,
        "performance_fps": None, "resource_ram_kb": None, "resource_cpu_percent": None,
        "resource_temperature_c": None, "resource_hardware_available": False,
        "tracking_error_px": error, "lost_frames": int(lost_frames),
    }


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
        candidates = _candidate_set(rng, truth[0], truth[1], area, _occluded(scenario, i), scenario)
        blob = max(candidates, key=lambda c: c.area, default=None)
        if blob is None:
            records.append(_record(i, truth, (kx, ky) if kx is not None else None, False, lost_frames + 1,
                                   candidate_count=len(candidates)))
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
        records.append(_record(i, truth, estimate, True, lost_frames, candidate_count=len(candidates)))
        lost_frames = 0
    return records


BASE_LOCAL_RADIUS = 10.0   # fixed local search window for non-reacquisition presets
COV_BASE = 12.0            # position covariance at zero lost frames
COV_PER_LOST = 0.5         # covariance inflation per lost frame (predict degradation)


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
    if not preset["reacquisition"]:
        reacquisition = ProgressiveReacquisition(
            {"radius_gain": 0.0, "velocity_gain": 0.0, "lost_gain": 0.0, "max_radius": 1.0})
    elif preset.get("progressive_growth", True):
        reacquisition = ProgressiveReacquisition()
    else:
        # Adaptive ROI: a covariance-scaled window with no lost-time expansion
        # (b4), so progressive reacquisition's growth (b5) is measurable.
        reacquisition = ProgressiveReacquisition({"velocity_gain": 0.0, "lost_gain": 0.0})
    caps = ACTION_MAX_RADIUS if preset["adaptive_compute"] else None
    pipeline = UDCATPipeline(selector, associator, reacquisition,
                             PipelineConfig(budget_ms=budget_ms, action_radius_caps=caps,
                                            verify_identity=preset["verify_identity"]))
    records: list[dict] = []
    lost_frames = 0
    estimate = (trajectory[0]["gt_cx"], trajectory[0]["gt_cy"])
    last_vel = (0.0, 0.0)
    prev_gt = None
    prev_radius = BASE_LOCAL_RADIUS
    signature = (0.9, 0.85)  # tracked target's identity reference (color, shape)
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
        track = TrackEstimate(estimate, (0.0, 0.0), np.diag([COV_BASE + lost_frames * COV_PER_LOST] * 2),
                              area, 0.5, lost_frames, signature=signature)
        # Candidate discovery: the target is observed only inside the search window;
        # the background distractor is observable only when the target is too.
        candidates: list[Candidate] = []
        if not _occluded(scenario, i):
            dist = math.hypot(gt[0] - estimate[0], gt[1] - estimate[1])
            jitter = 3.0 if scenario not in ("noise", "fast_motion") else (6.0 if scenario == "noise" else 10.0)
            # fast_motion: the target tends to outrun the previous search window
            # (smaller effective discovery radius) and is sometimes missed.
            discover_radius = max(prev_radius * (0.9 if scenario == "fast_motion" else 1.0), BASE_LOCAL_RADIUS)
            if dist <= discover_radius and not (scenario == "fast_motion" and rng.random() < 0.15):
                candidates.append(Candidate((gt[0] + rng.gauss(0.0, jitter), gt[1] + rng.gauss(0.0, jitter)),
                                            area + rng.gauss(0.0, 20.0), 0.9, 0.85, signature=0.9))
            candidates.append(Candidate((estimate[0] + 45.0, estimate[1] + 35.0), area * 1.3, 0.6, 0.5,
                                        signature=0.2))
            if scenario == "noise":
                candidates.append(Candidate((gt[0] + rng.gauss(0.0, 25.0), gt[1] + rng.gauss(0.0, 25.0)),
                                            area * rng.uniform(0.6, 1.6), rng.uniform(0.4, 0.8),
                                            rng.uniform(0.3, 0.7), signature=rng.uniform(0.1, 0.5)))
                if rng.random() < 0.1 and len(candidates) > 1:
                    candidates.pop(0)
            if scenario == "candidate_explosion":
                for _ in range(8):
                    candidates.append(Candidate(
                        (gt[0] + rng.gauss(0.0, 40.0), gt[1] + rng.gauss(0.0, 40.0)),
                        area * rng.uniform(0.5, 2.0), rng.uniform(0.4, 0.85),
                        rng.uniform(0.3, 0.8), signature=rng.uniform(0.1, 0.5)))
        elif scenario == "switch":
            # Target occluded: a red lookalike appears at the predicted position.
            # Without identity verification (b2) it can be locked; with it (b3)
            # it is rejected and the track waits for the real target.
            candidates.append(Candidate((estimate[0] + rng.gauss(0.0, 2.0), estimate[1] + rng.gauss(0.0, 2.0)),
                                        area * 0.85, 0.82, 0.78, signature=0.15))
        decision = pipeline.step(track, candidates)
        # Effective gate actually used by associate(): the reacquisition path
        # relaxes it to max(gate_threshold, search_window.radius) when lost.
        effective_gate = associator.gate_threshold
        if lost_frames > 0:
            effective_gate = max(effective_gate, decision.search_window.radius)
        associated = decision.association.candidate
        if associated is not None:
            estimate = associated.center
            lost_frames = 0
            # EMA the identity reference toward the confirmed candidate so the
            # signature tracks the target rather than a stale initial value.
            signature = (0.9 * signature[0] + 0.1 * associated.color,
                         0.9 * signature[1] + 0.1 * associated.shape)
        else:
            lost_frames += 1
        prev_radius = decision.search_window.radius
        record = _record(i, gt, estimate, associated is not None, lost_frames,
                         decision.association.nis, area=area, candidate_count=len(candidates),
                         effective_gate=effective_gate, action=decision.action)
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
    batch = ExperimentBatch(output_root, "realdata_grid", {
        "kind": "real_trajectory_replay_grid", "ground_truth_status": "proxy_labels_not_human_gt",
        "data_dir": data_dir,
    })
    table: list[dict] = []
    repeat = 0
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
                        repeat += 1
                        run_dir = batch.create_run(
                            experiment, repeat,
                            {"source_run": traj["run"], "scenario": scenario,
                             "budget_ms": budget, "seed": seed},
                        )
                        anomalies = {
                            "source": "realdata_replay",
                            "nis_gate": "per-frame effective gate (5.991 or search radius)",
                            "nis_over_gate_frames": [r["frame_index"] for r in records
                                                     if r["association_nis"] is not None
                                                     and r["association_nis"] > float(r.get("effective_gate", 5.991))],
                        }
                        meta = {
                            "experiment": experiment, "source_run": traj["run"],
                            "scenario": scenario, "budget_ms": budget, "seed": seed,
                            "ground_truth_status": "proxy_labels_not_human_gt",
                            "git_revision": _git_revision(), "python": sys.version,
                        }
                        meta["config_hash"] = _config_hash(meta)
                        write_run_artifacts(run_dir, records, meta, summary, anomalies)
    (batch.path / "realdata_summary.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in table), encoding="utf-8")
    return {"trajectories": [t["run"] for t in trajectories], "runs": len(table),
            "batch_path": str(batch.path)}


def _split_label(mode: str, holdout: str, run: str, scenario: str) -> str:
    """Classify one run as calibration or evaluation for the isolation grid."""
    if mode == "trajectory":
        return "eval" if run == holdout else "calib"
    return "eval" if scenario == holdout else "calib"


def run_leave_one_out(data_dir: str, experiments, budgets, scenarios, seeds, output_root: str,
                      mode: str = "trajectory") -> dict:
    """Run the grid with Calibration/Evaluation split labels (plan section 6).

    ``mode="trajectory"`` holds out one trajectory at a time as the eval set;
    ``mode="condition"`` holds out one scenario condition.  Every run is labelled
    ``split=calib`` or ``split=eval`` so metrics can be reported over unseen data
    only, making the Calibration != Evaluation claim explicit.
    """
    trajectories = load_trajectories(data_dir)
    batch = ExperimentBatch(output_root, f"realdata_{mode}_isolation", {
        "kind": "leave_one_out_isolation", "mode": mode,
        "ground_truth_status": "proxy_labels_not_human_gt", "data_dir": data_dir,
    })
    table: list[dict] = []
    repeat = 0
    holdouts = [t["run"] for t in trajectories] if mode == "trajectory" else scenarios
    for holdout in holdouts:
        for traj in trajectories:
            for scenario in scenarios:
                for experiment in experiments:
                    for budget in budgets:
                        for seed in seeds:
                            split = _split_label(mode, holdout, traj["run"], scenario)
                            records = _replay(traj["frames"], experiment, budget, seed, scenario)
                            summary = summarize(records)
                            summary.update({"run": traj["run"], "scenario": scenario,
                                            "experiment": experiment, "budget_ms": budget,
                                            "seed": seed, "holdout": holdout, "split": split})
                            table.append(summary)
                            repeat += 1
                            run_dir = batch.create_run(experiment, repeat, {
                                "source_run": traj["run"], "scenario": scenario,
                                "budget_ms": budget, "seed": seed, "holdout": holdout, "split": split,
                            })
                            anomalies = {
                                "source": "realdata_isolation_replay",
                                "nis_over_gate_frames": [r["frame_index"] for r in records
                                                         if r["association_nis"] is not None
                                                         and r["association_nis"] > float(r.get("effective_gate", 5.991))],
                            }
                            meta = {
                                "experiment": experiment, "source_run": traj["run"],
                                "scenario": scenario, "budget_ms": budget, "seed": seed,
                                "holdout": holdout, "split": split,
                                "ground_truth_status": "proxy_labels_not_human_gt",
                                "git_revision": _git_revision(), "python": sys.version,
                            }
                            meta["config_hash"] = _config_hash(meta)
                            write_run_artifacts(run_dir, records, meta, summary, anomalies)
    (batch.path / "isolation_summary.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in table), encoding="utf-8")
    eval_rows = [r for r in table if r["split"] == "eval"]
    return {"mode": mode, "trajectories": [t["run"] for t in trajectories],
            "runs": len(table), "eval_runs": len(eval_rows), "batch_path": str(batch.path)}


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
    parser.add_argument("--mode", default="grid", choices=["grid", "leave_one_out"],
                        help="run the full grid or a leave-one-out isolation grid")
    parser.add_argument("--leave-out", default="trajectory", choices=["trajectory", "condition"],
                        help="isolation holdout dimension (LOTO trajectory / LCOO condition)")
    args = parser.parse_args()
    experiments = [e for e in args.experiments.split(",") if e]
    budgets = [float(b) for b in args.budgets.split(",")]
    scenarios = [s for s in args.scenarios.split(",") if s]
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.mode == "leave_one_out":
        result = run_leave_one_out(args.data_dir, experiments, budgets, scenarios, seeds,
                                   args.output_root, args.leave_out)
        print(f"[realdata:{args.leave_out}] eval_runs={result['eval_runs']} batch={result['batch_path']}")
        rows = [json.loads(line) for line in
                (Path(result["batch_path"]) / "isolation_summary.jsonl").read_text().splitlines()]
        eval_rows = [r for r in rows if r["split"] == "eval"]
        for metric in ("track_retention", "rmse_px", "lost_frame_count"):
            print_table(eval_rows, f"eval-only ({args.leave_out})", metric)
        return 0
    result = run_grid(args.data_dir, experiments, budgets, scenarios, seeds, args.output_root)
    print(f"[realdata] trajectories={result['trajectories']} runs={result['runs']} batch={result['batch_path']}")
    rows = [json.loads(line) for line in
            (Path(result["batch_path"]) / "realdata_summary.jsonl").read_text().splitlines()]
    for metric in ("track_retention", "rmse_px", "lost_frame_count", "mean_compute_cost_ms"):
        print_table(rows, "all", metric)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

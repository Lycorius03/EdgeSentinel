"""Verify that every experiment run produces complete raw and derived artifacts."""

import json
import struct

from experiments.runner import RunConfig, run
from experiments.realdata import run_grid
from tools.parsing.sd_parser import FIELDS, RECORD_STRUCT, parse_bin, write_csv, write_jsonl
from udcat.core.logger import DataLogger


def test_experiment_run_writes_complete_data_contract(tmp_path):
    run_dir = run(RunConfig("full_udcat", 20.0, 12, 7, "mixed", str(tmp_path)),
                  {"association": True, "reacquisition": True, "adaptive_compute": True})
    expected = {"experiment_meta.json", "data_schema.json", "frame_log.csv", "frame_log.jsonl",
                "summary_statistics.json", "anomalies.json"}
    assert expected <= {path.name for path in run_dir.iterdir()}
    metadata = json.loads((run_dir / "experiment_meta.json").read_text(encoding="utf-8"))
    assert metadata["config_hash"]
    records = (run_dir / "frame_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == 12
    assert {"frame_index", "perception_backend", "compute_action", "association_nis",
            "reacquisition_stage", "decision_state", "output_uart_frame_hex",
            "performance_pipeline_ms", "resource_hardware_available"}.issubset(json.loads(records[0]))


def test_openmv_binary_parser_preserves_raw_frame_contract(tmp_path):
    raw = tmp_path / "frame.bin"
    values = [0] * len(FIELDS)
    values[0] = 123
    values[1] = 0
    values[2] = 4
    values[5] = 1
    values[6] = 500
    raw.write_bytes(struct.pack(RECORD_STRUCT, *values))
    records = parse_bin(raw)
    assert len(records) == 1
    write_csv(records, tmp_path / "frame_log.csv")
    write_jsonl(records, tmp_path / "frame_log.jsonl")
    assert (tmp_path / "frame_log.csv").read_text(encoding="utf-8").count("\n") == 2
    assert json.loads((tmp_path / "frame_log.jsonl").read_text(encoding="utf-8"))["timestamp_ms"] == 123


def test_structured_logger_writes_schema_summary_and_both_raw_formats(tmp_path):
    logger = DataLogger(log_dir=str(tmp_path / "logger-run"))
    logger.write_meta({"experiment": "logger-contract", "dataset_split": "calibration"})
    logger.record({"frame_index": 0, "perception": {"detector_confidence": 0.8},
                   "uncertainty": {"u_t": 0.2}, "kalman": {"numerical_stability_ok": True},
                   "fusion": {"final_confidence": 0.8}, "rules": {}})
    logger.close()
    names = {path.name for path in (tmp_path / "logger-run").iterdir()}
    assert {"experiment_meta.json", "frame_log.csv", "frame_log.jsonl",
            "data_schema.json", "summary_statistics.json", "anomalies.json"} <= names


def test_realdata_replay_creates_separate_runs(tmp_path):
    result = run_grid("data/ball_video", ["full_udcat"], [10.0], ["smooth"], [42], str(tmp_path))
    batch = next(tmp_path.glob("batch_*"))
    run_dirs = list(batch.glob("subexperiments/full_udcat/runs/run_*/frame_log.jsonl"))
    assert result["runs"] == 5
    assert len(run_dirs) == 5
    assert all(path.stat().st_size > 0 for path in run_dirs)
    assert (batch / "batch_meta.json").exists()
    assert (batch / "realdata_summary.jsonl").exists()


def test_recovery_events_counts_lost_to_tracked_transitions(tmp_path):
    """A run that never loses the target must report zero recovery events."""
    run_dir = run(RunConfig("full_udcat", 20.0, 60, 7, "smooth", str(tmp_path)),
                  {"association": True, "reacquisition": True, "adaptive_compute": True})
    summary = json.loads((run_dir / "summary_statistics.json").read_text(encoding="utf-8"))
    assert summary["lost_frame_count"] == 0
    assert summary["recovery_events"] == 0


def test_realdata_record_carries_effective_gate_and_real_compute(tmp_path):
    """Grid records expose the per-frame effective gate and the chosen action."""
    result = run_grid("data/ball_video", ["full_udcat"], [10.0], ["occlusion"], [42], str(tmp_path))
    batch = next(tmp_path.glob("batch_*"))
    log = next(batch.glob("subexperiments/full_udcat/runs/run_*/frame_log.jsonl"))
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert all("effective_gate" in r and "candidate_count" in r for r in rows)
    # The selector is exercised in the replay: action must be a real action name.
    assert any(r["compute_action"] != "replay_policy" for r in rows)
    # Candidate count must reflect the actual observation set (0 during occlusion).
    assert any(r["candidate_count"] == 0 for r in rows)


def test_realdata_anomalies_list_gate_violations(tmp_path):
    """anomalies.json must list frames whose NIS exceeds the effective gate."""
    result = run_grid("data/ball_video", ["full_udcat"], [10.0], ["occlusion"], [42], str(tmp_path))
    batch = next(tmp_path.glob("batch_*"))
    run_dir = next(batch.glob("subexperiments/full_udcat/runs/run_*"))
    anomalies = json.loads((run_dir / "anomalies.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (run_dir / "frame_log.jsonl").read_text(encoding="utf-8").splitlines()]
    violations = [r["frame_index"] for r in rows
                  if r["association_nis"] is not None
                  and r["association_nis"] > r["effective_gate"]]
    assert anomalies.get("nis_over_gate_frames", []) == violations

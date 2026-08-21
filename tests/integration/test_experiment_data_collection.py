"""Verify that every experiment run produces complete raw and derived artifacts."""

import json
import struct

from experiments.runner import RunConfig, run
from tools.parsing.sd_parser import FIELDS, RECORD_STRUCT, parse_bin, write_csv, write_jsonl


def test_experiment_run_writes_complete_data_contract(tmp_path):
    run_dir = run(RunConfig("full_udcat", 20.0, 12, 7, "mixed", str(tmp_path)),
                  {"association": True, "reacquisition": True, "adaptive_compute": True})
    expected = {"experiment_meta.json", "frame_log.csv", "frame_log.jsonl",
                "summary_statistics.json", "anomalies.json"}
    assert expected == {path.name for path in run_dir.iterdir()}
    metadata = json.loads((run_dir / "experiment_meta.json").read_text(encoding="utf-8"))
    assert metadata["config_hash"]
    records = (run_dir / "frame_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == 12
    assert {"frame_index", "compute_action", "association_nis", "reacquisition_stage",
            "tracking_error_px"}.issubset(json.loads(records[0]))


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

"""Tests for the real-device frame_log.jsonl audit tool."""

import json
from pathlib import Path

from experiments.device_audit import audit


def _write_jsonl(tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "frame_log.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_audit_computes_detection_and_loss(tmp_path: Path) -> None:
    records: list[dict] = []
    for _ in range(3):
        records.append({"detected": False, "association_candidate_count": 0})
    for _ in range(3):
        records.append({"detected": True, "association_candidate_count": 2})
    for _ in range(2):
        records.append({"detected": False, "association_candidate_count": 0})
    for _ in range(2):
        records.append({"detected": True, "association_candidate_count": 1})
    row = audit(_write_jsonl(tmp_path, records))
    assert row["frames"] == 10
    assert row["det_rate"] == 0.5
    assert row["mean_candidates"] == 0.8  # mean over all frames (lost frames with 0 dilute)
    assert row["loss_episodes"] == 2
    assert row["loss_max"] == 3
    assert row["loss_p90"] == 3
    assert row["w_max_suggest"] == 3


def test_audit_empty_file(tmp_path: Path) -> None:
    row = audit(_write_jsonl(tmp_path, []))
    assert row["frames"] == 0
    assert row["det_rate"] == 0.0
    assert row["loss_episodes"] == 0
    assert row["w_max_suggest"] == 0

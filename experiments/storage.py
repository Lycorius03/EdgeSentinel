"""Crash-aware storage layout for UDCAT experiment batches and runs."""

from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def _slug(value: str) -> str:
    """Make user-provided names safe and readable as directory components."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-") or "unnamed"


class ExperimentBatch:
    """Own one batch directory and its explicitly numbered sub-experiments."""

    def __init__(self, output_root: str | Path, name: str, metadata: dict[str, Any] | None = None) -> None:
        root = Path(output_root)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base = root / f"batch_{stamp}_{_slug(name)}"
        suffix = 1
        self.path = base
        while self.path.exists():
            suffix += 1
            self.path = root / f"batch_{stamp}_{_slug(name)}_{suffix:02d}"
        (self.path / "subexperiments").mkdir(parents=True, exist_ok=False)
        self.metadata = {"schema_version": "udcat-batch-v1", "batch_name": name,
                         "started_utc": datetime.now(timezone.utc).isoformat(),
                         "storage_root": str(self.path)}
        if metadata:
            self.metadata.update(metadata)
        self._write_json(self.path / "batch_meta.json", self.metadata)

    def create_run(self, experiment: str, repeat: int, parameters: dict[str, Any]) -> Path:
        """Create a unique run directory for one experiment/repeat combination."""
        sub = self.path / "subexperiments" / _slug(experiment) / "runs"
        sub.mkdir(parents=True, exist_ok=True)
        run_name = "run_%04d_%s" % (int(repeat), "_".join(
            f"{_slug(k)}-{_slug(v)}" for k, v in sorted(parameters.items())
        ))
        run_dir = sub / run_name
        run_dir.mkdir(parents=False, exist_ok=False)
        self._write_json(run_dir / "run_meta.json", {
            "schema_version": "udcat-run-v1", "batch": str(self.path),
            "experiment": experiment, "repeat": repeat, "parameters": parameters,
            "started_utc": datetime.now(timezone.utc).isoformat(),
        })
        return run_dir

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        """Write a JSON document through a temporary sibling and atomic replace."""
        temp = path.with_suffix(path.suffix + ".partial")
        temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        with temp.open("r+b") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)


def write_run_artifacts(
    run_dir: str | Path,
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
    summary: dict[str, Any],
    anomalies: dict[str, Any] | None = None,
) -> Path:
    """Persist one run's raw records and derived artifacts with a fixed schema."""
    path = Path(run_dir)
    if not records:
        raise ValueError("cannot write an experiment run without frame records")
    fields = list(records[0])
    for record in records:
        if list(record) != fields:
            raise ValueError("frame records do not share one stable schema")
    _atomic_json(path / "experiment_meta.json", metadata)
    _atomic_json(path / "data_schema.json", {
        "schema_version": "udcat-frame-v1", "record_count": len(records),
        "fields": fields, "null_policy": "null means unavailable; no silent imputation",
    })
    _atomic_json(path / "summary_statistics.json", summary)
    _atomic_json(path / "anomalies.json", anomalies or {})
    csv_partial = path / "frame_log.csv.partial"
    jsonl_partial = path / "frame_log.jsonl.partial"
    with csv_partial.open("w", newline="", encoding="utf-8") as csv_handle, \
            jsonl_partial.open("w", encoding="utf-8") as jsonl_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(record)
            jsonl_handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n")
        csv_handle.flush()
        jsonl_handle.flush()
        os.fsync(csv_handle.fileno())
        os.fsync(jsonl_handle.fileno())
    os.replace(csv_partial, path / "frame_log.csv")
    os.replace(jsonl_partial, path / "frame_log.jsonl")
    return path


def _atomic_json(path: Path, payload: Any) -> None:
    """Atomically persist a JSON artifact so interrupted runs leave no false final file."""
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    with partial.open("r+b") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)

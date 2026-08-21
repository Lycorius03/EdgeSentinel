"""Analyze UDCAT experiment artifacts without touching raw records."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, pstdev


def summarize_csv(path: Path) -> dict[str, dict[str, float]]:
    """Return mean, median, standard deviation, p5 and p95 for numeric columns."""
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    result: dict[str, dict[str, float]] = {}
    for key in rows[0] if rows else []:
        values = []
        for row in rows:
            try:
                values.append(float(row[key]))
            except (TypeError, ValueError):
                values = []
                break
        if values:
            ordered = sorted(values)
            result[key] = {"mean": mean(values), "median": median(values), "std": pstdev(values),
                           "p5": ordered[max(0, int(len(ordered) * 0.05) - 1)],
                           "p95": ordered[max(0, int(len(ordered) * 0.95) - 1)]}
    return result


def detect_anomalies(path: Path) -> dict[str, list[int]]:
    """Detect gate violations and missing associations from frame CSV."""
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    return {"nis_over_gate": [int(r["frame_index"]) for r in rows if r.get("association_nis") not in ("", "None") and float(r["association_nis"]) > 5.991],
            "unassociated": [int(r["frame_index"]) for r in rows if r.get("associated") == "False"]}


def main() -> int:
    """Write summary and anomaly artifacts for a completed run."""
    parser = argparse.ArgumentParser(description="Analyze a UDCAT run directory")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    summary = summarize_csv(args.run_dir / "frame_log.csv")
    anomalies = detect_anomalies(args.run_dir / "frame_log.csv")
    (args.run_dir / "analysis_statistics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.run_dir / "analysis_anomalies.json").write_text(json.dumps(anomalies, indent=2), encoding="utf-8")
    print(f"[analysis] wrote {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

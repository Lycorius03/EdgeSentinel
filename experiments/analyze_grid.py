"""Aggregate a UDCAT experiment batch into the paper's headline tables.

Reads ``realdata_summary.jsonl`` inside an ``ExperimentBatch`` directory and
computes per-experiment, per-budget and per-scenario means/std over the full
grid, plus a budget-sensitivity check. Analysis is read-only: it never touches
the raw run directories.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

EXPERIMENTS = ["b0_blob", "b1_blob_kalman", "b2_association", "b3_identity",
               "b4_adaptive_roi", "b5_progressive_reacquisition", "full_udcat"]
METRICS = ["track_retention", "rmse_px", "lost_frame_count", "mean_compute_cost_ms",
           "mean_uncertainty", "mean_reacquisition_radius", "blank_frame_rate",
           "false_candidate_rate", "mean_reacquisition_time", "mean_value_per_ms"]
KEY = "experiment"


def _stats(values: list[float]) -> dict:
    mean = statistics.fmean(values) if values else float("nan")
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": mean, "std": sd}


def _group_table(rows: list[dict], key: str) -> dict[str, dict[str, dict]]:
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for metric in METRICS:
            value = row.get(metric)
            if value is not None:
                groups[row[key]][metric].append(float(value))
    return {name: {m: _stats(vals) for m, vals in metric_map.items()}
            for name, metric_map in groups.items()}


def _fmt(cell: dict) -> str:
    if cell["n"] == 0:
        return "-"
    return f"{cell['mean']:.3f}±{cell['std']:.3f}"


def _print_group_table(table: dict[str, dict[str, dict]], title: str,
                       order: list[str] | None = None) -> None:
    print(f"\n=== {title} ===")
    header = f"{'config':<26}" + "".join(f"{m:<24}" for m in METRICS)
    print(header)
    names = order if order is not None else sorted(table, key=lambda k: str(k))
    for name in names:
        if name not in table:
            continue
        cells = "".join(f"{_fmt(table[name].get(m, {'n': 0})):<24}" for m in METRICS)
        print(f"{name:<26}{cells}")


def analyze_batch(summary_path: Path) -> dict:
    rows = [json.loads(line) for line in summary_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"empty summary: {summary_path}")
    per_experiment = _group_table(rows, "experiment")
    per_scenario = _group_table(rows, "scenario")
    per_budget = _group_table(rows, "budget_ms")

    # Budget sensitivity: for full_udcat, does the budget change any metric?
    budget_rows = [r for r in rows if r["experiment"] == "full_udcat"]
    budget_sensitivity = {}
    for metric in METRICS:
        by_budget: dict[str, list[float]] = defaultdict(list)
        for r in budget_rows:
            value = r.get(metric)
            if value is not None:
                by_budget[str(r["budget_ms"])].append(float(value))
        budget_sensitivity[metric] = {
            budget: _stats(vals) for budget, vals in sorted(by_budget.items())
        }

    report = {
        "batch": str(summary_path),
        "rows": len(rows),
        "per_experiment": per_experiment,
        "per_scenario": per_scenario,
        "per_budget": per_budget,
        "budget_sensitivity_full_udcat": budget_sensitivity,
    }
    out = summary_path.parent / "analysis_grid_summary.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate one UDCAT experiment batch")
    parser.add_argument("batch", type=Path, help="batch directory containing realdata_summary.jsonl")
    args = parser.parse_args()
    summary_path = args.batch / "realdata_summary.jsonl"
    report = analyze_batch(summary_path)
    print(f"[analyze_grid] rows={report['rows']} -> {summary_path.parent / 'analysis_grid_summary.json'}")
    _print_group_table(report["per_experiment"], "per experiment (all budgets/scenarios/seeds/runs)",
                       EXPERIMENTS)
    _print_group_table(report["per_scenario"], "per scenario (all experiments/budgets/seeds)")
    _print_group_table(report["per_budget"], "per budget (all experiments/scenarios/seeds)")
    print("\n=== full_udcat budget sensitivity ===")
    budget_keys = sorted(report["budget_sensitivity_full_udcat"].get("track_retention", {}).keys(),
                         key=lambda b: float(b))
    for metric in METRICS:
        cells = "".join(
            f"B{float(b):g}:{_fmt(report['budget_sensitivity_full_udcat'][metric].get(b, {'n': 0}))}"
            for b in budget_keys
        )
        print(f"{metric:<26}{cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

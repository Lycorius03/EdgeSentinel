"""Audit real-device frame_log.jsonl batches: detection, candidates, loss.

Reads one or more OpenMV ``frame_log.jsonl`` files (as written by
``firmware/openmv/data_collector.py``) and reports per-batch detection rate,
mean candidates, loss-episode statistics, and a W_max calibration suggestion
from the loss-duration distribution (real-device counterpart of the audit
script run on the board).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _percentile(values: list[int], quantile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(quantile * len(ordered)))]


def audit(path: Path) -> dict:
    """Aggregate one frame_log.jsonl into detection and loss statistics."""
    frames = detected = cand_sum = cand_frames = lost_cur = max_lost = 0
    loss_episodes: list[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("detected"):
                detected += 1
                if lost_cur > 0:
                    loss_episodes.append(lost_cur)
                lost_cur = 0
            else:
                lost_cur += 1
                max_lost = max(max_lost, lost_cur)
            count = record.get("association_candidate_count")
            if count is not None:
                cand_sum += count
                cand_frames += 1
            frames += 1
    return {
        "frames": frames,
        "det_rate": detected / frames if frames else 0.0,
        "mean_candidates": cand_sum / cand_frames if cand_frames else 0.0,
        "loss_episodes": len(loss_episodes),
        "loss_p50": _percentile(loss_episodes, 0.5),
        "loss_p90": _percentile(loss_episodes, 0.9),
        "loss_p95": _percentile(loss_episodes, 0.95),
        "loss_max": max_lost,
        "w_max_suggest": _percentile(loss_episodes, 0.95),
    }


def audit_many(paths: list[Path]) -> dict[str, dict]:
    """Audit every provided JSONL path and key results by path."""
    return {str(path): audit(path) for path in paths}


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit device frame_log.jsonl batches")
    parser.add_argument("paths", nargs="+", type=Path, help="frame_log.jsonl file(s)")
    args = parser.parse_args()
    results = audit_many(args.paths)
    print(f"{'batch':<24}{'frames':>7}{'det':>8}{'cand':>7}{'loss_ep':>8}{'p90':>5}{'p95':>5}{'max':>5}{'Wmax':>6}")
    for path, row in results.items():
        print(f"{Path(path).parent.name:<24}{row['frames']:>7}{row['det_rate']:>8.3f}"
              f"{row['mean_candidates']:>7.2f}{row['loss_episodes']:>8}"
              f"{row['loss_p90']:>5}{row['loss_p95']:>5}{row['loss_max']:>5}"
              f"{row['w_max_suggest']:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

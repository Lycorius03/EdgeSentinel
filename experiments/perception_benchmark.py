"""Perception robustness benchmark over the ball_dataset static scenarios.

Runs the classical CV red-ball candidate generator (``udcat.perception``) on a
sample of real images from each of the six scenarios (occlusion, red clutter,
motion blur, scale/edge, multi-light, static reference) and reports how many
candidates are found, how large the biggest one is, and how often nothing is
found at all. This quantifies the CV observation source under each scenario.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import cv2

from udcat.perception import generate_candidates, segment_red

# Fixed HSV configuration shared by all scenarios (red double-hue band).
CONFIG = {"hsv_h_range_1": (0, 10), "hsv_h_range_2": (170, 180),
          "hsv_s_min": 60, "hsv_v_min": 60}


def benchmark(data_dir: str, sample: int, max_side: int, out_path: str) -> dict:
    """Sample images per scenario and aggregate candidate statistics."""
    rows: list[dict] = []
    for scenario_dir in sorted(Path(data_dir).glob("p[0-9]*")):
        if not scenario_dir.is_dir():
            continue
        scenario = scenario_dir.name
        images = sorted(scenario_dir.glob("*.jpg"))
        images = images[:min(sample, len(images))] if images else []
        counts: list[int] = []
        max_areas: list[float] = []
        empty = 0
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1.0:
                img = cv2.resize(img, (int(w * scale), int(h * scale)))
            candidates = generate_candidates(img, CONFIG)
            counts.append(len(candidates))
            max_areas.append(max((c.area for c in candidates), default=0.0))
            if not candidates:
                empty += 1
        rows.append({
            "scenario": scenario,
            "images": len(images),
            "mean_candidates": statistics.mean(counts) if counts else 0.0,
            "std_candidates": statistics.stdev(counts) if len(counts) > 1 else 0.0,
            "median_candidates": statistics.median(counts) if counts else 0.0,
            "mean_max_area_px": statistics.mean(max_areas) if max_areas else 0.0,
            "empty_rate": empty / len(images) if images else 1.0,
        })
    report = {"config": CONFIG, "scenarios": rows}
    Path(out_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Ball_dataset perception robustness benchmark")
    parser.add_argument("--data-dir", default="data/ball_dataset")
    parser.add_argument("--sample", type=int, default=30, help="images sampled per scenario")
    parser.add_argument("--max-side", type=int, default=640, help="downscale long side")
    parser.add_argument("--output", default="experiments/runs/perception_benchmark.json")
    args = parser.parse_args()
    report = benchmark(args.data_dir, args.sample, args.max_side, args.output)
    print(f"[perception] scenarios={len(report['scenarios'])} -> {args.output}")
    print(f"{'scenario':<28}{'imgs':>5}{'mean_cand':>10}{'median':>8}{'mean_max_area':>14}{'empty%':>8}")
    for row in report["scenarios"]:
        print(f"{row['scenario']:<28}{row['images']:>5}{row['mean_candidates']:>10.2f}"
              f"{row['median_candidates']:>8.1f}{row['mean_max_area_px']:>14.1f}"
              f"{row['empty_rate']:>8.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

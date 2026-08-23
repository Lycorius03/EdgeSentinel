"""Perception ablation: HSV-only vs HSV+Shape vs Multi-source (plan section 8).

Runs the tiered candidate generator over the static ball_dataset scenarios at
each verification tier and reports candidate count, empty rate, false-candidate
rate (against the proxy labels), mean quality, and processing time, so the
value of deeper multi-source verification is measurable.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2

from udcat.core.config import load_config
from udcat.perception import PerceptionTier, TieredCandidateGenerator

MODES = {
    "hsv_only": PerceptionTier.L1_COLOR,
    "hsv_shape": PerceptionTier.L2_GEOMETRY,
    "multi_source": PerceptionTier.L3_FEATURE,
}

HIT_RADIUS = 0.15  # fraction of image diagonal for a candidate to match a GT box


def _load_proxy_gt(labels_path: Path) -> dict[str, list[list[float]]]:
    """Map image name -> list of proxy GT boxes [x1, y1, x2, y2]."""
    mapping: dict[str, list[list[float]]] = {}
    if not labels_path.exists():
        return mapping
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if record.get("no_target"):
            mapping[record["image"]] = []
        else:
            mapping[record["image"]] = [box["bbox"] for box in record.get("boxes", [])]
    return mapping


def _hits(center, boxes, diagonal) -> bool:
    for box in boxes:
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        if abs(center[0] - cx) <= HIT_RADIUS * diagonal and abs(center[1] - cy) <= HIT_RADIUS * diagonal:
            return True
    return False


def benchmark(data_dir: str, labels_path: Path, sample: int, max_side: int, config: dict) -> dict:
    """Aggregate per-scenario, per-tier perception statistics."""
    generator = TieredCandidateGenerator(config)
    gt = _load_proxy_gt(labels_path)
    scenarios: dict[str, dict] = {}
    for scenario_dir in sorted(Path(data_dir).glob("p[0-9]*")):
        if not scenario_dir.is_dir():
            continue
        images = sorted(scenario_dir.glob("*.jpg"))[:sample]
        tiers_report: dict[str, dict] = {}
        for mode, tier in MODES.items():
            counts: list[int] = []
            qualities: list[float] = []
            times: list[float] = []
            false_rates: list[float] = []
            empty = 0
            for img_path in images:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w = img.shape[:2]
                scale = max_side / max(h, w)
                if scale < 1.0:
                    img = cv2.resize(img, (int(w * scale), int(h * scale)))
                    h, w = img.shape[:2]
                diagonal = (h ** 2 + w ** 2) ** 0.5
                start = time.perf_counter()
                candidates = generator.generate(img, tier)
                times.append((time.perf_counter() - start) * 1000.0)
                counts.append(len(candidates))
                if not candidates:
                    empty += 1
                    continue
                qualities.append(statistics.mean(c.quality for c in candidates))
                boxes = gt.get(f"{scenario_dir.name}/{img_path.name}")
                if boxes is not None:
                    boxes_scaled = [[b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale] for b in boxes]
                    false = sum(1 for c in candidates if not _hits(c.center, boxes_scaled, diagonal))
                    false_rates.append(false / len(candidates))
            tiers_report[mode] = {
                "images": len(images),
                "mean_candidates": statistics.mean(counts) if counts else 0.0,
                "empty_rate": empty / max(1, len(counts)),
                "mean_quality": statistics.mean(qualities) if qualities else 0.0,
                "false_candidate_rate": statistics.mean(false_rates) if false_rates else None,
                "mean_processing_time_ms": statistics.mean(times) if times else 0.0,
            }
        scenarios[scenario_dir.name] = tiers_report
    return {"scenarios": scenarios}


def main() -> int:
    parser = argparse.ArgumentParser(description="Perception tier ablation over static scenes")
    parser.add_argument("--data-dir", default="data/ball_dataset")
    parser.add_argument("--labels", default="data/ball_dataset/processed/labels.jsonl")
    parser.add_argument("--config", default="configs/thresholds.yaml")
    parser.add_argument("--sample", type=int, default=30)
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--output", default="experiments/runs/perception_ablation.json")
    args = parser.parse_args()
    config = load_config(args.config)
    report = benchmark(args.data_dir, Path(args.labels), args.sample, args.max_side, config)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[perception-ablation] -> {args.output}")
    header = f"{'scenario':<20}{'mode':<14}{'cand':>6}{'empty%':>9}{'quality':>9}{'false%':>9}{'ms':>9}"
    print(header)
    for scenario, tiers in report["scenarios"].items():
        for mode in MODES:
            row = tiers[mode]
            false = "n/a" if row["false_candidate_rate"] is None else f"{row['false_candidate_rate']:6.1%}"
            print(f"{scenario:<20}{mode:<14}{row['mean_candidates']:>6.2f}"
                  f"{row['empty_rate']:>9.1%}{row['mean_quality']:>9.3f}"
                  f"{false:>9}{row['mean_processing_time_ms']:>9.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

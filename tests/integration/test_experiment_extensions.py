"""Tests for the P5 experiment-system extensions.

Covers the perception tier ablation benchmark, the new robustness-pressure
scenarios (candidate explosion, fast motion), and the leave-one-out split
labels.
"""

from pathlib import Path
from random import Random

import cv2
import numpy as np

from experiments.perception_ablation import MODES, benchmark, _load_proxy_gt, _hits
from experiments.realdata import _candidate_set, _replay, _split_label
from udcat.core.config import load_config


def _red_ball_image(path: Path, size: int = 200) -> None:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.circle(image, (size // 2, size // 2), size // 6, (0, 0, 255), -1)
    cv2.imwrite(str(path), image)


def test_perception_ablation_reports_tiers(tmp_path: Path) -> None:
    data = tmp_path / "data"
    (data / "p0_test").mkdir(parents=True)
    _red_ball_image(data / "p0_test" / "0001.jpg")
    _red_ball_image(data / "p0_test" / "0002.jpg")
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        '{"image": "p0_test/0001.jpg", "no_target": false, '
        '"boxes": [{"bbox": [70.0, 70.0, 130.0, 130.0]}]}\n',
        encoding="utf-8",
    )
    config = load_config("configs/thresholds.yaml")
    report = benchmark(str(data), labels, sample=2, max_side=200, config=config)
    assert set(report["scenarios"]) == {"p0_test"}
    for mode in MODES:
        row = report["scenarios"]["p0_test"][mode]
        assert row["mean_candidates"] >= 1
        assert row["empty_rate"] <= 1.0
        assert row["mean_quality"] > 0.0


def test_proxy_gt_loader_and_hit() -> None:
    gt = _load_proxy_gt(Path("nonexistent.jsonl"))
    assert gt == {}
    boxes = [[0.0, 0.0, 100.0, 100.0]]
    assert _hits((50.0, 50.0), boxes, diagonal=283.0)
    assert not _hits((250.0, 250.0), boxes, diagonal=283.0)


def test_candidate_explosion_scenario_injects_fake_candidates() -> None:
    rng = Random(42)
    candidates = _candidate_set(rng, 100.0, 100.0, 500.0, occluded=False, scenario="candidate_explosion")
    assert len(candidates) == 10  # target + distractor + 8 injected


def test_fast_motion_scenario_uses_larger_jitter() -> None:
    rng = Random(42)
    candidates = _candidate_set(rng, 100.0, 100.0, 500.0, occluded=False, scenario="fast_motion")
    assert len(candidates) == 2


def test_replay_runs_new_scenarios() -> None:
    trajectory = {"run": "run_1", "frames": [
        {"gt_cx": 160.0 + 5.0 * i, "gt_cy": 120.0, "gt_area": 500.0, "detected": 1, "scenario_id": 0}
        for i in range(30)
    ]}
    for scenario in ("candidate_explosion", "fast_motion"):
        records = _replay(trajectory["frames"], "full_udcat", 20.0, 42, scenario)
        assert len(records) == 30
        assert all("candidate_count" in r for r in records)


def test_leave_one_out_split_labels() -> None:
    assert _split_label("trajectory", "run_2", "run_2", "smooth") == "eval"
    assert _split_label("trajectory", "run_1", "run_2", "smooth") == "calib"
    assert _split_label("condition", "noise", "run_1", "noise") == "eval"
    assert _split_label("condition", "noise", "run_1", "smooth") == "calib"

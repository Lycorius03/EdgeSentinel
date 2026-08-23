"""Tests for tools.parsing.reacq_analyzer: reacquisition-segment extraction."""

import json
import tempfile
from pathlib import Path

import pytest

from tools.parsing.reacq_analyzer import load_frames, lost_segments, summarize

# Stage rank matches firmware Reacquisition.stage() ordering.
STAGE_RANK = {"track": 0, "degraded": 1, "predict": 2, "local_reacq": 3,
              "regional_reacq": 4, "global_reacq": 5, "lost": 6}


def _frame(detected: int, stage: str, cx: float = 100.0, cy: float = 100.0) -> dict:
    return {
        "detected": int(detected),
        "reacquisition_stage": stage,
        "measure_cx": cx,
        "measure_cy": cy,
        "kalman_cx": cx,
        "kalman_cy": cy,
    }


def _write_jsonl(frames: list[dict]) -> str:
    path = Path(tempfile.mkstemp(suffix=".jsonl")[1])
    path.write_text("\n".join(json.dumps(f) for f in frames) + "\n", encoding="utf-8")
    return str(path)


def test_load_frames_roundtrip() -> None:
    frames = [_frame(1, "track"), _frame(0, "degraded"), _frame(1, "track")]
    loaded = load_frames(_write_jsonl(frames))
    assert len(loaded) == 3
    assert loaded[0] == frames[0]
    assert loaded[1]["detected"] == 0
    assert loaded[1]["reacquisition_stage"] == "degraded"


def test_lost_segments_finds_two_segments() -> None:
    frames = [_frame(1, "track") for _ in range(5)]
    frames += [_frame(0, "degraded"), _frame(0, "predict"),
               _frame(0, "local_reacq"), _frame(0, "regional_reacq")]
    frames += [_frame(1, "track") for _ in range(3)]
    frames += [_frame(0, "degraded") for _ in range(3)]
    frames += [_frame(1, "track")]
    segs = lost_segments(frames)
    assert len(segs) == 2
    s1, s2 = segs
    assert s1["start"] == 5 and s1["end"] == 8 and s1["duration"] == 4
    assert s1["max_stage"] == "regional_reacq"
    assert s1["recovered"] is True
    assert s2["start"] == 12 and s2["end"] == 14 and s2["duration"] == 3
    assert s2["max_stage"] == "degraded"


def test_reacq_jump_uses_measure() -> None:
    frames = [_frame(1, "track", 100.0, 100.0)]
    frames += [_frame(0, "predict") for _ in range(2)]
    frames += [_frame(1, "track", 130.0, 140.0)]
    segs = lost_segments(frames)
    assert segs[0]["reacq_jump_px"] == pytest.approx(50.0, abs=1e-6)


def test_unrecovered_segment_has_none_jump() -> None:
    frames = [_frame(1, "track", 100.0, 100.0)]
    frames += [_frame(0, "global_reacq") for _ in range(4)]
    segs = lost_segments(frames)
    assert len(segs) == 1
    assert segs[0]["recovered"] is False
    assert segs[0]["reacq_jump_px"] is None


def test_summarize_quantiles() -> None:
    frames = [_frame(1, "track", 0.0, 0.0)]
    prev = 0.0
    for d, jump in ((3, 20.0), (6, 30.0), (9, 40.0)):
        for _ in range(d):
            frames.append(_frame(0, "predict"))
        prev += jump
        frames.append(_frame(1, "track", prev, 0.0))
    s = summarize(lost_segments(frames))
    assert s["n_segments"] == 3
    assert s["n_recovered"] == 3
    assert s["p50_duration"] == 6.0
    assert s["p90_duration"] == 9.0
    assert s["p95_jump_px"] == pytest.approx(40.0, abs=1e-6)


def test_summarize_stage_counts() -> None:
    frames = [_frame(1, "track")]
    frames += [_frame(0, "regional_reacq") for _ in range(5)]
    frames += [_frame(1, "track")]
    frames += [_frame(0, "global_reacq") for _ in range(3)]
    frames += [_frame(1, "track")]
    s = summarize(lost_segments(frames))
    assert s["n_segments"] == 2
    assert s["stages_reached"]["regional_reacq"] == 1
    assert s["stages_reached"]["global_reacq"] == 1

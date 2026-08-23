"""Tests for the extended experiment headline metrics (plan section 8)."""

from experiments.runner import summarize


def _record(frame: int, lost_frames: int, candidate_count: int, rejected: int,
            value_per_ms: float = 0.0, error: float = 1.0) -> dict:
    return {
        "frame_index": frame, "lost_frames": lost_frames, "candidate_count": candidate_count,
        "candidate_rejected_count": rejected, "compute_value_per_ms": value_per_ms,
        "tracking_error_px": error, "associated": lost_frames == 0, "compute_cost_ms": 1.0,
        "uncertainty_total": 0.5, "reacquisition_radius": 5.0, "association_nis": None,
    }


def _sequence() -> list[dict]:
    # Frames 0-2 lost (no candidate), 3-5 tracked (2 cand / 1 rejected),
    # 6-8 lost again, 9 tracked. Two loss episodes of length 3.
    return [
        _record(0, 1, 0, 0, error=5.0),
        _record(1, 2, 0, 0, error=6.0),
        _record(2, 3, 0, 0, error=7.0),
        _record(3, 0, 2, 1, value_per_ms=2.0, error=1.0),
        _record(4, 0, 2, 1, value_per_ms=2.0, error=1.0),
        _record(5, 0, 2, 1, value_per_ms=2.0, error=1.0),
        _record(6, 1, 0, 0, error=8.0),
        _record(7, 2, 0, 0, error=9.0),
        _record(8, 3, 0, 0, error=9.0),
        _record(9, 0, 2, 1, value_per_ms=2.0, error=1.0),
    ]


def test_summarize_edge_metrics() -> None:
    summary = summarize(_sequence())
    assert summary["blank_frame_rate"] == 0.6
    assert summary["false_candidate_rate"] == 0.5
    assert summary["mean_reacquisition_time"] == 3.0
    assert summary["max_loss_duration"] == 3
    assert summary["candidate_explosion_rate"] == 0.0
    assert summary["mean_value_per_ms"] == 0.8  # mean over all frames (lost frames contribute 0)


def test_summarize_no_loss_sequence() -> None:
    records = [_record(i, 0, 2, 1, value_per_ms=1.0, error=0.5) for i in range(4)]
    summary = summarize(records)
    assert summary["blank_frame_rate"] == 0.0
    assert summary["mean_reacquisition_time"] == 0.0
    assert summary["max_loss_duration"] == 0
    assert summary["track_retention"] == 1.0

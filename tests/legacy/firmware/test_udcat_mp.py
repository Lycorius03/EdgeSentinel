"""Tests for the MicroPython UDCAT port and the firmware config sync."""

import math

from firmware.openmv import firmware_config as fc
from firmware.openmv import udcat_mp
from tools.deployment.check_firmware_config import check


def test_action_selector_argmax_within_budget() -> None:
    selector = udcat_mp.ActionSelector(fc.UDCAT_COSTS, fc.UDCAT_REDUCTIONS)
    decision = selector.select((0.9, 0.8, 0.8, 0.7, 0.5), 4.0)
    assert decision["cost_ms"] <= 4.0
    assert decision["action"] in udcat_mp.ComputeAction.ORDER


def test_action_selector_falls_back_when_budget_tiny() -> None:
    selector = udcat_mp.ActionSelector(fc.UDCAT_COSTS, fc.UDCAT_REDUCTIONS)
    decision = selector.select((0.9, 0.8, 0.8, 0.7, 0.5), 0.1)
    assert decision["action"] == "local"
    assert decision["cost_ms"] > 0.1


def test_action_selector_uses_uncertainty_trend() -> None:
    selector = udcat_mp.ActionSelector(fc.UDCAT_COSTS, fc.UDCAT_REDUCTIONS)
    rising = selector.select((0.5, 0.5, 0.5, 0.5, 0.5), 20.0, previous_total=0.2)
    falling = selector.select((0.5, 0.5, 0.5, 0.5, 0.5), 20.0, previous_total=0.9)
    assert rising["uncertainty"] == falling["uncertainty"]


def test_scene_uncertainty() -> None:
    assert udcat_mp.scene_uncertainty([]) == 0.0
    weak = [{"quality": 0.1} for _ in range(5)]
    strong = [{"quality": 0.9} for _ in range(5)]
    assert udcat_mp.scene_uncertainty(weak) > udcat_mp.scene_uncertainty(strong)


def test_reacquisition_stage_and_radius() -> None:
    reacq = udcat_mp.Reacquisition(lost_after=30)
    assert reacq.stage(0) == "track"
    assert reacq.stage(16) == "global_reacq"
    assert reacq.stage(30) == "lost"
    radius = reacq.radius(400.0, 20.0, 20)
    assert radius >= 2.5 * math.sqrt(400.0) + 20.0 + 6.0 * 20


def test_adaptive_gate_relaxes_and_clips() -> None:
    reacq = udcat_mp.Reacquisition()
    base = 5.991
    assert reacq.adaptive_gate(base, 0.0, 0.0, 0.0) == base
    assert reacq.adaptive_gate(base, 0.9, 0.0, 0.0) > base
    assert reacq.adaptive_gate(base, 0.9, 50.0, 0.9) <= 15.0


def test_firmware_config_matches_yaml() -> None:
    assert check("configs/thresholds.yaml") == []


def test_data_collector_uses_flat_red_threshold_and_logs_components() -> None:
    """data_collector is device-only (pyb), so guard the 2026-08-23 on-device
    bug fixes at the source level: RED_THRESH is passed flat to find_blobs
    (no double wrap that crashed detect_red_blob) and run() writes the
    recomputed uncertainty components back so u_t matches the log."""
    from pathlib import Path

    source = Path("firmware/openmv/data_collector.py").read_text(encoding="utf-8")
    assert "find_blobs([RED_THRESH]" not in source
    assert source.count("find_blobs(RED_THRESH") >= 2
    assert 'm["_u_components"] = tuple(comps)' in source
    # Raw measurement positions are logged for eps_reacq-style calibration.
    assert '"measure_cx": float(meas_cx)' in source
    assert '"measure_cy": float(meas_cy)' in source

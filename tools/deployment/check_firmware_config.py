"""Check firmware_config.py against configs/thresholds.yaml for drift.

MicroPython cannot read YAML, so firmware/openmv/firmware_config.py mirrors the
UDCAT parameter sections of thresholds.yaml. This validator flags any value
that has drifted between the two so a recalibration never silently leaves the
firmware on stale parameters.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def _check(config: dict[str, Any]) -> list[str]:
    from firmware.openmv import firmware_config as fc

    udcat = config.get("udcat", {})
    compute = udcat.get("compute", {})
    association = udcat.get("association", {})
    reacq = udcat.get("reacquisition", {})
    scene = udcat.get("scene", {})

    issues: list[str] = []
    expected = {
        "UDCAT_COSTS": compute.get("costs_ms", {}),
        "UDCAT_BUDGET_MS": float(compute.get("budget_ms", 20.0)),
        "UNCERTAINTY_WEIGHTS": tuple(compute.get("uncertainty_weights", ())),
        "DELTA_GAIN": float(compute.get("delta_gain", 0.5)),
        "SCENE_CANDIDATE_REF": float(scene.get("candidate_ref", 5.0)),
        "SCENE_WEIGHTS": tuple(scene.get("weights", ())),
        "GATE_THRESHOLD": float(association.get("gate_threshold", 5.991)),
        "MEASUREMENT_VAR": float(association.get("measurement_var", 8.0)),
        "REACQ_THRESHOLDS": tuple(reacq.get("stage_thresholds", ())),
        "REACQ_RADIUS_GAIN": float(reacq.get("radius_gain", 2.5)),
        "REACQ_VELOCITY_GAIN": float(reacq.get("velocity_gain", 1.0)),
        "REACQ_LOST_GAIN": float(reacq.get("lost_gain", 6.0)),
        "REACQ_MAX_RADIUS": float(reacq.get("max_radius", 320.0)),
        "REACQ_LOST_AFTER": int(reacq.get("lost_after", 30)),
    }
    adaptive = association.get("adaptive_gate", {})
    expected.update({
        "GATE_K_U": float(adaptive.get("k_uncertainty", 1.0)),
        "GATE_K_V": float(adaptive.get("k_speed", 0.02)),
        "GATE_K_S": float(adaptive.get("k_scene", 1.0)),
        "GATE_TAU_MAX": float(adaptive.get("tau_max", 15.0)),
    })
    for name, value in expected.items():
        actual = getattr(fc, name, None)
        if _normalize(actual) != _normalize(value):
            issues.append(f"{name}: firmware={actual!r} yaml={value!r}")
    return issues


def _normalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return tuple(_normalize(v) for v in value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def check(config_path: str) -> list[str]:
    from udcat.core.config import load_config

    return _check(load_config(config_path))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check firmware config drift vs thresholds.yaml")
    parser.add_argument("--config", default="configs/thresholds.yaml")
    args = parser.parse_args()
    issues = check(args.config)
    if issues:
        print("[config-sync] DRIFT detected:")
        for issue in issues:
            print("  -", issue)
        return 1
    print("[config-sync] firmware_config.py matches thresholds.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())

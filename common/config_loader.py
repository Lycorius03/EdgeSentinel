# common.config_loader - YAML configuration loader with default fallback for EdgeSentinel
import os
from pathlib import Path
from typing import Any, Dict
import yaml


_DEFAULT_CONFIG: Dict[str, Any] = {
    "perception": {
        "backend": "styoloxn",
        "confidence_threshold": 0.2,
        "candidate_conf_threshold": 0.6,
        "candidate_area_min": 100,
        "candidate_area_max": 20000,
    },
    "cv_supplement": {
        "mode": "color",
        "roi_size": 40,
        "hsv_h_range_1": [0, 10],
        "hsv_h_range_2": [350, 360],
        "hsv_s_min": 0.4,
        "hsv_v_min": 0.3,
        "morph_open_kernel": 3,
        "morph_close_kernel": 5,
    },
    "tracking": {
        "adaptive_noise": True,
        "k_R": 2.0,
        "R_base": 8.0,
        "Q_diag": [0.1, 0.1, 0.5, 0.5],
        "P_initial_diag": [100.0, 100.0, 10.0, 10.0],
    },
    "control": {
        "K_base": 1.0,
        "area_ref": 5000,
        "g_min": 0.3,
        "g_max": 3.0,
    },
    "symbolic": {
        "alpha": 0.6,
        "beta": 0.5,
        "J_max": 60,
        "W_max": 5,
        "eps_reacq": 20,
        "W_obs": 3,
        "W_confirm": 3,
        "position_boundaries": [-160, -80, -20, 20, 80, 160],
        "area_boundaries": [0, 500, 1500, 4000, 8000, 20000],
        "delta_p_stable": 5,
        "delta_p_drift": 15,
        "delta_p_jump": 40,
        "delta_a_stable": 0.1,
        "delta_a_grow": 0.3,
        "delta_a_shrink": 0.3,
        "delta_a_burst": 0.6,
    },
    "decision": {
        "conf_threshold_low": 0.2,
        "conf_threshold_mid": 0.5,
    },
    "apf": {
        "attractive_gain": 1.0,
        "repulsive_gain": 100.0,
        "influence_distance": 50.0,
    },
    "distillation": {
        "teacher_model": "data/teacher/yolo12x.pt",
        "teacher_backend": "yolo",
        "teacher_imgsz": 640,
        "teacher_conf_high": 0.75,
        "teacher_conf_low": 0.50,
        "color_high": 0.80,
        "color_low": 0.60,
        "weight_floor": 0.10,
        "hard_neg_sampling_ratio": 0.5,
        "hard_neg_loss_weight": 0.5,
        "background_loss_weight": 0.3,
        "max_infer_side": 1600,
        "split_ratios": [0.7, 0.15, 0.15],
        "duplicate_hash_threshold": 0.92,
        "seed": 42,
    },
    "hybrid": {
        "schedule": "trigger",
        "nn_period_ms": 700,
        "nn_min_gap_ms": 400,
        "roi_pad": 1.5,
        "roi_min": 24,
        "cv_conf_min": 0.35,
        "cv_conf_fail_frames": 3,
        "nn_miss_max": 2,
        "v2_triggers": False,
    },
}

_project_root: Path = Path(__file__).parent.parent
DEFAULT_CONFIG_PATH: Path = _project_root / "configs" / "thresholds.yaml"


def load_config(config_path: str = None) -> Dict[str, Any]:
    # Load configuration from YAML file, merging with defaults (user values override defaults)
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    config = _deep_copy_dict(_DEFAULT_CONFIG)

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        _deep_merge(config, user_config)

    return config


def _deep_merge(base: dict, override: dict) -> None:
    # Recursively merge override dict into base dict in-place
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _deep_copy_dict(d: dict) -> dict:
    # Recursive deep copy of a dict
    result = {}
    for key, value in d.items():
        if isinstance(value, dict):
            result[key] = _deep_copy_dict(value)
        elif isinstance(value, list):
            result[key] = list(value)
        else:
            result[key] = value
    return result

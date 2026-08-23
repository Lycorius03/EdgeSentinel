"""Tests for the tiered multi-source perception pipeline (UDCAT contribution 2).

Covers the unified candidate contract z_i = (x, y, w, h, q, phi), the
PerceptionSource abstraction, the L1/L2/L3 progressive verification tiers,
and the compute-action to perception-tier bridge.
"""

import cv2
import numpy as np

from udcat.association import Candidate
from udcat.perception import (
    ColorSource,
    FeatureSource,
    GeometrySource,
    PerceptionTier,
    TieredCandidateGenerator,
    generate_candidates_tiered,
    tier_for_action,
)

CONFIG = {
    "cv_supplement": {
        "hsv_h_range_1": (0, 10),
        "hsv_h_range_2": (170, 180),
        "hsv_s_min": 40,
        "hsv_v_min": 40,
    },
    "perception": {
        "levels": {
            "l1_color": {"min_area": 50, "cost_ms": 1.0},
            "l2_geometry": {"min_circularity": 0.6, "aspect_ratio_range": [0.6, 1.4], "cost_ms": 2.0},
            "l3_feature": {"color_weight": 0.5, "shape_weight": 0.5, "cost_ms": 4.0},
        },
        "action_tiers": {
            "local": "l1_color",
            "expanded": "l1_color",
            "enhanced": "l2_geometry",
            "global": "l3_feature",
        },
    },
}


def _red_circle(size: tuple[int, int] = (80, 80), center: tuple[int, int] = (40, 40), radius: int = 15) -> np.ndarray:
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    cv2.circle(image, center, radius, (0, 0, 255), -1)
    return image


def _red_rectangle(size: tuple[int, int] = (80, 80), rect: tuple[int, int, int, int] = (10, 10, 60, 12)) -> np.ndarray:
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    x, y, w, h = rect
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), -1)
    return image


def test_candidate_contract_includes_bbox_quality_and_phi() -> None:
    """z_i = (x, y, w, h, q, phi): bbox and quality default but are settable."""
    plain = Candidate((1.0, 2.0), 100.0, 0.8, 0.9)
    assert plain.width == 0.0
    assert plain.height == 0.0
    assert plain.quality == 0.5
    detailed = Candidate((1.0, 2.0), 100.0, 0.8, 0.9, width=10.0, height=12.0, quality=0.9)
    assert detailed.width == 10.0
    assert detailed.height == 12.0
    assert detailed.quality == 0.9


def test_color_source_finds_red_blob_with_geometry() -> None:
    candidates = ColorSource(CONFIG).detect(_red_circle())
    assert len(candidates) == 1
    candidate = candidates[0]
    assert abs(candidate.center[0] - 40) < 1e-6
    assert abs(candidate.center[1] - 40) < 1e-6
    assert candidate.area > 0
    assert candidate.width > 0 and candidate.height > 0
    assert candidate.color > 0.5
    assert candidate.quality > 0.0


def test_color_source_empty_when_no_red() -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    assert ColorSource(CONFIG).detect(image) == []


def test_color_source_honors_min_area() -> None:
    assert ColorSource(CONFIG).detect(_red_circle(radius=3)) == []


def test_geometry_source_filters_non_circular_and_sets_quality() -> None:
    image = _red_circle()
    raw = ColorSource(CONFIG).detect(image)
    refined = GeometrySource(CONFIG).detect(image, candidates=raw)
    assert len(refined) == 1
    assert refined[0].shape > 0.6
    assert refined[0].quality >= refined[0].color


def test_geometry_source_drops_elongated_rectangle() -> None:
    image = _red_rectangle()
    raw = ColorSource(CONFIG).detect(image)
    assert raw[0].shape < 0.6
    assert GeometrySource(CONFIG).detect(image, candidates=raw) == []


def test_feature_source_fills_color_shape_and_signature() -> None:
    image = _red_circle()
    raw = ColorSource(CONFIG).detect(image)
    refined = FeatureSource(CONFIG).detect(image, candidates=raw)
    assert len(refined) == 1
    candidate = refined[0]
    assert 0.5 < candidate.color <= 1.0
    assert candidate.shape > 0.6
    assert candidate.signature == candidate.color


def test_generator_tier_selects_verification_depth() -> None:
    image = _red_circle()
    generator = TieredCandidateGenerator(CONFIG)
    l1 = generator.generate(image, PerceptionTier.L1_COLOR)
    assert generator.last_tier is PerceptionTier.L1_COLOR
    l3 = generator.generate(image, PerceptionTier.L3_FEATURE)
    assert generator.last_tier is PerceptionTier.L3_FEATURE
    assert l3[0].quality > l1[0].quality


def test_generator_removes_shape_distractor_at_deeper_tier() -> None:
    image = _red_circle()
    cv2.rectangle(image, (60, 30), (90, 38), (0, 0, 255), -1)
    generator = TieredCandidateGenerator(CONFIG)
    l1 = generator.generate(image, PerceptionTier.L1_COLOR)
    assert len(l1) == 2
    l3 = generator.generate(image, PerceptionTier.L3_FEATURE)
    assert len(l3) == 1
    assert abs(l3[0].center[0] - 40) < 1e-6
    assert abs(l3[0].center[1] - 40) < 1e-6


def test_generate_candidates_tiered_convenience() -> None:
    image = _red_circle()
    candidates = generate_candidates_tiered(image, CONFIG, PerceptionTier.L3_FEATURE)
    assert len(candidates) == 1
    assert candidates[0].quality > 0.5


def test_tier_for_action_maps_compute_actions() -> None:
    from udcat.compute import ComputeAction

    assert tier_for_action(ComputeAction.LOCAL, CONFIG) is PerceptionTier.L1_COLOR
    assert tier_for_action(ComputeAction.EXPANDED, CONFIG) is PerceptionTier.L1_COLOR
    assert tier_for_action(ComputeAction.ENHANCED, CONFIG) is PerceptionTier.L2_GEOMETRY
    assert tier_for_action(ComputeAction.GLOBAL, CONFIG) is PerceptionTier.L3_FEATURE


def test_generator_builds_from_project_thresholds() -> None:
    """The thresholds.yaml perception section is actually consumed."""
    from udcat.compute import ComputeAction
    from udcat.core.config import load_config

    config = load_config("configs/thresholds.yaml")
    generator = TieredCandidateGenerator(config)
    assert generator.generate(_red_circle(), PerceptionTier.L3_FEATURE)[0].quality > 0.5
    assert tier_for_action(ComputeAction.GLOBAL, config) is PerceptionTier.L3_FEATURE


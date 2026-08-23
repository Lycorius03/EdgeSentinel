"""Multi-source perception sources with progressive verification tiers.

Each source shares the ``(image, roi, candidates)`` contract so the generator
can chain them: L1 color screening, L2 geometric verification, and L3 per-box
multi-evidence scoring.  This implements ``P(I_t, a_t) -> {z_1 .. z_n}`` with
the unified candidate contract ``z_i = (x, y, w, h, q, phi)``.
"""

from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Optional, Sequence, Tuple

import numpy as np

from udcat.association import Candidate
from udcat.perception.color_score import compute_color_score
from udcat.perception.segmentation import segment_red
from udcat.perception.shape_score import compute_shape_score
from udcat.perception.tiers import PerceptionTier

_DEFAULT_HSV = {
    "hsv_h_range_1": (0, 10),
    "hsv_h_range_2": (170, 180),
    "hsv_s_min": 100,
    "hsv_v_min": 60,
}
_DEFAULT_L1 = {"min_area": 50.0, "cost_ms": 1.0}
_DEFAULT_L2 = {"min_circularity": 0.35, "aspect_ratio_range": (0.6, 1.4), "cost_ms": 2.0}
_DEFAULT_L3 = {"color_weight": 0.5, "shape_weight": 0.5, "cost_ms": 4.0}


def _section(config: dict | None, name: str, defaults: dict) -> dict:
    """Return the nested level config with defaults applied."""
    levels = (config or {}).get("perception", {}).get("levels", {})
    base = dict(defaults)
    base.update(dict(levels.get(name, {})))
    return base


def _cv_section(config: dict | None) -> dict:
    """Return the HSV config, accepting nested ``cv_supplement`` or a flat dict."""
    cv = (config or {}).get("cv_supplement")
    return cv if cv else (config or {})


def _hsv_config(config: dict | None) -> dict:
    cv = _cv_section(config)
    return {
        "hsv_h_range_1": cv.get("hsv_h_range_1", _DEFAULT_HSV["hsv_h_range_1"]),
        "hsv_h_range_2": cv.get("hsv_h_range_2", _DEFAULT_HSV["hsv_h_range_2"]),
        "hsv_s_min": int(cv.get("hsv_s_min", _DEFAULT_HSV["hsv_s_min"])),
        "hsv_v_min": int(cv.get("hsv_v_min", _DEFAULT_HSV["hsv_v_min"])),
    }


def _hsv_thresholds(config: dict | None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the four OpenCV inRange arrays from the configured HSV band."""
    cv = _hsv_config(config)
    h1 = cv["hsv_h_range_1"]
    h2 = cv["hsv_h_range_2"]
    s_min = cv["hsv_s_min"]
    v_min = cv["hsv_v_min"]
    return (
        np.array([int(h1[0]), s_min, v_min], dtype=np.uint8),
        np.array([int(h1[1]), 255, 255], dtype=np.uint8),
        np.array([int(h2[0]), s_min, v_min], dtype=np.uint8),
        np.array([int(h2[1]), 255, 255], dtype=np.uint8),
    )


class PerceptionSource(ABC):
    """Base contract shared by every candidate source."""

    tier: PerceptionTier
    cost_ms: float

    @abstractmethod
    def detect(
        self,
        image_bgr: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
        candidates: Optional[Sequence[Candidate]] = None,
    ) -> list[Candidate]:
        """Return or refine candidate observations for the current frame."""


class ColorSource(PerceptionSource):
    """L1: HSV color screening into coarse candidate boxes."""

    def __init__(self, config: dict | None = None) -> None:
        self._hsv = _hsv_config(config)
        level = _section(config, "l1_color", _DEFAULT_L1)
        self._min_area = float(level["min_area"])
        self.tier = PerceptionTier.L1_COLOR
        self.cost_ms = float(level["cost_ms"])

    def detect(
        self,
        image_bgr: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
        candidates: Optional[Sequence[Candidate]] = None,
    ) -> list[Candidate]:
        import cv2

        mask = segment_red(image_bgr, self._hsv)
        if roi is not None:
            x, y, w, h = (int(v) for v in roi)
            roi_mask = np.zeros_like(mask)
            roi_mask[y:y + h, x:x + w] = 255
            mask = cv2.bitwise_and(mask, roi_mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self._min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            perimeter = float(cv2.arcLength(contour, True))
            circularity = 0.0 if perimeter == 0.0 else float(4.0 * np.pi * area / (perimeter * perimeter))
            moments = cv2.moments(contour)
            if moments["m00"] > 0.0:
                cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
            else:
                cx, cy = x + bw / 2.0, y + bh / 2.0
            coverage = float(np.count_nonzero(mask[y:y + bh, x:x + bw])) / max(bw * bh, 1)
            result.append(Candidate(
                (float(cx), float(cy)),
                area,
                max(0.0, min(1.0, coverage)),
                max(0.0, min(1.0, circularity)),
                width=float(bw),
                height=float(bh),
                quality=max(0.0, min(1.0, coverage)),
            ))
        return sorted(result, key=lambda c: c.area, reverse=True)


class GeometrySource(PerceptionSource):
    """L2: geometric verification (circularity and aspect ratio)."""

    def __init__(self, config: dict | None = None) -> None:
        level = _section(config, "l2_geometry", _DEFAULT_L2)
        self._min_circularity = float(level["min_circularity"])
        low, high = level["aspect_ratio_range"]
        self._aspect_low = float(low)
        self._aspect_high = float(high)
        self.tier = PerceptionTier.L2_GEOMETRY
        self.cost_ms = float(level["cost_ms"])

    def detect(
        self,
        image_bgr: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
        candidates: Optional[Sequence[Candidate]] = None,
    ) -> list[Candidate]:
        if not candidates:
            return []
        result = []
        for candidate in candidates:
            aspect = candidate.width / max(candidate.height, 1e-6)
            if candidate.shape < self._min_circularity or not (self._aspect_low <= aspect <= self._aspect_high):
                continue
            quality = max(0.0, min(1.0, 0.5 * candidate.color + 0.5 * candidate.shape))
            result.append(replace(candidate, quality=quality))
        return result


class FeatureSource(PerceptionSource):
    """L3: per-box color and shape scoring with an identity signature."""

    def __init__(self, config: dict | None = None) -> None:
        level = _section(config, "l3_feature", _DEFAULT_L3)
        self._color_weight = float(level["color_weight"])
        self._shape_weight = float(level["shape_weight"])
        self._lower1, self._upper1, self._lower2, self._upper2 = _hsv_thresholds(config)
        self.tier = PerceptionTier.L3_FEATURE
        self.cost_ms = float(level["cost_ms"])

    def detect(
        self,
        image_bgr: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
        candidates: Optional[Sequence[Candidate]] = None,
    ) -> list[Candidate]:
        if not candidates:
            return []
        result = []
        for candidate in candidates:
            bbox = (
                candidate.center[0] - candidate.width / 2.0,
                candidate.center[1] - candidate.height / 2.0,
                candidate.center[0] + candidate.width / 2.0,
                candidate.center[1] + candidate.height / 2.0,
            )
            color = compute_color_score(
                image_bgr, bbox, lower1=self._lower1, upper1=self._upper1,
                lower2=self._lower2, upper2=self._upper2,
            )
            shape = compute_shape_score(image_bgr, bbox)
            quality = max(0.0, min(1.0, self._color_weight * color + self._shape_weight * shape))
            result.append(replace(candidate, color=color, shape=shape, signature=color, quality=quality))
        return result

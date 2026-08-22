# cv_supplement.area_estimator: Classical CV area estimation pipeline orchestrator (ColorSegmenter -> MorphologyOperator -> ContourExtractor) with Canny edge-detection fallback, supplementing ST-YOLOXn output on STM32H743II 480MHz.
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from udcat.core.constants import DEFAULT_ROI_SIZE, RED_HSV_RANGE_1, RED_HSV_RANGE_2
from udcat.core.types import AreaEstimate
from udcat.perception.color_segmenter import ColorSegmenter
from udcat.perception.contour_extractor import ContourExtractor
from udcat.perception.morphology import MorphologyOperator


# Default HSV ranges in OpenCV format (H=[0,180], S=[0,255], V=[0,255])
_DEFAULT_HSV_RANGES: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = [
    RED_HSV_RANGE_1,
    RED_HSV_RANGE_2,
]

# Default config values
_DEFAULT_ROI_SIZE: int = DEFAULT_ROI_SIZE  # 40
_DEFAULT_OPEN_KERNEL: int = 3
_DEFAULT_CLOSE_KERNEL: int = 5
# Mask ratio threshold below which we trigger fallback
_FALLBACK_RATIO_THRESHOLD: float = 0.05
# Canny edge detection thresholds for fallback mode
_CANNY_LOW: int = 50
_CANNY_HIGH: int = 150


class AreaEstimator:
    # Orchestrates the CV supplement pipeline: crop ROI around center -> HSV color segmentation -> morphological open+close cleanup -> contour extraction (largest) -> area computation; falls back to edge-based detection when mask_ratio < 0.05.

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        # Initialize pipeline with optional config dict (keys under 'cv_supplement': roi_size, hsv_h_range_1/2, hsv_s_min, hsv_v_min, morph_open/close_kernel); defaults for red color detection if None.
        cv_cfg: Dict[str, Any] = {}
        if config is not None:
            cv_cfg = config.get("cv_supplement", {})

        self.roi_size: int = cv_cfg.get("roi_size", _DEFAULT_ROI_SIZE)
        self.open_kernel: int = cv_cfg.get("morph_open_kernel", _DEFAULT_OPEN_KERNEL)
        self.close_kernel: int = cv_cfg.get("morph_close_kernel", _DEFAULT_CLOSE_KERNEL)
        # 边缘兜底魔法数收编（2026-08-22）：config 可覆盖，默认保持原工程值
        self.fallback_ratio_threshold: float = cv_cfg.get("fallback_ratio_threshold",
                                                          _FALLBACK_RATIO_THRESHOLD)
        self.canny_low: int = cv_cfg.get("canny_low", _CANNY_LOW)
        self.canny_high: int = cv_cfg.get("canny_high", _CANNY_HIGH)

        # Build HSV ranges from config if provided, else use defaults
        hsv_ranges = self._build_hsv_ranges(cv_cfg)

        self.color_segmenter = ColorSegmenter(hsv_ranges=hsv_ranges)
        self.contour_extractor = ContourExtractor()
        self.morphology = MorphologyOperator()

    # --- Public API ---

    def estimate(
        self,
        image_bgr: np.ndarray,
        center_point: Tuple[int, int],
        bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        # Run full pipeline; if bbox=(x1,y1,x2,y2) provided, use it as ROI instead of fixed-size window. Returns (area_pixels, debug_info).
        if bbox is not None:
            est = self._estimate_from_bbox(image_bgr, bbox)
        else:
            est = self.estimate_full(image_bgr, center_point)
        debug: Dict[str, Any] = {
            "mask_ratio": est.mask_ratio,
            "contour_count": est.contour_count,
            "circularity": est.circularity,
            "centroid": (est.centroid_x, est.centroid_y),
            "degraded": est.degraded,
        }
        return est.area_pixels, debug

    def _estimate_from_bbox(
        self,
        image_bgr: np.ndarray,
        bbox: Tuple[float, float, float, float],
    ) -> AreaEstimate:
        # Use network bbox as ROI — crop, run HSV segmentation, compare CV area with bbox area. Bbox in (x1,y1,x2,y2) image pixel coordinates (320x240 space).
        h, w = image_bgr.shape[:2]
        x1 = int(np.clip(bbox[0], 0, w - 1))
        y1 = int(np.clip(bbox[1], 0, h - 1))
        x2 = int(np.clip(bbox[2], 0, w - 1))
        y2 = int(np.clip(bbox[3], 0, h - 1))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if x2 <= x1 or y2 <= y1:
            return AreaEstimate(area_pixels=0, center=(cx, cy), mask_ratio=0.0,
                                contour_count=0, circularity=0.0,
                                centroid_x=0, centroid_y=0, degraded=True, fallback_used=True)

        roi = image_bgr[y1:y2, x1:x2]
        mask = self.color_segmenter.segment(roi)
        mask_ratio = float(np.count_nonzero(mask)) / max(mask.size, 1)
        degraded, fallback_used = False, False

        if mask_ratio >= self.fallback_ratio_threshold:
            mask = self.morphology.clean(mask, self.open_kernel, self.close_kernel)
        else:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, self.canny_low, self.canny_high)
            kernel = self.morphology.get_kernel(3)
            mask = cv2.dilate(edges, kernel, iterations=1)
            degraded, fallback_used = True, True

        contours = self.contour_extractor.extract(mask)
        largest = self.contour_extractor.find_largest(contours)
        if largest is not None and len(contours) > 0:
            area_pixels = int(cv2.contourArea(largest))
            circ = self.contour_extractor.circularity(largest)
            c_cx, c_cy = self.contour_extractor.largest_centroid(largest)
            # Offset centroid to full-image coordinates
            c_cx += x1; c_cy += y1
        else:
            area_pixels, circ, c_cx, c_cy = 0, 0.0, 0, 0

        return AreaEstimate(area_pixels=area_pixels, center=(cx, cy),
                            mask_ratio=mask_ratio, contour_count=len(contours),
                            circularity=circ, centroid_x=c_cx, centroid_y=c_cy,
                            degraded=degraded, fallback_used=fallback_used)

    def estimate_full(
        self,
        image_bgr: np.ndarray,
        center_point: Tuple[int, int],
    ) -> AreaEstimate:
        # Run full pipeline returning complete AreaEstimate dataclass with degradation fallback: if color mask too sparse, Canny edge detection on ROI instead.
        cx, cy = center_point

        # Step 1: Segment ROI by color
        mask = self.color_segmenter.segment_roi(image_bgr, (cx, cy), self.roi_size)
        mask_ratio = self.color_segmenter.compute_mask_ratio(mask, self.roi_size)
        degraded = False
        fallback_used = False

        # Step 2: Check if color segmentation succeeded
        if mask_ratio >= self.fallback_ratio_threshold:
            # Primary path: morphological cleanup
            mask = self.morphology.clean(mask, self.open_kernel, self.close_kernel)
        else:
            # Degradation fallback: edge-based contour detection
            degraded = True
            fallback_used = True
            mask = self._fallback_edge_detect(image_bgr, (cx, cy))

        # Step 3: Extract contours
        contours = self.contour_extractor.extract(mask)
        largest = self.contour_extractor.find_largest(contours)

        if largest is not None and len(contours) > 0:
            area_pixels = int(cv2.contourArea(largest))
            circ = self.contour_extractor.circularity(largest)
            cx_c, cy_c = self.contour_extractor.largest_centroid(largest)
        else:
            area_pixels = 0
            circ = 0.0
            cx_c, cy_c = 0, 0

        return AreaEstimate(
            area_pixels=area_pixels,
            center=(cx, cy),
            mask_ratio=mask_ratio,
            contour_count=len(contours),
            circularity=circ,
            centroid_x=cx_c,
            centroid_y=cy_c,
            degraded=degraded,
            fallback_used=fallback_used,
        )

    # --- Internal helpers ---

    def _fallback_edge_detect(
        self,
        image_bgr: np.ndarray,
        center: Tuple[int, int],
    ) -> np.ndarray:
        # Edge-based fallback: grayscale ROI -> Canny edges -> dilate to bridge gaps -> embed into roi_size x roi_size binary mask.
        h, w = image_bgr.shape[:2]
        cx, cy = center
        half = self.roi_size // 2

        # Clamp ROI to image bounds
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, cx + half)
        y2 = min(h, cy + half)

        roi = image_bgr[y1:y2, x1:x2]

        # Convert to grayscale and run Canny
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, self.canny_low, self.canny_high)

        # Dilate edges to bridge small gaps
        kernel = self.morphology.get_kernel(3)
        dilated = cv2.dilate(edges, kernel, iterations=1)

        # Embed into full roi_size x roi_size mask
        mask_full = np.zeros((self.roi_size, self.roi_size), dtype=np.uint8)
        pad_left = max(0, half - cx)
        pad_top = max(0, half - cy)
        crop_h, crop_w = dilated.shape
        mask_full[pad_top:pad_top + crop_h, pad_left:pad_left + crop_w] = dilated

        return mask_full

    def _build_hsv_ranges(
        self,
        cv_cfg: Dict[str, Any],
    ) -> List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
        # Build HSV range list from config (H=[0,360], S=[0,1], V=[0,1]) converted to OpenCV native H=[0,180], S=[0,255], V=[0,255]; extract raw config values from cv_cfg.
        h1 = cv_cfg.get("hsv_h_range_1", [0, 10])
        h2 = cv_cfg.get("hsv_h_range_2", [350, 360])
        s_min = float(cv_cfg.get("hsv_s_min", 0.4))
        v_min = float(cv_cfg.get("hsv_v_min", 0.3))

        # Convert to OpenCV ranges
        def _to_cv(h_deg: int) -> int:
            return int(h_deg // 2)  # 360 -> 180

        s_cv = int(np.clip(s_min, 0.0, 1.0) * 255)
        v_cv = int(np.clip(v_min, 0.0, 1.0) * 255)
        s_max = 255
        v_max = 255

        ranges: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = [
            (
                (_to_cv(int(h1[0])), s_cv, v_cv),
                (_to_cv(int(h1[1])), s_max, v_max),
            ),
            (
                (_to_cv(int(h2[0])), s_cv, v_cv),
                (_to_cv(int(h2[1])), s_max, v_max),
            ),
        ]
        return ranges

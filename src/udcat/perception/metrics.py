# cv_supplement.metrics: Data collector for classic CV supplement module metrics (HSV segmentation, contour analysis, area estimation) - EdgeSentinel, 2026-07-21
from typing import Any, Dict, Optional

from udcat.core.data_collector import BaseDataCollector

_NS = "cv_supplement"


class CVSupplementMetrics(BaseDataCollector):
    # Collects per-frame CV supplement metrics with cv_supplement_ namespace.

    def __init__(self) -> None:
        self._data: Dict[str, Optional[Any]] = {
            "enabled": None,
            "mode": None,
            "processing_time_ms": None,
            "roi_x": None,
            "roi_y": None,
            "roi_w": None,
            "roi_h": None,
            "hsv_mask_ratio": None,
            "hsv_h_median": None,
            "hsv_s_mean": None,
            "hsv_v_mean": None,
            "contour_count": None,
            "largest_contour_area_px": None,
            "largest_contour_perimeter_px": None,
            "largest_contour_circularity": None,
            "estimated_area_px": None,
        }

    # ------------------------------------------------------------------
    def update(self, **kwargs: Any) -> None:
        # Store latest CV supplement metric values. Only keys that match the defined fields are accepted; unrecognised keys are silently ignored.
        for key, value in kwargs.items():
            if key in self._data:
                self._data[key] = value

    # ------------------------------------------------------------------
    def collect(self) -> Dict[str, Any]:
        # Return a flat dict with cv_supplement_-prefixed keys, e.g. {"cv_supplement_enabled": True, ...}
        return {f"{_NS}_{k}": v for k, v in self._data.items()}

    # ------------------------------------------------------------------
    def reset(self) -> None:
        # Clear all stored metrics back to None.
        for key in self._data:
            self._data[key] = None

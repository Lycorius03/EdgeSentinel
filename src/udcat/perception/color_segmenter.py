# HSV color-based segmentation producing binary masks for target colors via multi-range HSV matching (e.g., red wrapping around H=0/180).
from typing import List, Tuple

import cv2
import numpy as np

from udcat.core.constants import RED_HSV_RANGE_1, RED_HSV_RANGE_2


class ColorSegmenter:
    # HSV color-based segmentation with support for multiple HSV range masks.

    # Default HSV ranges for red color — two ranges to wrap H=0/180 in OpenCV
    _DEFAULT_RANGES: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = [
        RED_HSV_RANGE_1,   # ((0, 40, 30), (10, 255, 255))
        RED_HSV_RANGE_2,   # ((170, 40, 30), (180, 255, 255))
    ]

    def __init__(
        self,
        hsv_ranges: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = None,
    ) -> None:
        # Initialize with target HSV ranges (list of (lower, upper) HSV tuples; defaults to red-color dual-range).
        if hsv_ranges is None:
            self.hsv_ranges = list(self._DEFAULT_RANGES)
        else:
            self.hsv_ranges = list(hsv_ranges)

    def segment(self, image_bgr: np.ndarray) -> np.ndarray:
        # Segment the full BGR image into a binary mask and return uint8 mask with values 0 or 255.
        # Convert BGR to HSV
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        # Combine masks across all configured HSV ranges
        combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in self.hsv_ranges:
            lower_arr = np.array(lower, dtype=np.uint8)
            upper_arr = np.array(upper, dtype=np.uint8)
            mask = cv2.inRange(hsv, lower_arr, upper_arr)
            cv2.bitwise_or(combined, mask, dst=combined)

        return combined

    def segment_roi(
        self,
        image_bgr: np.ndarray,
        center: Tuple[int, int],
        roi_size: int,
    ) -> np.ndarray:
        # Segment only within a square ROI around the given center point, clamped to image boundaries, returning a padded binary mask.
        h, w = image_bgr.shape[:2]
        cx, cy = center
        half = roi_size // 2

        # Compute ROI bounds, clamped to image edges
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, cx + half)
        y2 = min(h, cy + half)

        # Crop the ROI from the image
        roi = image_bgr[y1:y2, x1:x2]

        # Segment within the ROI
        mask_crop = self.segment(roi)

        # Embed cropped result into a full roi_size x roi_size mask
        mask_full = np.zeros((roi_size, roi_size), dtype=np.uint8)

        # Calculate where the crop sits inside the full-size mask
        pad_left = max(0, half - cx)
        pad_top = max(0, half - cy)

        crop_h, crop_w = mask_crop.shape
        mask_full[pad_top:pad_top + crop_h, pad_left:pad_left + crop_w] = mask_crop

        return mask_full

    def compute_mask_ratio(self, mask: np.ndarray, roi_size: int) -> float:
        # Compute the ratio of white (255) pixels to total ROI area, returning a float in [0.0, 1.0].
        total = roi_size * roi_size
        if total == 0:
            return 0.0
        # Count non-zero pixels (255 values)
        white_count = int(np.count_nonzero(mask))
        return white_count / float(total)

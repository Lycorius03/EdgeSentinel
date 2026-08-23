# candidate_filter/color_score.py — Stage B: HSV color proportion continuous scoring
# Computes the fraction of pixels within a candidate bbox ROI that fall in the target HSV range.
# Output is a continuous score in [0,1] — NOT a hard pass/fail.
# Red ball HSV thresholds: H∈[0°,10°]∪[350°,360°], S>0.4, V>0.3 (OpenCV 180/255/255 scale).
# To be calibrated against red ball dataset.
from typing import Optional, Tuple

import cv2
import numpy as np


# HSV thresholds aligned to thresholds.yaml cv_supplement (2026-08-23 标定值 40/40)
_DEFAULT_LOWER_1 = np.array([0, 40, 40])
_DEFAULT_UPPER_1 = np.array([10, 255, 255])
_DEFAULT_LOWER_2 = np.array([170, 40, 40])
_DEFAULT_UPPER_2 = np.array([180, 255, 255])


def compute_color_score(
    image_bgr: np.ndarray,
    bbox: Tuple[float, float, float, float],
    lower1: Optional[np.ndarray] = None,
    upper1: Optional[np.ndarray] = None,
    lower2: Optional[np.ndarray] = None,
    upper2: Optional[np.ndarray] = None,
) -> float:
    # Compute fraction of pixels inside bbox that match the target HSV color. bbox = (x1, y1, x2, y2) in image pixel coords. Returns float in [0,1]; higher = more color match.
    l1 = lower1 if lower1 is not None else _DEFAULT_LOWER_1
    u1 = upper1 if upper1 is not None else _DEFAULT_UPPER_1
    l2 = lower2 if lower2 is not None else _DEFAULT_LOWER_2
    u2 = upper2 if upper2 is not None else _DEFAULT_UPPER_2
    h, w = image_bgr.shape[:2]
    x1 = int(np.clip(bbox[0], 0, w - 1))
    y1 = int(np.clip(bbox[1], 0, h - 1))
    x2 = int(np.clip(bbox[2], 0, w - 1))
    y2 = int(np.clip(bbox[3], 0, h - 1))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = image_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, l1, u1)
    mask2 = cv2.inRange(hsv, l2, u2)
    mask = cv2.bitwise_or(mask1, mask2)
    return float(np.count_nonzero(mask)) / max(mask.size, 1)

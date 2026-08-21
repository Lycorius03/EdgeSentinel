# candidate_filter/shape_score.py — Stage C: contour circularity + w/h ratio continuous scoring
# Computes geometric shape features within a candidate bbox ROI.
# Circularity = 4π·area/perimeter² (1.0=perfect circle)
# Aspect ratio = w/h (1.0=square/circle)
# Combined into a single continuous shape_score ∈ [0,1].
# To be calibrated against red ball dataset.
from typing import Optional, Tuple

import cv2
import numpy as np


# Reference anchor points (guide Section 8.2)
_DEFAULT_CIRCULARITY_REF = 0.8
_DEFAULT_ASPECT_RATIO_RANGE = (0.85, 1.15)


def compute_shape_score(
    image_bgr: np.ndarray,
    bbox: Tuple[float, float, float, float],
    circularity_ref: float = _DEFAULT_CIRCULARITY_REF,
    aspect_ratio_range: Tuple[float, float] = _DEFAULT_ASPECT_RATIO_RANGE,
) -> float:
    # Compute combined circularity + aspect ratio score for the region inside bbox. Score in [0,1]; higher = more ball-like.
    h, w = image_bgr.shape[:2]
    x1 = int(np.clip(bbox[0], 0, w - 1))
    y1 = int(np.clip(bbox[1], 0, h - 1))
    x2 = int(np.clip(bbox[2], 0, w - 1))
    y2 = int(np.clip(bbox[3], 0, h - 1))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = image_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold to find the object silhouette
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    if perimeter < 1e-6 or area < 1e-6:
        return 0.0
    # Circularity
    circ = (4.0 * np.pi * area) / (perimeter * perimeter)
    circ = float(np.clip(circ, 0.0, 1.0))
    circ_score = 1.0 - abs(circ - circularity_ref) / max(circularity_ref, 0.01)
    circ_score = float(np.clip(circ_score, 0.0, 1.0))
    # Aspect ratio from bounding rect
    rx, ry, rw_b, rh_b = cv2.boundingRect(largest)
    if rh_b < 1:
        return circ_score  # only circularity available
    aspect = rw_b / rh_b
    ar_low, ar_high = aspect_ratio_range
    if ar_low <= aspect <= ar_high:
        ar_score = 1.0
    else:
        dist = min(abs(aspect - ar_low), abs(aspect - ar_high))
        ar_score = 1.0 - min(dist / max(ar_low, 0.01), 1.0)
        ar_score = float(np.clip(ar_score, 0.0, 1.0))
    # Combined score
    return (circ_score + ar_score) / 2.0

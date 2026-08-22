# candidate_filter/cv_fallback.py — Pure CV independent candidate source (guide Section 7.5)
# Does NOT depend on network output. Runs HSV color segmentation + connected-component detection
# to generate candidate boxes independently. Feeds into Stage D/E alongside network candidates.
# Ensures candidate supply even when fine-tuned model underperforms.
from typing import List, Tuple

import cv2
import numpy as np


# Default HSV ranges for red (two wraps around 0/180 in OpenCV);
# S/V calibrated from ball_dataset (2026-08-22, multi-light low-saturation ball).
_RED_LOWER_1 = np.array([0, 40, 40])     # H=0, S=40, V=40
_RED_UPPER_1 = np.array([10, 255, 255])  # H=10
_RED_LOWER_2 = np.array([170, 40, 40])   # H=170
_RED_UPPER_2 = np.array([180, 255, 255]) # H=180
_MIN_BLOB_AREA = 50


def generate_cv_candidates(
    image_bgr: np.ndarray,
    min_area: int = _MIN_BLOB_AREA,
) -> List[Tuple[float, float, float, float]]:
    # Run pure HSV color segmentation, return candidate boxes as (cx, cy, w, h) normalized to [0,1] in image space. Returns empty list if no red blobs found.
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, _RED_LOWER_1, _RED_UPPER_1)
    mask2 = cv2.inRange(hsv, _RED_LOWER_2, _RED_UPPER_2)
    mask = cv2.bitwise_or(mask1, mask2)
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    # Find connected components
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = image_bgr.shape[:2]
    candidates: List[Tuple[float, float, float, float]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        cx = (x + bw / 2.0) / w  # normalized to [0,1]
        cy = (y + bh / 2.0) / h
        nw = bw / w
        nh = bh / h
        candidates.append((cx, cy, nw, nh))
    # Sort by area (largest first) — proxy for most likely target
    candidates.sort(key=lambda b: b[2] * b[3], reverse=True)
    return candidates

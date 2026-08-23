"""OpenCV-independent interface for target-color segmentation."""

from typing import Mapping

import numpy as np


def segment_red(image_bgr: np.ndarray, config: Mapping[str, object]) -> np.ndarray:
    """Return a binary red mask using configured OpenCV HSV thresholds."""
    import cv2

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h1 = config.get("hsv_h_range_1", (0, 10))
    h2 = config.get("hsv_h_range_2", (170, 180))
    s_min = int(config.get("hsv_s_min", 100))  # 2026-08-23 对齐 thresholds.yaml cv_supplement（真机重标定 40→100）
    v_min = int(config.get("hsv_v_min", 60))
    lower_1 = np.array([int(h1[0]), s_min, v_min], dtype=np.uint8)
    upper_1 = np.array([int(h1[1]), 255, 255], dtype=np.uint8)
    lower_2 = np.array([int(h2[0]), s_min, v_min], dtype=np.uint8)
    upper_2 = np.array([int(h2[1]), 255, 255], dtype=np.uint8)
    return cv2.bitwise_or(cv2.inRange(hsv, lower_1, upper_1), cv2.inRange(hsv, lower_2, upper_2))

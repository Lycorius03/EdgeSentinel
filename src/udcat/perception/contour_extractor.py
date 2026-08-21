# cv_supplement.contour_extractor: Contour extraction and analysis from binary masks (area, centroid, circularity, count metrics); Target MCU: STM32H743II 480MHz; EdgeSentinel system.
from typing import List, Optional, Tuple

import cv2
import numpy as np

from udcat.core.constants import EPS


class ContourExtractor:
    # Extracts and analyzes contours from binary segmentation masks.

    def extract(self, mask: np.ndarray) -> List[np.ndarray]:
        # Find all external contours in a binary mask. mask: Binary mask (H,W) uint8 values 0 or 255. Returns list of (N,1,2) int32 contours, empty if none.
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        return list(contours)

    def find_largest(self, contours: List[np.ndarray]) -> Optional[np.ndarray]:
        # Return the contour with the largest area. contours: list from extract(). Returns largest contour or None if empty.
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

    def largest_area(self, contours: List[np.ndarray]) -> float:
        # Return the area of the largest contour. contours: list from extract(). Returns area in pixels^2, or 0.0 if empty.
        largest = self.find_largest(contours)
        if largest is None:
            return 0.0
        return float(cv2.contourArea(largest))

    def largest_centroid(self, contour: np.ndarray) -> Tuple[int, int]:
        # Compute centroid via image moments. contour: (N,1,2) int32 array. Returns (cx,cy) int tuple, or (0,0) for zero area.
        moments = cv2.moments(contour)
        if abs(moments["m00"]) < EPS:
            return (0, 0)
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
        return (cx, cy)

    def circularity(self, contour: np.ndarray) -> float:
        # Compute circularity: 4*pi*area/perimeter^2. contour: (N,1,2) int32 array. Returns value in (0,1], 0 for degenerate contours; perfect circle = 1.0.
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, closed=True)
        if perimeter < EPS:
            return 0.0
        return float((4.0 * np.pi * area) / (perimeter * perimeter))

    def contour_count(self, contours: List[np.ndarray]) -> int:
        # Return the number of valid contours. contours: list from extract(). Returns integer count.
        return len(contours)

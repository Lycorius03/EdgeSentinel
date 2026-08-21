"""Generate multi-candidate observations from a classical CV mask."""

from typing import Mapping, Sequence

import numpy as np

from udcat.association import Candidate
from udcat.perception.segmentation import segment_red


def generate_candidates(
    image_bgr: np.ndarray,
    config: Mapping[str, object],
    min_area: int = 50,
) -> list[Candidate]:
    """Extract external connected components as candidate observations."""
    import cv2

    mask = segment_red(image_bgr, config)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[Candidate] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        perimeter = float(cv2.arcLength(contour, True))
        circularity = 0.0 if perimeter == 0.0 else float(4.0 * np.pi * area / perimeter**2)
        candidates.append(Candidate((x + width / 2.0, y + height / 2.0), area, 1.0, max(0.0, min(1.0, circularity))))
    return sorted(candidates, key=lambda candidate: candidate.area, reverse=True)

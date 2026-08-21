# decision.filter_roi: Layer 2 of the five-layer filter pipeline - region-of-interest check, EdgeSentinel system, 2026-07-21; ensures the detected centre point lies within the image bounds.

from typing import Any, Dict


class ROIFilter:
    # Layer 2 filter: verifies (cx, cy) is within the image frame - lightweight spatial sanity check; a detection whose centre falls outside the sensor resolution is physically impossible and indicates a corrupted or uninitialised detection.
    __slots__ = ()

    @staticmethod
    def evaluate(
        cx: float,
        cy: float,
        image_width: int = 320,
        image_height: int = 240,
    ) -> Dict[str, Any]:
        # Check whether (cx, cy) lies inside the image rectangle; cx=horizontal centre in pixels, cy=vertical centre in pixels, image_width=sensor width (default 320 QVGA), image_height=sensor height (default 240 QVGA); returns dict with passed (bool, True if within bounds) and in_roi (bool, same as passed, aliased for clarity).
        in_roi = 0 <= cx < image_width and 0 <= cy < image_height
        return {
            "passed": in_roi,
            "in_roi": in_roi,
        }

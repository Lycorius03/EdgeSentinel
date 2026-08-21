# decision.filter_distance: Layer 3 of the five-layer filter pipeline - distance estimation from area
from typing import Any, Dict


class DistanceFilter:
    # Layer 3 filter: estimates distance from bounding-box area and range-checks it (d ≈ area_ref / area_px; smaller areas map to larger distances, larger areas map to smaller distances); area_ref=reference area (px^2) numerator, min_distance=objects closer than this (metres) rejected, max_distance=objects farther than this (metres) rejected

    __slots__ = ("area_ref", "min_distance", "max_distance")

    def __init__(
        self,
        area_ref: float = 5000.0,
        min_distance: float = 0.3,
        max_distance: float = 5.0,
    ) -> None:
        # Initialise the distance filter; area_ref in square pixels (tune based on calibration data for sensor/lens), min_distance minimum acceptable distance in metres, max_distance maximum acceptable distance in metres
        self.area_ref = area_ref
        self.min_distance = min_distance
        self.max_distance = max_distance

    def evaluate(self, area_px: float) -> Dict[str, Any]:
        # Compute distance estimate and check bounds; returns dict with keys passed (bool, True if distance in range) and distance_estimate (float, proxy distance in metres), guards against division by zero / negative area
        safe_area = max(float(area_px), 1.0)
        distance_estimate = self.area_ref / safe_area

        passed = self.min_distance <= distance_estimate <= self.max_distance

        return {
            "passed": passed,
            "distance_estimate": distance_estimate,
        }

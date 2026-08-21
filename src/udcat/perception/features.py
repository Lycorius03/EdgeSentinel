"""Candidate appearance and geometry feature calculations."""

from math import exp


def appearance_score(color: float, shape: float, area: float, reference_area: float) -> float:
    """Combine color, shape, and log-area agreement into ``[0, 1]``."""
    scale = exp(-abs(__import__("math").log(max(area, 1.0) / max(reference_area, 1.0))))
    return max(0.0, min(1.0, 0.4 * color + 0.3 * shape + 0.3 * scale))

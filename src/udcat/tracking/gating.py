"""Public NIS gating primitives and compatibility helpers."""

import numpy as np

from udcat.tracking.nsa_gating import (
    CHI2_95_2DOF,
    CHI2_95_4DOF,
    gate_candidates,
    gating_margin,
    nis_array,
    nis_consistency_rate,
    nis_squared,
    normalized_margin,
    position_ellipse,
)

__all__ = [
    "CHI2_95_2DOF", "CHI2_95_4DOF", "gate_candidates", "gating_margin",
    "mahalanobis_distance", "nis_array", "nis_consistency_rate", "nis_squared",
    "normalized_margin", "position_ellipse",
]


def mahalanobis_distance(innovation: np.ndarray, covariance: np.ndarray) -> float:
    """Return squared Mahalanobis distance with pseudo-inverse stability."""
    vector = np.asarray(innovation, dtype=float)
    matrix = np.asarray(covariance, dtype=float)
    if not np.all(np.isfinite(vector)) or not np.all(np.isfinite(matrix)):
        return float("inf")
    return float(vector.T @ np.linalg.pinv(matrix) @ vector)

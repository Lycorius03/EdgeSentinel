"""Associate CV candidates with a predicted track using dynamic evidence weights."""

from dataclasses import dataclass
from math import exp, hypot
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Candidate:
    """A normalized visual candidate with bbox, quality, and heterogeneous evidence.

    The public contract follows ``z_i = (x, y, w, h, q, phi)``: ``center`` and
    ``width``/``height`` give the box, ``quality`` the candidate confidence, and
    ``(color, shape, signature)`` the phi identity evidence.
    """

    center: Tuple[float, float]
    area: float
    color: float
    shape: float
    signature: float = 0.5  # target-specific identity evidence, distinct from generic appearance
    width: float = 0.0  # bounding-box width in pixels
    height: float = 0.0  # bounding-box height in pixels
    quality: float = 0.5  # candidate quality q_i in [0, 1]


@dataclass(frozen=True)
class AssociationResult:
    """Association outcome and diagnostics."""

    candidate: Optional[Candidate]
    nis: Optional[float]
    score: float
    weights: Tuple[float, float, float, float]


class MultiCandidateAssociator:
    """Score candidates with NIS gating and uncertainty-dependent weights."""

    def __init__(self, gate_threshold: float = 5.991, measurement_var: float = 8.0) -> None:
        self.gate_threshold = float(gate_threshold)
        self.measurement_var = float(measurement_var)

    def associate(
        self,
        predicted_center: Tuple[float, float],
        position_covariance: np.ndarray,
        predicted_area: float,
        candidates: Sequence[Candidate],
        uncertainty: float,
        speed: float = 0.0,
        occluded_frames: int = 0,
        gate_threshold: float | None = None,
        identity_ref: Tuple[float, float] | None = None,
        verify_identity: bool = False,
    ) -> AssociationResult:
        """Return the best gated candidate, or an empty result.

        ``gate_threshold`` overrides the configured gate for a single call;
        progressive reacquisition passes a relaxed gate as the search expands.
        When ``verify_identity`` is set, ``identity_ref`` is the tracked
        target's (color, shape) signature and candidates whose signature
        deviates beyond tolerance are rejected, preventing a near lookalike
        from hijacking the track.
        """
        gate = self.gate_threshold if gate_threshold is None else float(gate_threshold)
        covariance = np.asarray(position_covariance, dtype=float)[:2, :2]
        innovation_covariance = covariance + np.eye(2) * self.measurement_var
        inverse = np.linalg.pinv(innovation_covariance)
        speed_factor = min(1.0, max(0.0, speed / 100.0))
        occlusion_factor = min(1.0, max(0.0, occluded_frames / 5.0))
        weights = self._weights(uncertainty, speed_factor, occlusion_factor)
        best: Optional[Tuple[float, float, Candidate]] = None
        for candidate in candidates:
            if verify_identity and identity_ref is not None:
                if abs(candidate.signature - identity_ref[0]) > 0.35 \
                        or abs(candidate.shape - identity_ref[1]) > 0.35:
                    continue
            innovation = np.asarray(candidate.center, dtype=float) - np.asarray(predicted_center)
            nis = float(innovation.T @ inverse @ innovation)
            if nis > gate:
                continue
            position_score = exp(-0.5 * nis)
            scale_score = exp(-abs(np.log(max(candidate.area, 1.0) / max(predicted_area, 1.0))))
            score = (weights[0] * position_score + weights[1] * (1.0 - nis / self.gate_threshold)
                     + weights[2] * scale_score + weights[3] * (0.5 * candidate.color + 0.5 * candidate.shape))
            if best is None or score > best[0]:
                best = (score, nis, candidate)
        if best is None:
            return AssociationResult(None, None, 0.0, weights)
        return AssociationResult(best[2], best[1], best[0], weights)

    @staticmethod
    def _weights(uncertainty: float, speed: float, occlusion: float) -> Tuple[float, float, float, float]:
        """Increase motion evidence during fast motion and reduce scale evidence during occlusion."""
        motion = 0.25 + 0.20 * speed + 0.10 * uncertainty
        scale = max(0.10, 0.25 - 0.15 * occlusion)
        position = 0.35 - 0.10 * uncertainty
        appearance = max(0.10, 1.0 - motion - scale - position)
        total = position + motion + scale + appearance
        return (position / total, motion / total, scale / total, appearance / total)

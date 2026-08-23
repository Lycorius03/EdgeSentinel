"""Scene-ambiguity uncertainty estimated from the candidate set."""

from typing import Sequence


def scene_uncertainty(
    candidates: Sequence[object],
    candidate_ref: float = 5.0,
    weights: Sequence[float] = (0.6, 0.4),
) -> float:
    """Estimate U_scene = f(N_cand, N_false) from a candidate set in ``[0, 1]``.

    The candidate-count term saturates at ``candidate_ref`` candidates and the
    false-candidate term is the share of low-quality candidates, so a scene with
    many weak lookalikes raises the scene-ambiguity component.
    """
    if not candidates:
        return 0.0
    count_term = min(1.0, len(candidates) / max(float(candidate_ref), 1.0))
    quality = [max(0.0, min(1.0, float(getattr(c, "quality", 0.5)))) for c in candidates]
    false_term = 1.0 - (sum(quality) / max(len(quality), 1))
    value = weights[0] * count_term + weights[1] * false_term
    return max(0.0, min(1.0, float(value)))

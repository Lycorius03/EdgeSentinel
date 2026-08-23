"""Tiered candidate generation bridging compute actions to perception levels."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from udcat.association import Candidate
from udcat.perception.sources import ColorSource, FeatureSource, GeometrySource
from udcat.perception.tiers import PerceptionTier

DEFAULT_ACTION_TIERS: dict[str, str] = {
    "local": "l1_color",
    "expanded": "l1_color",
    "enhanced": "l2_geometry",
    "global": "l3_feature",
}


def tier_for_action(action: object, config: dict | None = None) -> PerceptionTier:
    """Map a compute action to the perception tier it affords."""
    mapping = (config or {}).get("perception", {}).get("action_tiers", DEFAULT_ACTION_TIERS)
    key = getattr(action, "value", str(action))
    name = mapping.get(key, DEFAULT_ACTION_TIERS.get(key, "l1_color"))
    return PerceptionTier(name)


@dataclass(frozen=True)
class PerceptionResult:
    """Candidates and diagnostics for one generation call."""

    candidates: Tuple[Candidate, ...]
    tier: PerceptionTier
    processing_time_ms: float


class TieredCandidateGenerator:
    """Chain L1 -> L2 -> L3 up to the requested verification tier."""

    def __init__(self, config: dict | None = None) -> None:
        self._config = config or {}
        self._color = ColorSource(config)
        self._geometry = GeometrySource(config)
        self._feature = FeatureSource(config)
        self.last_tier: Optional[PerceptionTier] = None
        self.processing_time_ms: float = 0.0

    def generate(
        self,
        image_bgr: np.ndarray,
        tier: PerceptionTier,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> list[Candidate]:
        """Run the source chain up to ``tier`` on one frame."""
        import time

        start = time.perf_counter()
        candidates = self._color.detect(image_bgr, roi)
        if tier.rank >= PerceptionTier.L2_GEOMETRY.rank:
            candidates = self._geometry.detect(image_bgr, roi, candidates)
        if tier.rank >= PerceptionTier.L3_FEATURE.rank:
            candidates = self._feature.detect(image_bgr, roi, candidates)
        self.last_tier = tier
        self.processing_time_ms = (time.perf_counter() - start) * 1000.0
        return candidates

    def generate_for_action(
        self,
        image_bgr: np.ndarray,
        action: object,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> list[Candidate]:
        """Generate candidates at the tier afforded by the compute action."""
        return self.generate(image_bgr, tier_for_action(action, self._config), roi)

    def run(
        self,
        image_bgr: np.ndarray,
        tier: PerceptionTier,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> PerceptionResult:
        """Generate candidates and return a bundled diagnostic result."""
        candidates = self.generate(image_bgr, tier, roi)
        return PerceptionResult(tuple(candidates), tier, self.processing_time_ms)


def generate_candidates_tiered(
    image_bgr: np.ndarray,
    config: dict | None = None,
    tier: PerceptionTier = PerceptionTier.L1_COLOR,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> list[Candidate]:
    """One-shot tiered candidate generation."""
    return TieredCandidateGenerator(config).generate(image_bgr, tier, roi)

"""Classical computer-vision observation sources."""

from udcat.perception.candidates import generate_candidates
from udcat.perception.features import appearance_score
from udcat.perception.generator import (
    PerceptionResult,
    TieredCandidateGenerator,
    generate_candidates_tiered,
    tier_for_action,
)
from udcat.perception.segmentation import segment_red
from udcat.perception.sources import (
    ColorSource,
    FeatureSource,
    GeometrySource,
    PerceptionSource,
)
from udcat.perception.tiers import PerceptionTier

__all__ = [
    "appearance_score",
    "ColorSource",
    "FeatureSource",
    "generate_candidates",
    "generate_candidates_tiered",
    "GeometrySource",
    "PerceptionResult",
    "PerceptionSource",
    "PerceptionTier",
    "segment_red",
    "tier_for_action",
    "TieredCandidateGenerator",
]

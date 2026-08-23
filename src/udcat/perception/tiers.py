"""Perception verification tiers selected by the UDCAT compute policy."""

from enum import Enum


class PerceptionTier(str, Enum):
    """Ordered perception verification depth: L1 < L2 < L3."""

    L1_COLOR = "l1_color"
    L2_GEOMETRY = "l2_geometry"
    L3_FEATURE = "l3_feature"

    @property
    def rank(self) -> int:
        """Return the 1-based depth of this tier."""
        return (PerceptionTier.L1_COLOR, PerceptionTier.L2_GEOMETRY, PerceptionTier.L3_FEATURE).index(self) + 1

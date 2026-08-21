"""Uncertainty representation used by the compute policy."""

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Uncertainty:
    """Normalized uncertainty components in the range ``[0, 1]``."""

    position: float
    motion: float
    observation: float
    lost: float

    def total(self, weights: Sequence[float]) -> float:
        """Return a weighted, clipped scalar uncertainty."""
        if len(weights) != 4:
            raise ValueError("uncertainty weights must contain four values")
        values = (self.position, self.motion, self.observation, self.lost)
        return max(0.0, min(1.0, sum(float(w) * float(v) for w, v in zip(weights, values))))

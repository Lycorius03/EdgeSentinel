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
    scene: float = 0.0  # scene-ambiguity term U_t^scene

    def total(self, weights: Sequence[float]) -> float:
        """Return a weighted, clipped scalar uncertainty.

        ``weights`` may contain four or five values: a four-value vector keeps
        the pre-scene behavior (``scene`` contributes zero), while a five-value
        vector folds the scene-ambiguity term into the total.
        """
        values = (self.position, self.motion, self.observation, self.lost, self.scene)
        if len(weights) == 4:
            values = values[:4]
        elif len(weights) != 5:
            raise ValueError("uncertainty weights must contain four or five values")
        return max(0.0, min(1.0, sum(float(w) * float(v) for w, v in zip(weights, values))))

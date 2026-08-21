# Position discretizer: maps horizontal center offset (cx) to 5 spatial bins. Bins: LF (far left), LN (near left), C (center), RN (near right), RF (far right). Used as the P_t dimension in the 5D symbol tuple.

from typing import List, Union, Optional
import numpy as np
from udcat.core.types import PositionBin


class PositionDiscretizer:
    # Discretizes cx offset into 5 positional bins. Boundaries [b0..b5] partition cx space: cx<b1->LF, b1<=cx<b2->LN, b2<=cx<=b3->C, b3<cx<=b4->RN, cx>b4->RF. Default [-160,-80,-20,20,80,160] assumes QVGA frame (320px wide) with center at 0 offset. Attributes: _boundaries is a 6-element numpy array defining 5 bin edges.

    def __init__(self, boundaries: Union[List[float], np.ndarray, None] = None):
        # Initialize with optional custom boundaries. Args: boundaries is a 6-element strictly increasing sequence defining 5 bins, defaults to [-160,-80,-20,20,80,160]. Raises ValueError if boundaries has wrong length or is not strictly increasing.
        if boundaries is None:
            self._boundaries = np.array([-160, -80, -20, 20, 80, 160], dtype=np.float64)
        else:
            self._boundaries = np.asarray(boundaries, dtype=np.float64)

        if len(self._boundaries) != 6:
            raise ValueError(
                f"Position boundaries must have exactly 6 elements "
                f"(defining 5 bins), got {len(self._boundaries)}"
            )
        if not np.all(np.diff(self._boundaries) > 0):
            raise ValueError("Position boundaries must be strictly increasing")

    def discretize(self, cx: float) -> PositionBin:
        # Map a cx offset value to its position bin. Args: cx is horizontal center offset in pixels (signed, 0=frame center). Returns: PositionBin enum (LF, LN, C, RN, or RF).
        b = self._boundaries
        if cx < b[1]:
            return PositionBin.LF
        elif cx < b[2]:
            return PositionBin.LN
        elif cx <= b[3]:
            return PositionBin.C
        elif cx <= b[4]:
            return PositionBin.RN
        else:
            return PositionBin.RF

    def get_boundaries(self) -> np.ndarray:
        # Return a copy of the current 6-element boundary array.
        return self._boundaries.copy()

    def update_boundaries(self, new_boundaries: Union[List[float], np.ndarray]) -> None:
        # Replace bin boundaries (e.g., after calibration). Args: new_boundaries is a new 6-element strictly increasing boundary array. Raises ValueError if boundaries has wrong length or is not strictly increasing.
        new = np.asarray(new_boundaries, dtype=np.float64)
        if len(new) != 6:
            raise ValueError(
                f"Position boundaries must have exactly 6 elements, got {len(new)}"
            )
        if not np.all(np.diff(new) > 0):
            raise ValueError("Position boundaries must be strictly increasing")
        self._boundaries = new

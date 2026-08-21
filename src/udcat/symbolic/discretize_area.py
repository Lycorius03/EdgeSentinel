# Area discretizer: maps detected region pixel area to 5 size bins (TINY, SMALL, MED, LARGE, HUGE) — the A_t dimension in the 5D symbol tuple.

from typing import List, Union, Optional
import numpy as np
from udcat.core.types import AreaBin


class AreaDiscretizer:
    # Discretizes pixel area into 5 size bins via boundaries [b0..b5]: <b1=TINY, <b2=SMALL, <b3=MED, <b4=LARGE, >=b4=HUGE; defaults [0,500,1500,4000,8000,20000] calibrated for red-object detection at 1-5m with QVGA; _boundaries: 6-element numpy array.

    def __init__(self, boundaries: Union[List[float], np.ndarray, None] = None):
        # Initialize with optional custom 6-element strictly increasing boundaries (defaults [0,500,1500,4000,8000,20000]); raises ValueError if wrong length or not increasing.
        if boundaries is None:
            self._boundaries = np.array([0, 500, 1500, 4000, 8000, 20000], dtype=np.float64)
        else:
            self._boundaries = np.asarray(boundaries, dtype=np.float64)

        if len(self._boundaries) != 6:
            raise ValueError(
                f"Area boundaries must have exactly 6 elements "
                f"(defining 5 bins), got {len(self._boundaries)}"
            )
        if not np.all(np.diff(self._boundaries) > 0):
            raise ValueError("Area boundaries must be strictly increasing")

    def discretize(self, area_px: float) -> AreaBin:
        # Map a non-negative pixel area value to its AreaBin (TINY, SMALL, MED, LARGE, HUGE).
        b = self._boundaries
        if area_px < b[1]:
            return AreaBin.TINY
        elif area_px < b[2]:
            return AreaBin.SMALL
        elif area_px < b[3]:
            return AreaBin.MED
        elif area_px < b[4]:
            return AreaBin.LARGE
        else:
            return AreaBin.HUGE

    def get_boundaries(self) -> np.ndarray:
        # Return a copy of the current 6-element boundary array.
        return self._boundaries.copy()

    def update_boundaries(self, new_boundaries: Union[List[float], np.ndarray]) -> None:
        # Replace bin boundaries with new 6-element strictly increasing array (e.g., after calibration); raises ValueError if wrong length or not increasing.
        new = np.asarray(new_boundaries, dtype=np.float64)
        if len(new) != 6:
            raise ValueError(
                f"Area boundaries must have exactly 6 elements, got {len(new)}"
            )
        if not np.all(np.diff(new) > 0):
            raise ValueError("Area boundaries must be strictly increasing")
        self._boundaries = new

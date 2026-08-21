# Main 5D symbolization entry point. Composes PositionDiscretizer, AreaDiscretizer, and MotionDiscretizer to produce SymbolTuple = (P_t, A_t, delta_P_t, delta_A_t, D_t) from raw tracking data.

from typing import Dict, Any, Optional
import numpy as np
from udcat.core.types import (
    PositionBin, AreaBin, DeltaBin, DetectState, SymbolTuple,
)
from udcat.core.constants import EPS
from udcat.symbolic.discretize_position import PositionDiscretizer
from udcat.symbolic.discretize_area import AreaDiscretizer
from udcat.symbolic.discretize_motion import MotionDiscretizer


class Discretizer:
    # Primary 5D symbolization engine. Produces a frozen SymbolTuple per frame from raw cx, area, and detection state. Composes three sub-discretizers for spatial position, region size, and inter-frame motion. Maintains a reference to the last generated symbol for delta computation and gap filling. Typical usage: disc = Discretizer(config); symbol = disc.discretize(cx=10, area=3500, prev_cx=8, prev_area=3400, detected=True, timestamp=42)

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        # Initialize from a configuration dict. Accepts either a flat config with symbolic keys at the top level, or a nested config with a 'symbolic' section (as produced by common.config_loader.load_config). Keys used: position_boundaries (6-element list for PositionDiscretizer), area_boundaries (6-element list for AreaDiscretizer), delta_p_stable (max |delta_cx| for STABLE, default 5), delta_p_drift (max |delta_cx| for DRIFT, default 15), delta_p_jump (max |delta_cx| for JUMP, default 40), delta_a_stable (max |ratio| for STABLE, default 0.10), delta_a_burst (min |ratio| for BURST, default 0.60). Args: config -- Configuration dict (may be None for all defaults).
        if config is None:
            config = {}

        # Support both flat and nested (config["symbolic"]) layouts
        cfg = config.get("symbolic", config)

        # Position discretizer
        pos_bounds = cfg.get("position_boundaries", None)
        self._position_disc = PositionDiscretizer(
            boundaries=pos_bounds if pos_bounds is not None else None
        )

        # Area discretizer
        area_bounds = cfg.get("area_boundaries", None)
        self._area_disc = AreaDiscretizer(
            boundaries=area_bounds if area_bounds is not None else None
        )

        # Motion discretizer
        dp_thresholds = {
            "stable": cfg.get("delta_p_stable", 5),
            "drift": cfg.get("delta_p_drift", 15),
            "jump": cfg.get("delta_p_jump", 40),
        }
        da_thresholds = {
            "stable": cfg.get("delta_a_stable", 0.10),
            "burst": cfg.get("delta_a_burst", 0.60),
        }
        self._motion_disc = MotionDiscretizer(
            dp_thresholds=dp_thresholds,
            da_thresholds=da_thresholds,
        )

        # Track last symbol for delta computation and retrieval
        self._previous: Optional[SymbolTuple] = None

    def discretize(self,
                   cx: float,
                   area: int,
                   prev_cx: Optional[float],
                   prev_area: Optional[int],
                   detected: bool,
                   timestamp: int) -> SymbolTuple:
        # Produce a 5D symbol from current frame data and prior state. Args: cx -- Current frame center-x offset (pixels, signed); area -- Current frame detected region area (pixels); prev_cx -- Previous frame cx, or None if first frame / after reset; prev_area -- Previous frame area, or None if first frame / after reset; detected -- Whether the target was detected in this frame; timestamp -- Monotonically increasing integer frame index. Returns: Frozen SymbolTuple with all 5 symbolic dimensions set.

        # 1. Position bin from current cx
        pos_bin = self._position_disc.discretize(cx)

        # 2. Area bin from current area
        area_bin = self._area_disc.discretize(float(area))

        # 3. Delta-P from inter-frame position change
        if prev_cx is not None:
            abs_delta = abs(cx - prev_cx)
            delta_p = self._motion_disc.discretize_delta_p(abs_delta)
        else:
            # No prior available: assume moderate motion
            delta_p = DeltaBin.DRIFT

        # 4. Delta-A from inter-frame area change
        if prev_area is not None and prev_area > 0:
            area_ratio = (float(area) - float(prev_area)) / max(float(prev_area), 1.0)
            delta_a = self._motion_disc.discretize_delta_a(area_ratio)
        else:
            # No prior available: assume stable size
            delta_a = DeltaBin.STABLE

        # 5. Detect state
        detect_state = DetectState.DET if detected else DetectState.LOST

        symbol = SymbolTuple(
            position=pos_bin,
            area=area_bin,
            delta_position=delta_p,
            delta_area=delta_a,
            detected=detect_state,
            timestamp=timestamp,
        )
        self._previous = symbol
        return symbol

    def get_previous(self) -> Optional[SymbolTuple]:
        # Return the last generated SymbolTuple, or None if none yet.
        return self._previous

    def create_lost_symbol(self, timestamp: int) -> SymbolTuple:
        # Create a LOST-state placeholder symbol for gap filling. Used when frames are dropped or tracking is temporarily unavailable to maintain a continuous symbol history. The placeholder uses neutral bin values and LOST detect state. Args: timestamp -- Integer frame index for the gap position. Returns: SymbolTuple with DetectState.LOST and neutral defaults in all bins.
        return SymbolTuple(
            position=PositionBin.C,
            area=AreaBin.MED,
            delta_position=DeltaBin.DRIFT,
            delta_area=DeltaBin.STABLE,
            detected=DetectState.LOST,
            timestamp=timestamp,
        )

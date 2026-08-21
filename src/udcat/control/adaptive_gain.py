# Main IBVS gain controller — wires GainScheduler to the servoing loop (EdgeSentinel, 2026-07-21).

from typing import Optional

from udcat.core.constants import CX_OFFSET_MIN, CX_OFFSET_MAX
from udcat.control.gain_scheduler import GainScheduler


# Module-level defaults
DEFAULT_K_BASE: float = 1.0
DEFAULT_AREA_REF: float = 2000.0
DEFAULT_G_MIN: float = 0.1
DEFAULT_G_MAX: float = 5.0


class AdaptiveGainController:
    # Adaptive visual servoing gain controller (IBVS-based). Wraps GainScheduler with state tracking so the servoing loop only needs to call apply_gain() each iteration.

    def __init__(
        self,
        config=None,
        K_base: float = DEFAULT_K_BASE,
        area_ref: float = DEFAULT_AREA_REF,
        g_min: float = DEFAULT_G_MIN,
        g_max: float = DEFAULT_G_MAX,
    ) -> None:
        # Initialise the controller with optional config dict override for K_base, area_ref, g_min, g_max.
        if config is not None and isinstance(config, dict):
            cfg = config.get("control", config)
            K_base = float(cfg.get("K_base", DEFAULT_K_BASE))
            area_ref = float(cfg.get("area_ref", DEFAULT_AREA_REF))
            g_min = float(cfg.get("g_min", DEFAULT_G_MIN))
            g_max = float(cfg.get("g_max", DEFAULT_G_MAX))
        self._scheduler = GainScheduler(
            K_base=K_base,
            area_ref=area_ref,
            g_min=g_min,
            g_max=g_max,
        )
        # Track the most recently computed gain for diagnostic access.
        self._current_gain: float = 0.0

    # Core API
    def compute_gain(self, u_t: float, area_current: float) -> float:
        # Compute the scheduled gain K_gain(t) and cache it internally. Returns the freshly computed K_gain(t).
        K_gain: float = self._scheduler.compute(
            base_gain=self._scheduler.K_base,
            u_t=u_t,
            area_current=area_current,
            area_ref=self._scheduler.area_ref,
            g_min=self._scheduler.g_min,
            g_max=self._scheduler.g_max,
        )
        # Apply an outer safety clip before caching/storing.
        self._current_gain = GainScheduler.clip_gain(K_gain)
        return self._current_gain

    def apply_gain(
        self,
        cx_offset_raw: float,
        u_t: float,
        area_current: float,
    ) -> float:
        # Compute gain and apply it to the raw cx offset: filtered = K_gain(t) * cx_offset_raw, clamped to [CX_OFFSET_MIN, CX_OFFSET_MAX]. Returns gain-filtered cx offset bounded to valid servo range.
        K_gain: float = self.compute_gain(u_t, area_current)
        filtered: float = K_gain * cx_offset_raw
        # Bounded output to protect the servo / downstream controllers.
        bounded: float = GainScheduler.clip(
            filtered, float(CX_OFFSET_MIN), float(CX_OFFSET_MAX)
        )
        return bounded

    # State inspection
    def get_current_gain(self) -> float:
        # Return the last computed gain value (0.0 if never computed).
        return self._current_gain

    def reset(self) -> None:
        # Reset internal state to initial conditions.
        self._current_gain = 0.0

    # Config access (read-only convenience)
    @property
    def K_base(self) -> float:
        return self._scheduler.K_base

    @property
    def area_ref(self) -> float:
        return self._scheduler.area_ref

    @property
    def g_min(self) -> float:
        return self._scheduler.g_min

    @property
    def g_max(self) -> float:
        return self._scheduler.g_max

    def __repr__(self) -> str:
        return (
            f"AdaptiveGainController(K_base={self.K_base:.3f}, "
            f"area_ref={self.area_ref:.1f}, "
            f"g_min={self.g_min:.3f}, g_max={self.g_max:.3f}, "
            f"current_gain={self._current_gain:.4f})"
        )

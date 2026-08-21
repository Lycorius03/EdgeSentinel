# control.gain_scheduler - Core visual servoing gain computation (IBVS-based adaptive scheduling), EdgeSentinel 2026-07-21. Formula: K_gain(t) = K_base * (1-u_t) * g(area_t), g(area_t) = clip(area_ref/max(area_current,1), g_min, g_max). Far target + low uncertainty -> high gain; near target or high uncertainty -> reduced gain; math kept simple for MCU.

from typing import Optional


class GainScheduler:
    # Computes adaptive visual servoing gain based on target area and uncertainty (pure-math layer, no external state dependencies, instances cheap and shareable).

    # Default bounds (can be overridden per instance or per call)
    DEFAULT_GAIN_MIN: float = 0.0
    DEFAULT_GAIN_MAX: float = 10.0

    # ------------------------------------------------------------------
    def __init__(
        self,
        K_base: float = 1.0,
        area_ref: float = 2000.0,
        g_min: float = 0.1,
        g_max: float = 5.0,
    ) -> None:
        # Initialise scheduler with user-tunable parameters: K_base (dimensionless, typically 0.5-2.0), area_ref (reference target area in pixels for gain normalisation), g_min (lower clamp for area-ratio factor g(area)), g_max (upper clamp for area-ratio factor g(area)).
        self.K_base: float = K_base
        self.area_ref: float = area_ref
        self.g_min: float = g_min
        self.g_max: float = g_max

    # Public API
    def compute(
        self,
        base_gain: float,
        u_t: float,
        area_current: float,
        area_ref: float,
        g_min: float,
        g_max: float,
    ) -> float:
        # Compute scheduled visual servoing gain K_gain(t) = base_gain * (1-u_t) * clip(area_ref/max(area_current,1), g_min, g_max). u_t in [0,1] (0=fully certain).
        g = self.compute_g_area(area_current, area_ref, g_min, g_max)
        # Uncertainty attenuation: high u_t -> lower gain
        attenuation: float = 1.0 - u_t
        K_gain: float = base_gain * attenuation * g
        return K_gain

    def compute_g_area(
        self,
        area_current: float,
        area_ref: float,
        g_min: float,
        g_max: float,
    ) -> float:
        # Compute area-ratio factor g(area_t) = clip(area_ref/max(area_current,1), g_min, g_max). Max(area_current,1) avoids division by zero when target is lost or extremely small.
        safe_area: float = max(area_current, 1.0)
        ratio: float = area_ref / safe_area
        g: float = self.clip(ratio, g_min, g_max)
        return g

    # Safety / utility
    @staticmethod
    def clip_gain(gain: float, min_val: float = 0.0, max_val: float = 10.0) -> float:
        # Safety clip for any gain value — convenience alias for clip() with domain-appropriate defaults (min=0.0, max=10.0) so callers can write GainScheduler.clip_gain(v) without remembering numeric bounds.
        return GainScheduler.clip(gain, min_val, max_val)

    @staticmethod
    def clip(value: float, lower: float, upper: float) -> float:
        # Generic value clamping: max(lower, min(value, upper)).
        return max(lower, min(value, upper))

    # Introspection
    def __repr__(self) -> str:
        return (
            f"GainScheduler(K_base={self.K_base:.3f}, "
            f"area_ref={self.area_ref:.1f}, "
            f"g_min={self.g_min:.3f}, g_max={self.g_max:.3f})"
        )

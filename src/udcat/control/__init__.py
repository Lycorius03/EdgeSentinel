# Package: control — Adaptive visual servoing gain scheduling (IBVS-based). System: EdgeSentinel. Created: 2026-07-21. Core formula: K_gain(t) = K_base * (1 - u_t) * g(area_t), g(area_t) = clip(area_ref / max(area_current, 1), g_min, g_max).

from udcat.control.adaptive_gain import AdaptiveGainController
from udcat.control.gain_scheduler import GainScheduler
from udcat.control.lyapunov import LyapunovAnalyzer

__all__ = [
    "AdaptiveGainController",
    "GainScheduler",
    "LyapunovAnalyzer",
]

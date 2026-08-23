"""State-dependent NIS gate tau_t = tau_0 * f(U_t, dv_t, U_scene)."""

from typing import Mapping

_DEFAULT_CONFIG = {
    "k_uncertainty": 1.0,
    "k_speed": 0.02,
    "k_scene": 1.0,
    "tau_max": 15.0,
}


def adaptive_gate(
    gate_base: float,
    uncertainty: float,
    delta_speed: float,
    scene: float = 0.0,
    config: Mapping[str, object] | None = None,
) -> float:
    """Return the relaxed NIS gate for the current state, clipped to ``tau_max``.

    The gate widens with target uncertainty, velocity change, and scene
    ambiguity so fast motion or a cluttered scene does not wrongly reject a
    true association; it never falls below ``gate_base``.
    """
    cfg = dict(_DEFAULT_CONFIG)
    if config is not None:
        cfg.update(dict(config))
    scale = (
        1.0
        + float(cfg["k_uncertainty"]) * max(0.0, float(uncertainty))
        + float(cfg["k_speed"]) * max(0.0, float(delta_speed))
        + float(cfg["k_scene"]) * max(0.0, float(scene))
    )
    return min(float(cfg["tau_max"]), max(float(gate_base), float(gate_base) * scale))

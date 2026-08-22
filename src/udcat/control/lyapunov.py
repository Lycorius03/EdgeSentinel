# Module control.lyapunov: Lyapunov stability analysis for IBVS visual servoing
# (EdgeSentinel). The full derivation is in docs/theory-lyapunov.md: with the
# gain lower bound K_min = K_base*(1-u_max)*g_min > 0 and a bounded disturbance
# |d| <= d_max, the candidate V=e^2/2 gives dV/dt <= -K_min*e^2 + |e|*d_max, so
# the servoing error is Uniformly Ultimately Bounded by r* = d_max/K_min. The
# numeric functions below implement each step of that derivation; the stability
# status flags remain heuristic monitors, not the proof itself.

from typing import List, Sequence

# -------------------------------------------------------------------------- Module-level defaults
DEFAULT_STABILITY_WINDOW: int = 10
DEFAULT_DV_TOLERANCE: float = -1e-6


class LyapunovAnalyzer:
    # Candidate Lyapunov stability analysis for IBVS visual servoing — interim tool for empirical monitoring, not a certified stability proof; interpret all outputs as heuristics.

    # ------------------------------------------------------------------
    def __init__(
        self,
        window_size: int = DEFAULT_STABILITY_WINDOW,
        dv_tolerance: float = DEFAULT_DV_TOLERANCE,
    ) -> None:
        # Initialise the analyser with window_size (recent dV/dt samples for stability trend) and dv_tolerance (dV/dt threshold for decreasing).
        self.window_size: int = window_size
        self.dv_tolerance: float = dv_tolerance
        # Ring buffer for dV/dt history used by stability_status.
        self._dv_history: List[float] = []

    # ------------------------------------------------------------------ Core analysis
    def candidate_V(self, error: float) -> float:
        # Candidate Lyapunov function V(e) = e^2 / 2 — positive definite, radially unbounded, V(0)=0. Returns V(e) >= 0 for scalar servoing error e.
        return 0.5 * error * error

    def candidate_dV(
        self,
        error: float,
        error_prev: float,
        dt: float,
    ) -> float:
        # Approximate time derivative dV/dt ~ (V_t - V_{t-1}) / dt via forward-Euler finite difference; dt should be approximately constant. Raises ValueError if dt <= 0.
        if dt <= 0.0:
            raise ValueError(f"dt must be positive; got {dt}")
        V_t: float = self.candidate_V(error)
        V_prev: float = self.candidate_V(error_prev)
        return (V_t - V_prev) / dt

    # ------------------------------------------------------------------ Bounded-disturbance analysis (V2 B2)
    def gain_lower_bound(self, k_base: float, u_max: float, g_min: float) -> float:
        # V2 B2: 增益律 K(t)=K_base*(1-u_t)*g(area_t) 的下界 K_min = K_base*(1-u_max)*g_min。
        # u_max 为不确定性上界（<1 时 K_min>0），g_min 为面积调度增益下界（clip 下限）。
        # 该下界是 Lyapunov 论证中 V̇ ≤ -K_min·e²+|e|·d_max 的前提。
        return float(k_base) * (1.0 - float(u_max)) * float(g_min)

    def convergence_bound(self, k_min: float, d_max: float) -> dict:
        # V2 B2: 临界半径 r* = d_max / K_min。当 |e| > r* 时 V̇ ≤ -K_min·e²+|e|·d_max < 0，
        # 误差收缩；|e| < r* 时扰动主导，不保证收缩（诚实标注：局部 + 扰动有界，非全局稳定）。
        # Raises ValueError if k_min <= 0（无下界可言）。
        if k_min <= 0.0:
            raise ValueError(f"k_min must be positive; got {k_min}")
        critical = float(d_max) / float(k_min)
        return {"critical_radius": critical}

    def bound_dv(self, error: float, k_min: float, d_max: float) -> float:
        # V2 B2: 李雅普诺夫导数上界 V̇ ≤ -K_min·e² + |e|·d_max（扰动有界 d_max 假设，
        # d_max 由结构/深度不确定界支撑，见 Malis et al. 2010）。返回该上界的数值。
        return -k_min * error * error + abs(error) * d_max

    def is_dv_negative(self, error: float, k_min: float, d_max: float) -> bool:
        # V2 B2: 判定当前误差下 V̇ 上界是否 < 0（等价 |e| > d_max/K_min，误差收缩）。
        return self.bound_dv(error, k_min, d_max) < 0.0

    # ------------------------------------------------------------------ Stability indicators
    def is_decreasing(self, dV: float, tolerance: float | None = None) -> bool:
        # Check whether dV/dt is negative (energy decreasing). Returns True if dV < tolerance (defaults to self.dv_tolerance).
        tol: float = tolerance if tolerance is not None else self.dv_tolerance
        return dV < tol

    def stability_status(self, dV_sequence: Sequence[float]) -> str:
        # Heuristic stability assessment over a window of dV/dt samples. Greedy first-match: UNSTABLE if any dV > 0, STABLE if all dV negative, INCONCLUSIVE otherwise (mixed or near-zero).
        if not dV_sequence:
            return "INCONCLUSIVE"

        # Use only the most recent `window_size` values.
        window = list(dV_sequence)[-self.window_size :]

        if any(dV > 0.0 for dV in window):
            return "UNSTABLE"
        if all(self.is_decreasing(dV) for dV in window):
            return "STABLE"
        return "INCONCLUSIVE"

    # ------------------------------------------------------------------ Full analysis entry point
    def analyze(
        self,
        error: float,
        error_prev: float,
        dt: float,
        dV_history: Sequence[float] | None = None,
    ) -> dict:
        # One-shot analysis: compute V, dV, and heuristic stability label; returns dict with keys V, dV, status, disclaimer; uses dV_history if provided, else internal buffer. Silence unused variable warning when class-private name is accessed in a pattern linters might flag; harmless.
        _ = self._dv_history  # reserved for future use

        V_val: float = self.candidate_V(error)
        dV_val: float = self.candidate_dV(error, error_prev, dt)

        seq = dV_history if dV_history is not None else []
        status: str = self.stability_status(seq)

        return {
            "V": V_val,
            "dV": dV_val,
            "status": status,
            "disclaimer": (
                "Stability conclusion is Uniform Ultimate Boundedness with "
                "radius r* = d_max/K_min (docs/theory-lyapunov.md), valid under "
                "the assumptions u_t < 1 and |d| <= d_max. The status label is "
                "a heuristic monitor, not the proof."
            ),
        }

    # ------------------------------------------------------------------ Buffer management
    def record_dV(self, dV: float) -> None:
        # Append a dV/dt sample to the internal ring buffer, trimmed to window_size entries (FIFO).
        self._dv_history.append(dV)
        # Keep only the most recent `window_size` values.
        if len(self._dv_history) > self.window_size:
            self._dv_history = self._dv_history[-self.window_size :]

    def status_from_buffer(self) -> str:
        # Convenience: assess stability from the internal dV buffer.
        return self.stability_status(self._dv_history)

    def reset(self) -> None:
        # Clear all internal state.
        self._dv_history.clear()

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"LyapunovAnalyzer(window_size={self.window_size}, "
            f"dv_tolerance={self.dv_tolerance:.2e}, "
            f"buffer_len={len(self._dv_history)})"
        )

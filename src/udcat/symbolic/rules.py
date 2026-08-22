# Rule Engine: evaluates STL-based monitoring rules R1, R3, and R4. R1 (Position Continuity): Catches teleport/jump events where inter-frame displacement exceeds the physically plausible limit J_max. R3 (Occlusion Window): Monitors how long the target can remain undetected before the track is considered lost (window W_max). R4 (Reacquisition): Validates that a reacquired target appears near its velocity-predicted position (tolerance eps_reacq). R2 (Target Switch) is handled independently by TargetSwitchDetector.

from typing import Dict, Any, List, Tuple, Optional
from udcat.core.types import RuleVerdict, SymbolTuple, DetectState
from udcat.core.constants import EPS


class RuleEngine:
    # Evaluates R1, R3, R4 rules and computes per-rule robustness. Each rule produces a raw robustness value (positive = satisfied, negative = violated). Hard violations (R1 teleport, R4 severe reacquisition error) are flagged separately for the fusion layer to apply confidence overrides. Attributes: J_max: Maximum plausible inter-frame displacement (pixels). Default 48. W_max: Maximum tolerated consecutive lost frames. Default 5. eps_reacq: Allowed reacquisition position error (pixels). Default 20.

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        # Initialize from a configuration dict. Accepts either flat config or nested with 'symbolic' section. Keys: J_max (default 48), W_max (default 5), eps_reacq (default 20), r6_n (default 3), eps_size (default 50). config: Configuration dict (may be None for all defaults).
        if config is None:
            config = {}
        cfg = config.get("symbolic", config)

        self._J_max = float(cfg.get("J_max", 60))
        self._W_max = float(cfg.get("W_max", 20))
        self._eps_reacq = float(cfg.get("eps_reacq", 150))
        self._r6_n = int(cfg.get("r6_n", 3))
        self._eps_size = float(cfg.get("eps_size", 50.0))
        self._eps_color = float(cfg.get("eps_color", 0.2))

    # --- Main evaluation entry point ---

    def evaluate(self,
                 symbol_history: List[SymbolTuple],
                 current_cx: float,
                 prev_cx: Optional[float],
                 frames_since_lost: int,
                 predicted_cx: Optional[float] = None,
                 r4_tolerance: Optional[float] = None) -> RuleVerdict:
        # Evaluate all rules against the current frame context. symbol_history: Recent symbol history (most recent last), excludes current frame (online semantics). current_cx: Current frame raw cx offset. prev_cx: Previous frame raw cx offset (tracker best estimate). frames_since_lost: Consecutive frames without detection up to current. predicted_cx: KF predicted position H@x_pred (velocity extrapolation) used as reacquisition prediction basis; falls back to prev_cx when None (V2 A2). r4_tolerance: Overrides eps_reacq, typically from covariance ellipse (V2 A2). Returns RuleVerdict with robustness values and hard-violation flags.
        if prev_cx is not None:  # --- R1: Position Continuity ---
            delta_cx = abs(current_cx - prev_cx)
            rho_R1, R1_hard = self.evaluate_R1(delta_cx)
        else:
            # No prior reference: assume continuity holds
            rho_R1 = self._J_max
            R1_hard = False

        # --- R3: Occlusion Window ---
        rho_R3 = self.evaluate_R3(frames_since_lost)

        # --- R4: Reacquisition Validation --- A reacquisition frame is one where previous symbol was LOST and current frame is DET (frames_since_lost == 0).
        is_reacq_frame = False
        if frames_since_lost == 0 and len(symbol_history) >= 1:
            prev_symbol = symbol_history[-1]
            if prev_symbol.detected == DetectState.LOST:
                is_reacq_frame = True

        if is_reacq_frame:
            # V2 A2: prefer KF predicted position as prediction basis (shares
            # the Mahalanobis measurement space with R5); fall back to prev_cx.
            prediction = predicted_cx if predicted_cx is not None else prev_cx
            if prediction is not None:
                position_error = abs(current_cx - prediction)
                rho_R4, R4_hard = self.evaluate_R4(
                    position_error, tolerance=r4_tolerance)
            else:
                rho_R4 = self._eps_reacq
                R4_hard = False
        else:
            # Not a reacquisition frame: R4 trivially satisfied.
            rho_R4 = self._eps_reacq
            R4_hard = False

        return RuleVerdict(
            rho_R1=rho_R1,
            rho_R3=rho_R3,
            rho_R4=rho_R4,
            R1_hard_violation=R1_hard,
            R4_hard_violation=R4_hard,
        )

    # --- Individual rule evaluators ---

    def evaluate_R1(self, delta_cx: float) -> Tuple[float, bool]:
        # Evaluate R1: position continuity constraint. mu_R1 = J_max - |cx_t - cx_{t-1}|. Positive = within plausible range, negative = jump exceeds J_max (teleport hard violation). delta_cx: Absolute cx offset change. Returns (robustness, hard_violation_flag).
        rho = self._J_max - delta_cx
        hard = rho < 0.0
        return rho, hard

    def evaluate_R3(self, frames_since_lost: int) -> float:
        # Evaluate R3: occlusion window tolerance. rho_R3 = W_max - frames_since_lost. Non-negative while within budget, negative proportional to overrun. frames_since_lost: Consecutive frames without detection. Returns raw robustness.
        return self._W_max - float(frames_since_lost)

    def evaluate_R4(self, position_error: float,
                    tolerance: Optional[float] = None) -> Tuple[float, bool]:
        # Evaluate R4: reacquisition position validation. rho_R4 = tol - |actual - predicted|, tol defaults to eps_reacq but may be supplied from the covariance ellipse (V2 A2). Hard violation when error exceeds 2*tol (severe deviation beyond normal tracking noise). position_error: Absolute difference between actual and predicted position. Returns (robustness, hard_violation_flag).
        eps = tolerance if tolerance is not None else self._eps_reacq
        rho = eps - position_error
        hard = rho < -eps
        return rho, hard

    # --- R6 / R7 (arbitration layer, optimization-proposal Step 3) ---

    def evaluate_R6(self, consecutive_no_gate: int) -> Tuple[float, bool]:
        # R6: 连续 N 帧无可采纳候选才确认丢失（STL G_[0,N]¬gate 形式化，替代散落的计数器）。
        # rho = N - consecutive_no_gate：非负=未确认；到边界(N 帧)即确认丢失触发 REACQ。
        rho = float(self._r6_n - consecutive_no_gate)
        confirmed_lost = rho <= 0
        return rho, confirmed_lost

    def evaluate_R7(self, frames_in_reacq: int) -> float:
        # R7: 有界重捕获鲁棒性 = W_max - 已重捕获等待帧数（STL F_[0,W_max](gate ∧ IsOriginalTrack) 形式化）。
        # 窗口内重捕获时为正（越大=越快），窗口耗尽变负触发 RE-INIT。
        # 该值本身作为"重捕获鲁棒性"量化指标记录进实验数据供论文引用。
        return float(self._W_max - frames_in_reacq)

    def is_original_track(self, size: float, size_predicted: float,
                          gated: bool = True,
                          color_score: Optional[float] = None,
                          ref_color: Optional[float] = None) -> bool:
        # IsOriginalTrack 谓词: 门控 + 尺寸一致性 + 颜色一致性（V2 A3）。
        # 防 REACQ 期间协方差纯外推扩大后纯位置门控误关联；颜色判据复用 Stage B 的
        # color_match_score（零额外 MCU 开销），多球场景区分度更高。
        size_ok = abs(float(size) - float(size_predicted)) <= self._eps_size
        color_ok = True
        if color_score is not None and ref_color is not None:
            color_ok = abs(float(color_score) - float(ref_color)) <= self._eps_color
        return bool(gated and size_ok and color_ok)

    # --- Accessors ---

    @property
    def J_max(self) -> float:
        # Maximum plausible inter-frame displacement (pixels).
        return self._J_max

    @property
    def W_max(self) -> float:
        # Maximum tolerated consecutive lost frames.
        return self._W_max

    @property
    def eps_reacq(self) -> float:
        # Allowed reacquisition position error tolerance (pixels).
        return self._eps_reacq

    @property
    def r6_n(self) -> int:
        # R6: consecutive no-gate frames required to confirm loss.
        return self._r6_n

    @property
    def eps_size(self) -> float:
        # IsOriginalTrack size-consistency tolerance.
        return self._eps_size

# Confidence fusion: alpha-blended combination of detector confidence and STL-based symbolic rule robustness margins. CRITICAL: each rule's robustness is independently normalized BEFORE the STL conjunction (min); without this correction, a single weak rule with a numerically large robustness range (e.g., R1: J_max = 48 px) would dominate the min and render the other rules inoperative.

from typing import Optional
from udcat.core.types import FusionVerdict
from udcat.core.constants import EPS


class FusionJudge:
    # Fuses raw detector confidence with symbolic rule robustness. Uses alpha-blended fusion: final = alpha * detector + (1-alpha) * symbolic, where the symbolic margin is derived from normalized R3 and R4 robustness combined via STL conjunction semantics (min). Hard violations (R1 teleport, R4 severe reacquisition error) override the fusion and force final_confidence = 0.0 regardless of detector output. Attributes: alpha: Fusion weight in [0, 1]; J_max: R1 jump tolerance; W_max: R3 occlusion window size; eps_reacq: R4 reacquisition tolerance.

    def __init__(self,
                 alpha: float = 0.7,
                 J_max: float = 60,
                 W_max: float = 20,
                 eps_reacq: float = 150,
                 beta: float = 0.5):
        # Initialize fusion parameters. alpha: detector-symbolic blend weight; beta: appearance score blend weight (for red ball color+shape scores). Raises ValueError if alpha or beta not in [0, 1].
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        self._alpha = alpha
        self._beta = beta
        self._J_max = J_max
        self._W_max = W_max
        self._eps_reacq = eps_reacq
        self._last_verdict: Optional[FusionVerdict] = None

    def compute(self,
                detector_confidence: float,
                rho_R1: float,
                rho_R3: float,
                rho_R4: float,
                switch_detected: bool = False,
                color_match_score: Optional[float] = None,
                shape_score: Optional[float] = None,
                rho_R5: Optional[float] = None) -> FusionVerdict:
        # Compute the fused confidence from detector and symbolic margins. Pipeline: 1. Check hard violations (R1 teleport, R4 severe) -> force 0; 2. Independently normalize each rule's robustness to [-1, 1]; 3. Combine R3 and R4 via STL conjunction min(n_R3, n_R4); 4. Map symbolic margin from [-1, 1] to [0, 1]; 5. Alpha-blend with detector confidence. Args: detector_confidence raw detector output in [0, 1]; rho_R1 R1 robustness (J_max - |delta_cx|) raw; rho_R3 R3 robustness (W_max - frames_since_lost) raw; rho_R4 R4 robustness (eps_reacq - position_error) raw; switch_detected whether R2 target switch was flagged. Returns FusionVerdict with final_confidence, verdict label, and diagnostics.

        # Step 1: Hard violation overrides
        if rho_R1 < 0.0:
            verdict = FusionVerdict(
                final_confidence=0.0,
                verdict="HARD_VIOLATION_R1_TELEPORT",
                rho_R1=rho_R1,
                rho_R3=rho_R3,
                rho_R4=rho_R4,
                switch_detected=switch_detected,
                rho_R5=rho_R5,
            )
            self._last_verdict = verdict
            return verdict

        if rho_R4 < -self._eps_reacq:
            verdict = FusionVerdict(
                final_confidence=0.0,
                verdict="HARD_VIOLATION_R4_SEVERE_REACQ",
                rho_R1=rho_R1,
                rho_R3=rho_R3,
                rho_R4=rho_R4,
                switch_detected=switch_detected,
                rho_R5=rho_R5,
            )
            self._last_verdict = verdict
            return verdict

        # Step 2: Independent per-rule normalization to [-1, 1]. CRITICAL: each rule is normalized by its own scale factor BEFORE the STL conjunction; this prevents rules with larger numerical ranges from dominating the min operation.
        n_R3 = _clip(rho_R3 / max(self._W_max, EPS), -1.0, 1.0)
        n_R4 = _clip(rho_R4 / max(self._eps_reacq, EPS), -1.0, 1.0)

        # Step 3: STL conjunction semantics (min over normalized margins). Critical fix: clamp to [0, 1] — negative margins indicate rule violation and should NOT contribute positively to confidence; only positive (satisfied) margins pass through to the blend. R5' (motion consistency) participates when association succeeded (rho_R5 not None); on association failure the channel is ABSENT, not 0/negative, to avoid polluting the weighted blend.
        if rho_R5 is not None:
            n_R5 = _clip(rho_R5, -1.0, 1.0)   # 已由 tanh 归一化到 (-1,1)
            symbolic_margin = max(0.0, min(n_R3, n_R4, n_R5))
        else:
            symbolic_margin = max(0.0, min(n_R3, n_R4))

        # Step 4: Map [-1, 1] -> [0, 1] for alpha blending
        symbolic_margin_unit = (symbolic_margin + 1.0) / 2.0

        # Step 5: Alpha-blended fusion (detector + symbolic)
        base_confidence = (
            self._alpha * detector_confidence
            + (1.0 - self._alpha) * symbolic_margin_unit
        )
        # Step 5b: Appearance score blend (red ball: color + shape continuous scores)
        if color_match_score is not None and shape_score is not None:
            appearance_score = (color_match_score + shape_score) / 2.0
            final_confidence = (self._beta * base_confidence
                                + (1.0 - self._beta) * appearance_score)
        else:
            final_confidence = base_confidence
        final_confidence = _clip(final_confidence, 0.0, 1.0)

        # Map to a human-readable verdict label
        if final_confidence < 0.3:
            verdict_str = "LOW_CONFIDENCE"
        elif final_confidence < 0.6:
            verdict_str = "MODERATE_CONFIDENCE"
        else:
            verdict_str = "HIGH_CONFIDENCE"

        verdict = FusionVerdict(
            final_confidence=final_confidence,
            verdict=verdict_str,
            rho_R1=rho_R1,
            rho_R3=rho_R3,
            rho_R4=rho_R4,
            switch_detected=switch_detected,
            rho_R5=rho_R5,
        )
        self._last_verdict = verdict
        return verdict

    def update_alpha(self, new_alpha: float) -> None:
        # Update the fusion weight for ablation experiments. Args: new_alpha new detector trust weight in [0, 1]. Raises ValueError if new_alpha is outside [0, 1].

        if not 0.0 <= new_alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {new_alpha}")
        self._alpha = new_alpha

    def get_last_verdict(self) -> Optional[FusionVerdict]:
        # Return the most recent FusionVerdict, or None if never computed.
        return self._last_verdict

    @property
    def alpha(self) -> float:
        # Current fusion weight.
        return self._alpha

    @property
    def W_max(self) -> float:
        # Current R3 window size.
        return self._W_max

    @property
    def eps_reacq(self) -> float:
        # Current R4 tolerance.
        return self._eps_reacq


def _clip(value: float, low: float, high: float) -> float:
    # Clamp value to [low, high].
    return max(low, min(high, value))

# decision.filter_risk: Layer 5 of the five-layer filter pipeline - risk assessment. Combines uncertainty, NIS, and Kalman stability into a single risk score. High-risk tracks are rejected to prevent the pipeline from acting on unreliable estimates.

from typing import Any, Dict


class RiskFilter:
    # Layer 5 filter: computes a composite risk score for a track. Risk = 0.3 * uncertainty + 0.3 * NIS_penalty + 0.4 * stability_penalty. uncertainty: raw uncertainty u_t from the uncertainty module. NIS_penalty: 1.0 if nis > 5 (indicating filter inconsistency), else 0. stability_penalty: 0 if Kalman is stable, else 1.0. Attributes: risk_threshold - scores at or above this value cause rejection.
    __slots__ = ("risk_threshold",)

    def __init__(self, risk_threshold: float = 0.7) -> None:
        # Initialise the risk filter. risk_threshold: Maximum acceptable risk score before rejection. Default 0.7; lower values are more conservative.
        self.risk_threshold = risk_threshold

    def evaluate(
        self,
        uncertainty: float,
        nis: float,
        kalman_stable: bool,
    ) -> Dict[str, Any]:
        # Compute risk score and pass/fail decision. uncertainty: Model uncertainty u_t (typically in [0, 1]). nis: Normalised Innovation Squared from the Kalman filter. kalman_stable: Whether the Kalman filter is currently in a stable (converged) state. Returns: dict with keys passed (bool) and risk_score (float).

        # Build risk components
        nis_penalty = 1.0 if nis > 5.0 else 0.0
        stability_penalty = 0.0 if kalman_stable else 1.0

        risk_score = (
            0.3 * uncertainty
            + 0.3 * nis_penalty
            + 0.4 * stability_penalty
        )

        # Clamp to [0, 1] for interpretability
        risk_score = max(0.0, min(1.0, risk_score))

        passed = risk_score < self.risk_threshold

        return {
            "passed": passed,
            "risk_score": risk_score,
        }

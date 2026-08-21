# decision.filter_confidence: Layer 1 of five-layer filter pipeline - confidence threshold check using final_confidence from symbolic fusion; passes if confidence >= threshold_low, classifies into high/mid/low bands for downstream use.

from typing import Any, Dict


class ConfidenceFilter:
    # ConfidenceFilter: Layer 1 filter that validates final_confidence against configured thresholds (threshold_low default 0.3 = min to pass, threshold_mid default 0.6 = boundary between mid and high).
    __slots__ = ("threshold_low", "threshold_mid")

    def __init__(self, threshold_low: float = 0.3, threshold_mid: float = 0.6) -> None:
        # Initialise with lower threshold (below = low/reject) and middle threshold (boundary between mid/high).
        self.threshold_low = threshold_low
        self.threshold_mid = threshold_mid

    def evaluate(self, final_confidence: float) -> Dict[str, Any]:
        # Evaluate whether final_confidence (float in [0,1]) passes this layer; returns dict with passed (bool), level (high/mid/low), and value (float). Determine confidence band.
        if final_confidence >= self.threshold_mid:
            level = "high"
        elif final_confidence >= self.threshold_low:
            level = "mid"
        else:
            level = "low"

        passed = final_confidence >= self.threshold_low

        return {
            "passed": passed,
            "level": level,
            "value": final_confidence,
        }

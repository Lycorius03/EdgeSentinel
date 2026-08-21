# Five-layer filter pipeline orchestrator for the decision module (decision.five_layer_filter).

from typing import Any, Dict, Optional

from udcat.decision.filter_confidence import ConfidenceFilter
from udcat.decision.filter_roi import ROIFilter
from udcat.decision.filter_distance import DistanceFilter
from udcat.decision.filter_fusion import FusionFilter
from udcat.decision.filter_risk import RiskFilter


class FiveLayerFilter:
    # Orchestrates the five-layer filtering pipeline (Confidence, ROI, Distance, Fusion, Risk); stops on first failure recording first_failure_layer.

    __slots__ = (
        "confidence",
        "roi",
        "distance",
        "fusion",
        "risk",
    )

    def __init__(self, config: Dict[str, Any]) -> None:
        # Initialise all five filter layers from a configuration dict with nested decision/control sections; config is from udcat.core.config_loader.load_config().

        decision_cfg = config.get("decision", {})
        control_cfg = config.get("control", {})

        # Layer 1: Confidence
        self.confidence = ConfidenceFilter(
            threshold_low=decision_cfg.get("conf_threshold_low", 0.3),
            threshold_mid=decision_cfg.get("conf_threshold_mid", 0.6),
        )

        # Layer 2: ROI (stateless; instantiated for consistency)
        self.roi = ROIFilter()

        # Layer 3: Distance
        self.distance = DistanceFilter(
            area_ref=float(control_cfg.get("area_ref", 5000)),
            min_distance=decision_cfg.get("min_distance", 0.3),
            max_distance=decision_cfg.get("max_distance", 5.0),
        )

        # Layer 4: Fusion (stateless)
        self.fusion = FusionFilter()

        # Layer 5: Risk
        self.risk = RiskFilter(
            risk_threshold=decision_cfg.get("risk_threshold", 0.7),
        )

    # Public API

    def evaluate(
        self,
        final_confidence: float,
        cx: float,
        cy: float,
        area: float,
        detector_confidence: float,
        cv_mask_ratio: float,
        uncertainty: float,
        nis: float,
        kalman_stable: bool,
    ) -> Dict[str, Any]:
        # Run all five layers sequentially; stop on first failure. Returns dict with keys all_passed (bool), first_failure_layer (str|None), layer_results (dict).

        layer_results: Dict[str, Any] = {}
        first_failure_layer: Optional[str] = None

        # --- Layer 1: Confidence -------------------------------------------
        res = self.confidence.evaluate(final_confidence)
        layer_results["confidence"] = res
        if not res["passed"]:
            first_failure_layer = "confidence"
            return self._build_response(False, first_failure_layer, layer_results)

        # --- Layer 2: ROI --------------------------------------------------
        res = self.roi.evaluate(cx, cy)
        layer_results["roi"] = res
        if not res["passed"]:
            first_failure_layer = "roi"
            return self._build_response(False, first_failure_layer, layer_results)

        # --- Layer 3: Distance ---------------------------------------------
        res = self.distance.evaluate(area)
        layer_results["distance"] = res
        if not res["passed"]:
            first_failure_layer = "distance"
            return self._build_response(False, first_failure_layer, layer_results)

        # --- Layer 4: Fusion -----------------------------------------------
        res = self.fusion.evaluate(detector_confidence, cv_mask_ratio)
        layer_results["fusion"] = res
        if not res["passed"]:
            first_failure_layer = "fusion"
            return self._build_response(False, first_failure_layer, layer_results)

        # --- Layer 5: Risk -------------------------------------------------
        res = self.risk.evaluate(uncertainty, nis, kalman_stable)
        layer_results["risk"] = res
        if not res["passed"]:
            first_failure_layer = "risk"
            return self._build_response(False, first_failure_layer, layer_results)

        # All layers passed
        return self._build_response(True, None, layer_results)

    # Internal helpers

    @staticmethod
    def _build_response(
        all_passed: bool,
        first_failure_layer: Optional[str],
        layer_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        # Construct the standardised return dict with all_passed, first_failure_layer, and layer_results keys.
        return {
            "all_passed": all_passed,
            "first_failure_layer": first_failure_layer,
            "layer_results": layer_results,
        }

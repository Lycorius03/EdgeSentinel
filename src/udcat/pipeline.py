"""Public orchestration boundary for one UDCAT decision cycle."""

from dataclasses import dataclass
from typing import Optional, Sequence

from udcat.association import AssociationResult, Candidate, MultiCandidateAssociator
from udcat.compute import ActionDecision, ComputeActionSelector
from udcat.core.scene import scene_uncertainty
from udcat.core.state import TrackEstimate
from udcat.core.types import FrameDecision
from udcat.core.uncertainty import Uncertainty
from udcat.reacquisition import ProgressiveReacquisition, ReacquisitionStage, SearchWindow
from udcat.tracking.adaptive_gate import adaptive_gate


# Maximum search radius each compute action may afford. When a budget is too
# tight to select a larger action, the search window is capped accordingly, so
# the compute budget genuinely bounds the reacquisition capability.
ACTION_MAX_RADIUS: dict[str, float] = {
    "local": 15.0,
    "expanded": 30.0,
    "enhanced": 60.0,
    "global": 120.0,
}


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime limits needed by the orchestration boundary."""

    budget_ms: float = 20.0
    action_radius_caps: dict[str, float] | None = None
    verify_identity: bool = False
    scene_config: dict[str, object] | None = None  # candidate_ref/weights for U_scene
    gate_config: dict[str, object] | None = None  # adaptive NIS gate coefficients


class UDCATPipeline:
    """Compose compute selection, association, and progressive recovery."""

    def __init__(
        self,
        selector: ComputeActionSelector,
        associator: MultiCandidateAssociator,
        reacquisition: ProgressiveReacquisition,
        config: PipelineConfig | None = None,
    ) -> None:
        self.selector = selector
        self.associator = associator
        self.reacquisition = reacquisition
        self.config = config or PipelineConfig()
        self._recovery_stage: ReacquisitionStage | None = None

    def step(
        self,
        track: TrackEstimate,
        candidates: Sequence[Candidate],
        previous_total: Optional[float] = None,
    ) -> FrameDecision:
        """Execute one closed-loop decision cycle.

        The scene-ambiguity term ``U_scene`` is estimated from the candidate
        set and folds into the uncertainty total; the association gate relaxes
        with state uncertainty, velocity change, and scene ambiguity.
        """
        scene = scene_uncertainty(candidates, **(self.config.scene_config or {}))
        uncertainty = Uncertainty(
            position=min(1.0, track.position_variance / 400.0),
            motion=min(1.0, track.speed / 100.0),
            observation=track.uncertainty,
            lost=min(1.0, track.lost_frames / 15.0),
            scene=scene,
        )
        action: ActionDecision = self.selector.select(
            uncertainty, self.config.budget_ms, previous_total=previous_total
        )
        search_window: SearchWindow = self.reacquisition.window(
            track.center, track.position_variance, track.speed, track.lost_frames
        )
        # Compute budget -> action -> search scope: a tight budget that can only
        # afford a small action also caps how far the reacquisition may search.
        if self.config.action_radius_caps is not None:
            cap = self.config.action_radius_caps.get(action.action.value, float("inf"))
            search_window = SearchWindow(
                search_window.center, min(search_window.radius, cap), search_window.stage
            )
        # State-dependent gate: widen with uncertainty, motion change, and scene
        # ambiguity; during reacquisition also allow the growing search radius.
        gate = adaptive_gate(
            self.associator.gate_threshold,
            action.uncertainty,
            track.velocity_delta,
            scene,
            self.config.gate_config,
        )
        if track.lost_frames > 0:
            gate = max(gate, search_window.radius)
        association: AssociationResult = self.associator.associate(
            predicted_center=track.center,
            position_covariance=track.covariance,
            predicted_area=track.area,
            candidates=candidates,
            uncertainty=track.uncertainty,
            speed=track.speed,
            occluded_frames=track.lost_frames,
            gate_threshold=gate,
            identity_ref=track.signature,
            verify_identity=self.config.verify_identity,
        )
        # CONFIRMING stage + recovery down-ramp: a reacquired target must be
        # confirmed over consecutive frames and then down-shifts gradually
        # instead of snapping back to the cheapest search level.
        if self._recovery_stage is not None and track.lost_frames == 0:
            next_stage = self.reacquisition.ramp(self._recovery_stage)
            search_window = SearchWindow(search_window.center, search_window.radius, next_stage)
            self._recovery_stage = None if next_stage is ReacquisitionStage.LOCAL else next_stage
        elif track.lost_frames > 0 and association.candidate is not None:
            if self.reacquisition.confirm_recovery(
                association.candidate.signature, association.nis or 0.0, gate
            ):
                self._recovery_stage = ReacquisitionStage.GLOBAL
        elif track.lost_frames > 0:
            self.reacquisition.reset_recovery()
            self._recovery_stage = None
        return FrameDecision(action, association, search_window)

    def decide(
        self,
        track: TrackEstimate,
        candidates: Sequence[Candidate],
        previous_total: Optional[float] = None,
    ) -> FrameDecision:
        """Compatibility alias for :meth:`step`."""
        return self.step(track, candidates, previous_total)

"""Public orchestration boundary for one UDCAT decision cycle."""

from dataclasses import dataclass
from typing import Sequence

from udcat.association import AssociationResult, Candidate, MultiCandidateAssociator
from udcat.compute import ActionDecision, ComputeActionSelector
from udcat.core.state import TrackEstimate
from udcat.core.types import FrameDecision
from udcat.core.uncertainty import Uncertainty
from udcat.reacquisition import ProgressiveReacquisition, SearchWindow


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

    def step(self, track: TrackEstimate, candidates: Sequence[Candidate]) -> FrameDecision:
        """Execute one closed-loop decision cycle."""
        uncertainty = Uncertainty(
            position=min(1.0, track.position_variance / 400.0),
            motion=min(1.0, track.speed / 100.0),
            observation=track.uncertainty,
            lost=min(1.0, track.lost_frames / 15.0),
        )
        action: ActionDecision = self.selector.select(uncertainty, self.config.budget_ms)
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
        # Progressive reacquisition: relax the association gate with the search
        # radius so a far reacquired target is not rejected by the tight NIS gate.
        gate: float | None = None
        if track.lost_frames > 0:
            gate = max(self.associator.gate_threshold, search_window.radius)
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
        return FrameDecision(action, association, search_window)

    def decide(self, track: TrackEstimate, candidates: Sequence[Candidate]) -> FrameDecision:
        """Compatibility alias for :meth:`step`."""
        return self.step(track, candidates)

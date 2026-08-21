"""Public orchestration boundary for one UDCAT decision cycle."""

from dataclasses import dataclass
from typing import Sequence

from udcat.association import AssociationResult, Candidate, MultiCandidateAssociator
from udcat.compute import ActionDecision, ComputeActionSelector
from udcat.core.state import TrackEstimate
from udcat.core.types import FrameDecision
from udcat.core.uncertainty import Uncertainty
from udcat.reacquisition import ProgressiveReacquisition, SearchWindow


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime limits needed by the orchestration boundary."""

    budget_ms: float = 20.0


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
        )
        return FrameDecision(action, association, search_window)

    def decide(self, track: TrackEstimate, candidates: Sequence[Candidate]) -> FrameDecision:
        """Compatibility alias for :meth:`step`."""
        return self.step(track, candidates)

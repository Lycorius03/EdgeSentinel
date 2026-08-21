# Module: symbolic - Purpose: Neuro-symbolic verification layer for EdgeSentinel. Takes tracking output, discretizes to 5D symbols, evaluates STL-based rules (R1/R2/R3/R4), computes robustness metrics, and fuses with detector confidence. Core innovation of the project: symbolic reasoning over neurally-derived tracks.

from symbolic.discretize_position import PositionDiscretizer
from symbolic.discretize_area import AreaDiscretizer
from symbolic.discretize_motion import MotionDiscretizer
from symbolic.discretize import Discretizer
from symbolic.rules_robustness import (
    rho_not, rho_and, rho_or,
    rho_always, rho_eventually, rho_implies,
)
from symbolic.rules import RuleEngine
from symbolic.fusion import FusionJudge
from symbolic.target_switch import TargetSwitchDetector

__all__ = [
    "PositionDiscretizer", "AreaDiscretizer", "MotionDiscretizer",
    "Discretizer",
    "rho_not", "rho_and", "rho_or", "rho_always", "rho_eventually", "rho_implies",
    "RuleEngine", "FusionJudge", "TargetSwitchDetector",
]

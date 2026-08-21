# common.types: Shared type definitions for all EdgeSentinel modules — created 2026-07-21, last modified 2026-07-21
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple
import numpy as np


class PositionBin(Enum):
    LF = "LF"
    LN = "LN"
    C = "C"
    RN = "RN"
    RF = "RF"


class AreaBin(Enum):
    TINY = "TINY"
    SMALL = "SMALL"
    MED = "MED"
    LARGE = "LARGE"
    HUGE = "HUGE"


class DeltaBin(Enum):
    STABLE = "STABLE"
    DRIFT = "DRIFT"
    JUMP = "JUMP"
    TELEPORT = "TELEPORT"
    GROW = "GROW"
    SHRINK = "SHRINK"
    BURST = "BURST"


class DetectState(Enum):
    DET = "DET"
    LOST = "LOST"


class FSMState(Enum):
    INIT = "INIT"
    TRACKING = "TRACKING"
    TRACKING_ATTENUATED = "TRACKING_ATTENUATED"
    TARGET_REACQUIRE = "TARGET_REACQUIRE"
    LOST = "LOST"


@dataclass(frozen=True)
class SymbolTuple:
    # sigma_t = (P_t, A_t, delta_P_t, delta_A_t, D_t)
    position: PositionBin
    area: AreaBin
    delta_position: DeltaBin
    delta_area: DeltaBin
    detected: DetectState
    timestamp: int


@dataclass
class PerceptionOutput:
    heatmap: np.ndarray
    center_point: Tuple[int, int]
    confidence: float


@dataclass
class UncertaintyOutput:
    u_t: float
    sharpness: float
    entropy: float


@dataclass
class TrackingState:
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    covariance: np.ndarray
    track_id: Optional[int] = None


@dataclass
class UARTFrame:
    # 固定输出接口，禁止改动
    cx_offset: int
    detected: bool
    area: int


UartFrame = UARTFrame


@dataclass(frozen=True)
class FrameDecision:
    """Result of one compute, association, and recovery cycle."""

    action: object
    association: object
    search_window: object


@dataclass
class FusionVerdict:
    final_confidence: float
    verdict: str
    rho_R1: float
    rho_R3: float
    rho_R4: float
    switch_detected: bool
    rho_R5: Optional[float] = None   # R5' 运动一致性通道（关联失败时为 None）


@dataclass
class RuleVerdict:
    rho_R1: float
    rho_R3: float
    rho_R4: float
    R1_hard_violation: bool
    R4_hard_violation: bool
    rho_R6: Optional[float] = None   # R6 持续丢失鲁棒性（仲裁层，不进 ρ_total）
    rho_R7: Optional[float] = None   # R7 有界重捕获鲁棒性（仲裁层，不进 ρ_total）


@dataclass
class AreaEstimate:
    # Full result from cv_supplement area estimation pipeline.
    area_pixels: int
    center: Tuple[int, int]
    mask_ratio: float
    contour_count: int
    circularity: float
    centroid_x: int
    centroid_y: int
    degraded: bool = False
    fallback_used: bool = False

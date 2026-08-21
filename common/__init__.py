# common: EdgeSentinel shared infrastructure - types, config, constants, exceptions, logging (created 2026-07-21, modified 2026-07-21)
from common.types import (
    PositionBin, AreaBin, DeltaBin, DetectState,
    SymbolTuple, PerceptionOutput, UncertaintyOutput,
    TrackingState, UARTFrame, FusionVerdict, RuleVerdict, FSMState,
    AreaEstimate,
)
from common.config_loader import load_config, DEFAULT_CONFIG_PATH
from common.constants import (
    RED_HSV_RANGE_1, RED_HSV_RANGE_2,
    IMAGE_WIDTH, IMAGE_HEIGHT, CX_OFFSET_MIN, CX_OFFSET_MAX,
    DEFAULT_ROI_SIZE, DEFAULT_HEATMAP_SIZE, UNCERTAINTY_WINDOW_SIZE,
    KALMAN_STATE_DIM, KALMAN_MEAS_DIM,
    APF_ATTRACTIVE_GAIN, APF_REPULSIVE_GAIN, APF_INFLUENCE_DISTANCE,
    EPS, INF,
)
from common.exceptions import (
    EdgeSentinelError, HardViolationError, CalibrationError,
    ConfigurationError, KalmanStabilityError, PerceptionError,
)
from common.data_collector import BaseDataCollector
from common.logger import DataLogger, NumpyEncoder

__all__ = [
    # Types
    "PositionBin", "AreaBin", "DeltaBin", "DetectState",
    "SymbolTuple", "PerceptionOutput", "UncertaintyOutput",
    "TrackingState", "UARTFrame", "FusionVerdict", "RuleVerdict", "FSMState",
    "AreaEstimate",
    # Config
    "load_config", "DEFAULT_CONFIG_PATH",
    # Constants
    "RED_HSV_RANGE_1", "RED_HSV_RANGE_2",
    "IMAGE_WIDTH", "IMAGE_HEIGHT", "CX_OFFSET_MIN", "CX_OFFSET_MAX",
    "DEFAULT_ROI_SIZE", "DEFAULT_HEATMAP_SIZE", "UNCERTAINTY_WINDOW_SIZE",
    "KALMAN_STATE_DIM", "KALMAN_MEAS_DIM",
    "APF_ATTRACTIVE_GAIN", "APF_REPULSIVE_GAIN", "APF_INFLUENCE_DISTANCE",
    "EPS", "INF",
    # Exceptions
    "EdgeSentinelError", "HardViolationError", "CalibrationError",
    "ConfigurationError", "KalmanStabilityError", "PerceptionError",
    # Data collection
    "BaseDataCollector", "DataLogger", "NumpyEncoder",
]

# common.constants - Physical and mathematical constants for EdgeSentinel (created 2026-07-21, last modified 2026-07-21)
import numpy as np

# HSV ranges for red color detection (two wraps around 0/360).
# S/V aligned to thresholds.yaml cv_supplement (2026-08-23 标定值 40/40).
RED_HSV_RANGE_1: tuple = ((0, 100, 60), (10, 255, 255))
RED_HSV_RANGE_2: tuple = ((170, 100, 60), (180, 255, 255))

# Default image dimensions (OpenMV OV2640 QVGA)
IMAGE_WIDTH: int = 320
IMAGE_HEIGHT: int = 240

# cx_offset output range
CX_OFFSET_MIN: int = -160
CX_OFFSET_MAX: int = 160

# Default ROI size for CV supplement
DEFAULT_ROI_SIZE: int = 40

# Default heatmap size (ST-YOLOXn output)
DEFAULT_HEATMAP_SIZE: int = 32

# Uncertainty computation defaults
UNCERTAINTY_WINDOW_SIZE: int = 5

# Kalman state dimension [cx, cy, vx, vy]
KALMAN_STATE_DIM: int = 4
KALMAN_MEAS_DIM: int = 2

# APF default parameters
APF_ATTRACTIVE_GAIN: float = 1.0
APF_REPULSIVE_GAIN: float = 100.0
APF_INFLUENCE_DISTANCE: float = 50.0

# Numerical stability
EPS: float = 1e-8
INF: float = 1e10

# Default bin boundaries (placeholders, to be calibrated)
DEFAULT_POSITION_BOUNDARIES: np.ndarray = np.array([-160, -80, -20, 20, 80, 160])
DEFAULT_AREA_BOUNDARIES: np.ndarray = np.array([0, 500, 1500, 4000, 8000, 20000])

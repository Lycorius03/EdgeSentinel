# firmware/firmware_config.py -- 固件侧参数单源（与 configs/thresholds.yaml 同步，2026-08-23）
# MicroPython 无法读 yaml：本文件是 thresholds.yaml 的固件镜像，修改 yaml 后须同步本文件。
# tools/deployment/check_firmware_config.py 可校验二者一致性（防双源漂移）。
#
# --- UDCAT compute（configs/thresholds.yaml 的 udcat.compute）---
UDCAT_COSTS = {"local": 1.0, "expanded": 3.0, "enhanced": 8.0, "global": 15.0}
UDCAT_REDUCTIONS = {
    "local": (0.04, 0.05, 0.06, 0.07, 0.08),
    "expanded": (0.05, 0.10, 0.16, 0.20, 0.22),
    "enhanced": (0.04, 0.08, 0.14, 0.24, 0.30),
    "global": (0.02, 0.05, 0.10, 0.20, 0.38),
}
UDCAT_BUDGET_MS = 20.0
UNCERTAINTY_WEIGHTS = (0.30, 0.20, 0.20, 0.15, 0.15)
DELTA_GAIN = 0.5
#
# --- UDCAT scene（udcat.scene）---
SCENE_CANDIDATE_REF = 5.0
SCENE_WEIGHTS = (0.6, 0.4)
#
# --- UDCAT association（udcat.association）---
GATE_THRESHOLD = 5.991
MEASUREMENT_VAR = 8.0
GATE_K_U = 1.0
GATE_K_V = 0.02
GATE_K_S = 1.0
GATE_TAU_MAX = 15.0
#
# --- UDCAT reacquisition（udcat.reacquisition）---
REACQ_THRESHOLDS = (0, 1, 2, 4, 8, 15)
REACQ_RADIUS_GAIN = 2.5
REACQ_VELOCITY_GAIN = 1.0
REACQ_LOST_GAIN = 6.0
REACQ_MAX_RADIUS = 320.0
REACQ_LOST_AFTER = 30

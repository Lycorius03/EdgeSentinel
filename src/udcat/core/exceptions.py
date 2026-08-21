# common.exceptions - Custom exception classes for EdgeSentinel (created 2026-07-21, last modified 2026-07-21)


class EdgeSentinelError(Exception):
    # Base exception for all EdgeSentinel errors.
    pass


class HardViolationError(EdgeSentinelError):
    # Raised when a hard safety constraint is violated (R1 teleport, R4 severe).
    def __init__(self, rule: str, detail: str = ""):
        self.rule = rule
        self.detail = detail
        super().__init__(f"Hard violation: {rule}" + (f" - {detail}" if detail else ""))


class CalibrationError(EdgeSentinelError):
    # Raised when calibration data is insufficient or invalid.
    pass


class ConfigurationError(EdgeSentinelError):
    # Raised when configuration is invalid or missing required keys.
    pass


class KalmanStabilityError(EdgeSentinelError):
    # Raised when the Kalman filter encounters numerical instability.
    pass


class PerceptionError(EdgeSentinelError):
    # Raised when the perception frontend fails.
    pass


class SymbolizationError(EdgeSentinelError):
    # Raised when symbolization encounters invalid input.
    pass

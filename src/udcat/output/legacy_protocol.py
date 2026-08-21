# File: uart.protocol — Fixed UART output protocol: validates and packs frames for STM32 transmission; INTERFACE FROZEN — DO NOT MODIFY THE OUTPUT FORMAT; output is (cx_offset, detected, area) triple; cx_offset range [-160, +160] maps to (0=center, negative=left, positive=right)

from udcat.core.types import UARTFrame
from udcat.core.constants import CX_OFFSET_MIN, CX_OFFSET_MAX


# Area range constants (uint16)
_AREA_MIN: int = 0
_AREA_MAX: int = 65535


class UARTProtocol:
    # Fixed UART output protocol: validates input values and packs them into a UARTFrame dataclass; the output triple (cx_offset, detected, area) is FROZEN and must not be modified — this is the interface contract with the STM32 controller

    @staticmethod
    def validate_cx_offset(cx_offset: int) -> int:
        # Clamp cx_offset to valid range [-160, 160]; negative=left, 0=center, positive=right; returns clamped integer within [CX_OFFSET_MIN, CX_OFFSET_MAX]
        return max(CX_OFFSET_MIN, min(CX_OFFSET_MAX, cx_offset))

    @staticmethod
    def validate_area(area: int) -> int:
        # Clamp area to valid uint16 range [0, 65535]; returns clamped integer within [0, 65535]
        return max(_AREA_MIN, min(_AREA_MAX, area))

    @classmethod
    def pack_frame(cls, cx_offset: int, detected: bool, area: int) -> UARTFrame:
        # Validate and pack raw values into a UARTFrame; out-of-range values are silently clamped rather than rejected, matching the embedded-systems expectation of graceful degradation
        return UARTFrame(
            cx_offset=cls.validate_cx_offset(cx_offset),
            detected=bool(detected),
            area=cls.validate_area(area),
        )

    @staticmethod
    def is_valid_frame(frame: UARTFrame) -> bool:
        # Structural integrity check: verifies all UARTFrame fields are within declared ranges; does NOT verify semantic correctness (e.g. whether detected==False with non-zero area is meaningful); use before encoding to guard against data corruption
        return (
            isinstance(frame.cx_offset, int)
            and CX_OFFSET_MIN <= frame.cx_offset <= CX_OFFSET_MAX
            and isinstance(frame.detected, bool)
            and isinstance(frame.area, int)
            and _AREA_MIN <= frame.area <= _AREA_MAX
        )

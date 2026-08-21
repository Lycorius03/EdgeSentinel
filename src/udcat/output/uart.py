"""Frozen seven-byte UART protocol for STM32 downstream control."""

import struct

from udcat.core.types import UartFrame


class UARTProtocol:
    """Clamp the logical triple without changing its meaning."""

    @staticmethod
    def validate_cx_offset(cx_offset: int) -> int:
        """Clamp horizontal offset to the frozen signed range."""
        return max(-160, min(160, int(cx_offset)))

    @staticmethod
    def validate_area(area: int) -> int:
        """Clamp area to the frozen unsigned 16-bit range."""
        return max(0, min(65535, int(area)))

    @staticmethod
    def is_valid_frame(frame: UartFrame) -> bool:
        """Validate the logical frame without modifying it."""
        return (
            isinstance(frame.cx_offset, int)
            and -160 <= frame.cx_offset <= 160
            and isinstance(frame.detected, bool)
            and isinstance(frame.area, int)
            and 0 <= frame.area <= 65535
        )

    @staticmethod
    def pack_frame(cx_offset: int, detected: bool, area: int) -> UartFrame:
        """Return a validated logical output frame."""
        return UartFrame(
            UARTProtocol.validate_cx_offset(cx_offset),
            bool(detected),
            UARTProtocol.validate_area(area),
        )


class FrameEncoder:
    """Encode and decode the frozen 7-byte wire frame."""

    START_BYTE = 0xFF

    def encode(self, frame: UartFrame) -> bytes:
        """Encode ``[FF][cx:i16][detected:u8][area:u16][xor]``."""
        if not -160 <= frame.cx_offset <= 160 or not isinstance(frame.detected, bool) or not 0 <= frame.area <= 65535:
            raise ValueError("UART frame fields are out of range")
        payload = struct.pack(">hB H", frame.cx_offset, int(frame.detected), frame.area)
        return bytes([self.START_BYTE]) + payload + bytes([self.checksum(payload)])

    def decode(self, data: bytes) -> UartFrame:
        """Decode and validate a frozen 7-byte frame."""
        if len(data) != 7 or data[0] != self.START_BYTE:
            raise ValueError("UART frame must contain seven bytes and start with 0xFF")
        payload = data[1:6]
        if self.checksum(payload) != data[6]:
            raise ValueError("UART checksum mismatch")
        cx_offset, detected, area = struct.unpack(">hB H", payload)
        return UartFrame(cx_offset, bool(detected), area)

    @staticmethod
    def checksum(payload: bytes) -> int:
        """Return the XOR checksum of payload bytes."""
        result = 0
        for byte in payload:
            result ^= byte
        return result

# uart.frame_encoder - Encodes/decodes UARTFrame to/from a 7-byte UART packet for STM32 (EdgeSentinel); wire format (7 bytes, big-endian): [START_BYTE(0xFF)][cx_offset_high][cx_offset_low][detected][area_high][area_low][CHECKSUM] where Bytes 1-2=signed 16-bit cx_offset, Byte 3=detected flag, Bytes 4-5=unsigned 16-bit area, Byte 6=checksum=XOR of bytes 1-5; START_BYTE excluded from checksum for frame boundary scanning.

import struct

from udcat.core.types import UARTFrame
from udcat.core.constants import CX_OFFSET_MIN, CX_OFFSET_MAX


class FrameEncoder:
    # Encodes a UARTFrame into a 7-byte sequence for UART transmission; also provides decode() for round-trip testing.

    START_BYTE: int = 0xFF
    _AREA_MIN: int = 0
    _AREA_MAX: int = 65535

    # Public API

    def encode(self, frame: UARTFrame) -> bytes:
        # Encode a UARTFrame to a 7-byte packet; raises ValueError if any field is out of range.
        # --- guard clauses ---
        self._guard_frame(frame)

        # --- payload bytes 1-5 ---
        # cx_offset as signed 16-bit big-endian
        cx_bytes: bytes = struct.pack(">h", frame.cx_offset)

        # detected as a single byte
        detected_byte: bytes = b"\x01" if frame.detected else b"\x00"

        # area as unsigned 16-bit big-endian
        area_bytes: bytes = struct.pack(">H", frame.area)

        payload: bytes = cx_bytes + detected_byte + area_bytes

        # --- checksum over payload only ---
        chk: int = self.checksum(payload)

        # --- full frame ---
        return bytes([self.START_BYTE]) + payload + bytes([chk])

    def decode(self, data: bytes) -> UARTFrame:
        # Decode a 7-byte packet back into a UARTFrame (for testing/debugging); raises ValueError on bad length, missing start byte, or checksum mismatch.
        if len(data) != 7:
            raise ValueError(
                f"Frame must be exactly 7 bytes, got {len(data)}"
            )

        if data[0] != self.START_BYTE:
            raise ValueError(
                f"Expected START_BYTE 0x{self.START_BYTE:02X}, "
                f"got 0x{data[0]:02X}"
            )

        payload: bytes = data[1:6]          # bytes 1-5
        expected_chk: int = data[6]         # byte 6

        actual_chk: int = self.checksum(payload)
        if actual_chk != expected_chk:
            raise ValueError(
                f"Checksum mismatch: expected 0x{expected_chk:02X}, "
                f"computed 0x{actual_chk:02X}"
            )

        # Decode fields
        cx_offset: int = struct.unpack(">h", data[1:3])[0]
        detected: bool = data[3] == 0x01
        area: int = struct.unpack(">H", data[4:6])[0]

        return UARTFrame(cx_offset=cx_offset, detected=detected, area=area)

    @staticmethod
    def checksum(data: bytes) -> int:
        # Compute XOR checksum over the given bytes (payload only, excludes START_BYTE); returns 8-bit integer in [0,255].
        result: int = 0
        for b in data:
            result ^= b
        return result

    # Internal helpers

    def _guard_frame(self, frame: UARTFrame) -> None:
        # Raise ValueError if any field is outside its protocol bounds.
        if not (CX_OFFSET_MIN <= frame.cx_offset <= CX_OFFSET_MAX):
            raise ValueError(
                f"cx_offset {frame.cx_offset} out of range "
                f"[{CX_OFFSET_MIN}, {CX_OFFSET_MAX}]"
            )
        if not isinstance(frame.detected, bool):
            raise ValueError(
                f"detected must be bool, got {type(frame.detected).__name__}"
            )
        if not (self._AREA_MIN <= frame.area <= self._AREA_MAX):
            raise ValueError(
                f"area {frame.area} out of range "
                f"[{self._AREA_MIN}, {self._AREA_MAX}]"
            )

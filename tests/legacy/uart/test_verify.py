"""Quick verification script for the UART module."""
import sys
sys.path.insert(0, ".")

from udcat.output import UARTProtocol, FrameEncoder
from udcat.core.types import UARTFrame

# ---- Test protocol ----
p = UARTProtocol()
assert p.validate_cx_offset(-999) == -160
assert p.validate_cx_offset(999) == 160
assert p.validate_cx_offset(42) == 42
print("validate_cx_offset OK")

assert p.validate_area(-1) == 0
assert p.validate_area(99999) == 65535
assert p.validate_area(1000) == 1000
print("validate_area OK")

frame = p.pack_frame(42, True, 1000)
assert frame.cx_offset == 42
assert frame.detected is True
assert frame.area == 1000
print("pack_frame OK")

frame2 = p.pack_frame(-999, False, 99999)
assert frame2.cx_offset == -160
assert frame2.detected is False
assert frame2.area == 65535
print("pack_frame with clamping OK")

assert p.is_valid_frame(frame) is True
assert p.is_valid_frame(frame2) is True
print("is_valid_frame OK")

# ---- Test encoder ----
enc = FrameEncoder()
packet = enc.encode(frame)
assert len(packet) == 7
assert packet[0] == 0xFF
print("encode OK, hex:", packet.hex(" ").upper())

decoded = enc.decode(packet)
assert decoded.cx_offset == 42
assert decoded.detected is True
assert decoded.area == 1000
print("decode / round-trip OK")

assert enc.checksum(b"\x01\x02\x03") == 0x00  # 1^2^3 = 0
assert enc.checksum(b"\xFF\x00") == 0xFF
print("checksum OK")

# ---- Test boundaries ----
# cx_offset at extremes
f_min = p.pack_frame(-160, True, 0)
pkt_min = enc.encode(f_min)
d_min = enc.decode(pkt_min)
assert d_min.cx_offset == -160

f_max = p.pack_frame(160, True, 65535)
pkt_max = enc.encode(f_max)
d_max = enc.decode(pkt_max)
assert d_max.cx_offset == 160
assert d_max.area == 65535
print("boundary values OK")

# ---- Test guards ----
try:
    bad = UARTFrame(cx_offset=-999, detected=True, area=0)
    enc.encode(bad)
    assert False, "should have raised"
except ValueError:
    print("encode ValueError guard OK")

try:
    enc.decode(b"\x00" * 7)
    assert False, "should have raised"
except ValueError:
    print("decode start-byte guard OK")

try:
    enc.decode(b"\xFF\x01\x02\x03\x04\x05\x00")
    assert False, "should have raised"
except ValueError:
    print("decode checksum guard OK")

try:
    enc.decode(b"\xFF\x00")
    assert False, "should have raised"
except ValueError:
    print("decode length guard OK")

print()
print("=== All tests passed ===")

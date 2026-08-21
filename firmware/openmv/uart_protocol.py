# firmware/uart_protocol.py -- MicroPython UART frame packing for OpenMV H7 Plus
# 与 PC 端 uart/frame_encoder.py 保持同一线上格式（冻结接口，禁止改动）:
#   byte0=起始0xFF, byte1-2=cx_offset 有符号16位大端, byte3=detected,
#   byte4-5=area 无符号16位大端, byte6=前5字节XOR校验和(起始字节不参与)
# 仅 MicroPython/OpenMV 环境可运行（import struct 为内置）。
import struct

FRAME_LEN = 7
START_BYTE = 0xFF
CX_OFFSET_MIN = -160
CX_OFFSET_MAX = 160
AREA_MIN = 0
AREA_MAX = 65535


def pack_frame(cx_offset, detected, area):
    # 打包 (cx_offset, detected, area) 为 7 字节帧；越界值静默钳制，与 PC 端行为一致
    cx = max(CX_OFFSET_MIN, min(CX_OFFSET_MAX, int(cx_offset)))
    ar = max(AREA_MIN, min(AREA_MAX, int(area)))
    det = 1 if detected else 0
    payload = struct.pack(">hBH", cx, det, ar)
    checksum = 0
    for b in payload:
        checksum ^= b
    return bytes([START_BYTE]) + payload + bytes([checksum])


def parse_frame(data):
    # 解析 7 字节帧，供 STM32 端测试/调试；长度或校验和不符返回 None
    if len(data) != FRAME_LEN or data[0] != START_BYTE:
        return None
    cx, det, area = struct.unpack(">hBH", bytes(data[1:6]))
    checksum = 0
    for b in data[1:6]:
        checksum ^= b
    if checksum != data[6]:
        return None
    return {"cx_offset": cx, "detected": det == 1, "area": area}

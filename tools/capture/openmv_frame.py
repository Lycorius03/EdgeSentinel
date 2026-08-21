# tools/openmv_frame.py -- 抓取 OpenMV 摄像头实时画面（JPEG 经 VCP 传回 PC 并保存）
# 绕过 MCP frame_capture 的固件版本限制（4.5.0 < 4.5.6），走 REPL。
# 用法: python openmv_frame.py [out.jpg] [width] [height]
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.device.openmv_repl import open_ser, raw_enter

JPEG_RE = re.compile(rb"JPEG:([0-9a-fA-F]+)")

SNAP_CODE = """
import sensor, time, binascii
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.%s)
sensor.skip_frames(80)
img = sensor.snapshot()
# 压缩为 JPEG 并 hex 分块传出
try:
    jpeg = img.compress(quality=85)
except AttributeError:
    jpeg = img.compressed(quality=85)
print('JPEGLEN:' + str(len(jpeg)))
hx = binascii.hexlify(jpeg).decode()
for i in range(0, len(hx), 4000):
    print('JPEG:' + hx[i:i+4000])
print('JPEGEND')
print('SNAP DONE')
"""


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "data/collected/openmv_snapshot.jpg"
    width = sys.argv[2] if len(sys.argv) > 2 else "QVGA"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    framesize = "QVGA"
    if width.lower() == "vga":
        framesize = "VGA"
    elif width.lower() == "qvga":
        framesize = "QVGA"
    elif width.isdigit():
        framesize = "QVGA"  # 简化：数字默认 QVGA，OpenMV framesize 用命名

    ser = open_ser()
    if not raw_enter(ser):
        print("[FRAME] 无法进入 raw REPL")
        ser.close()
        sys.exit(1)

    code = SNAP_CODE % framesize
    ser.write(code.encode())
    ser.write(b"\r\n")
    ser.write(b"\x04")
    buf = b""
    start = time.time()
    while True:
        n = ser.in_waiting
        if n:
            buf += ser.read(n)
        else:
            time.sleep(0.03)
        if b"JPEGEND" in buf or time.time() - start > 40:
            break
    ser.close()

    # 提取 hex 块
    chunks = [m.group(1) for m in JPEG_RE.finditer(buf)]
    if not chunks:
        print("[FRAME] 未收到 JPEG 数据，设备输出:")
        print(buf.decode("utf-8", errors="replace")[:1000])
        sys.exit(1)
    hexdata = b"".join(chunks)
    jpeg = bytes.fromhex(hexdata.decode("ascii"))
    with open(out_path, "wb") as f:
        f.write(jpeg)
    # 打印设备调试信息（JPEG 行折叠）
    clean = JPEG_RE.sub(b"[JPEG chunk]", buf)
    print(clean.decode("utf-8", errors="replace"))
    print("[FRAME] saved %d bytes -> %s" % (len(jpeg), out_path))


if __name__ == "__main__":
    main()

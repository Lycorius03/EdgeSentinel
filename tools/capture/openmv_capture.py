# tools/openmv_capture.py -- USB VCP 直传数据收集（板端攒批 hex -> PC 端写本地 frame.bin）
# 解决 OpenMV 4.5.0 下 REPL 写入无法通过 U 盘模式读取的限制。
# 用法:
#   python openmv_capture.py <out.bin> [seconds] <module.py>... <entry.py>
#   OPENMV_RUN_SECONDS 环境变量可替代 seconds。
# 数据流: 板端每 50 帧 print 'HEX:<hex>'; 本工具正则提取解码写入 out.bin。
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.device.openmv_repl import open_ser, raw_enter

HEX_RE = re.compile(rb"HEX:([0-9a-fA-F]+)")
FRAME_SIZE = 177


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    out_path = sys.argv[1]
    rest = sys.argv[2:]
    seconds = None
    files = []
    for a in rest:
        if a.isdigit() or (a.replace(".", "", 1).isdigit() and "." in a):
            seconds = float(a)
        else:
            files.append(a)
    if seconds is None:
        seconds = float(os.environ.get("OPENMV_RUN_SECONDS", "20"))

    ser = open_ser()
    if not raw_enter(ser):
        print("[CAPTURE] 无法进入 raw REPL")
        ser.close()
        sys.exit(1)

    start = time.time()
    total_frames = 0
    with open(out_path, "wb") as f:
        for idx, path in enumerate(files):
            is_entry = (idx == len(files) - 1)
            with open(path, "rb") as fh:
                code = fh.read().decode("utf-8", errors="replace")
            print("\n=== EXEC: %s ===" % path)
            ser.write(code.encode())
            ser.write(b"\r\n")
            ser.write(b"\x04")
            buf = b""
            last = time.time()
            while True:
                n = ser.in_waiting
                if n:
                    buf += ser.read(n)
                    last = time.time()
                else:
                    time.sleep(0.02)
                if not is_entry and b"\x04\x04>" in buf:
                    break                       # 普通模块执行结束
                if is_entry and time.time() - start > seconds:
                    ser.write(b"\x03")          # 入口限时到点：Ctrl-C
                    time.sleep(0.5)             # 收 entry finally 的剩余 HEX
                    tail = ser.read(ser.in_waiting or 1)
                    buf += tail
                    break
                if time.time() - start > 200:
                    break
            # 提取 HEX 并写入
            for m in HEX_RE.finditer(buf):
                try:
                    blob = bytes.fromhex(m.group(1).decode("ascii"))
                except ValueError:
                    continue
                f.write(blob)
                total_frames += len(blob) // FRAME_SIZE
            # 打印调试信息（HEX 行折叠）
            clean = HEX_RE.sub(b"[HEX:%d bytes]" % FRAME_SIZE, buf)
            sys.stdout.write(clean.decode("utf-8", errors="replace"))
            sys.stdout.flush()
    ser.close()
    print("\n[CAPTURE] done: %d frames (%d bytes) -> %s"
          % (total_frames, total_frames * FRAME_SIZE, out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())

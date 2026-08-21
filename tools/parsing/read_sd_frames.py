# 模块名: tools.read_sd_frames
# 功能: 从 OpenMV SD 卡读取录制的红球帧到 PC（分块传输防截断）
# 所属系统: EdgeSentinel — Phase D 数据采集
# 创建日期: 2026-08-20
# 最后修改: 2026-08-20
# 用法: python read_sd_frames.py [run_id] [out_dir]
#   默认读 /sdcard/record/run_<run_id> 的全部 JPEG 帧 -> out_dir/frame_00000.jpg
#   配合 firmware/record_frames.py 使用（拍摄指导见 developer-log 2026-08-20 记录）。
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.device.openmv_repl import open_ser, raw_enter

HEX_LINE = re.compile(rb"^[0-9a-f]+$", re.MULTILINE)


def main() -> int:
    run_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/ball_video/run_%s" % run_id
    os.makedirs(out_dir, exist_ok=True)
    ser = open_ser()
    if not raw_enter(ser):
        print("[READ_SD] 无法进入 raw REPL")
        ser.close()
        return 1
    code = (
        "import os, binascii\n"
        "p='/sdcard/record/run_%s'\n"
        "fs=sorted([f for f in os.listdir(p) if f.endswith('.jpg')])\n"
        "for f in fs:\n"
        "    d=open(p+'/'+f,'rb').read()\n"
        "    print('F'+str(len(d)))\n"
        "    for i in range(0, len(d), 2000):\n"
        "        print(binascii.hexlify(d[i:i+2000]).decode())\n"
        "    print('E')\n"
        "print('DONE '+str(len(fs)))\n" % run_id
    )
    ser.write(code.encode())
    ser.write(b"\r\n")
    ser.write(b"\x04")
    buf = b""
    saved = 0
    cur_size = 0
    cur_hex = bytearray()
    start = time.time()
    while time.time() - start < 600:
        n = ser.in_waiting
        if n:
            buf += ser.read(n)
        else:
            time.sleep(0.02)
        while True:
            # 提取一行（\r\n 或 \n 结尾）
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line = buf[:nl].rstrip(b"\r")
            buf = buf[nl + 1:]
            if line.startswith(b"F") and line[1:].isdigit():
                cur_size = int(line[1:])
                cur_hex = bytearray()
            elif line == b"E":
                try:
                    blob = bytes.fromhex(cur_hex.decode("ascii"))[:cur_size]
                except ValueError:
                    blob = b""
                if len(blob) == cur_size:
                    open(os.path.join(out_dir, "frame_%05d.jpg" % saved),
                         "wb").write(blob)
                    saved += 1
                cur_hex = bytearray()
                cur_size = 0
            elif line.startswith(b"DONE"):
                ser.close()
                print("[READ_SD] saved %d frames -> %s" % (saved, out_dir))
                return 0
            elif HEX_LINE.match(line) and line:
                cur_hex += line
    ser.close()
    print("[READ_SD] 超时退出，saved %d frames -> %s" % (saved, out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())

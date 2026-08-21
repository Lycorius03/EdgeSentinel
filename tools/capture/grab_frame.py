# 模块名: tools.grab_frame
# 功能: OpenMV 抓帧到 PC + Laplacian 清晰度量化（对焦诊断/验证工具）
# 所属系统: EdgeSentinel — 固件摄像头调试
# 创建日期: 2026-08-20
# 最后修改: 2026-08-20
# 用法: python grab_frame.py [out_prefix] [driver] [res] [frames]
#   out_prefix: 输出文件前缀（默认 .tmp/f，生成 f_000.jpg...）
#   driver: csi(默认) | sensor（对比两种驱动）
#   res: VGA(默认) | QVGA | QQVGA
#   frames: 抓帧数（默认 1，多帧用于帧间一致性诊断）
#   af_mode: none(默认) | trigger | reset（仅 csi，验证 AF 硬件）
#   输出: 保存 JPEG + 打印每帧 Laplacian 方差（清晰度，越大越清晰）。
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.device.openmv_repl import open_ser, raw_enter

FRAME_START_RE = re.compile(rb"FRAME:\d+")
FRAME_END_RE = re.compile(rb"FRAMEEND")

AF_CODES = {
    "none": "",
    "trigger": (
        "cam.ioctl(csi.IOCTL_TRIGGER_AUTO_FOCUS)\n"
        "time.sleep_ms(2500)\n"
        "cam.ioctl(csi.IOCTL_WAIT_ON_AUTO_FOCUS)\n"),
    "reset": (
        "cam.ioctl(csi.IOCTL_RESET_AUTO_FOCUS)\n"
        "time.sleep_ms(200)\n"
        "cam.ioctl(csi.IOCTL_TRIGGER_AUTO_FOCUS)\n"
        "time.sleep_ms(3000)\n"
        "cam.ioctl(csi.IOCTL_WAIT_ON_AUTO_FOCUS)\n"),
}

DRIVER_INIT = {
    "csi": (
        "import csi, time, binascii\n"
        "cam = csi.CSI(); cam.reset()\n"
        "cam.pixformat(csi.RGB565); cam.framesize(csi.%s)\n"
        "cam.snapshot(time=1500)\n"
        "%s\n"
        "SNAP = cam.snapshot\n"),
    "sensor": (
        "import sensor, binascii\n"
        "sensor.reset()\n"
        "sensor.set_pixformat(sensor.RGB565)\n"
        "sensor.set_framesize(sensor.%s)\n"
        "sensor.skip_frames(time=1500)\n"
        "SNAP = sensor.snapshot\n"),
}

FRAME_CODE = (
    "img = SNAP()\n"
    "jpeg = bytes(img.compress(quality=90))\n"
    "print('FRAME:' + str(len(jpeg)))\n"
    "hx = binascii.hexlify(jpeg).decode()\n"
    "for k in range(0, len(hx), 2500):\n"
    "    print('JPEG:' + hx[k:k+2500])\n"
    "print('FRAMEEND')\n")


def main() -> int:
    out_prefix = sys.argv[1] if len(sys.argv) > 1 else ".tmp/f"
    driver = sys.argv[2] if len(sys.argv) > 2 else "csi"
    res = sys.argv[3] if len(sys.argv) > 3 else "VGA"
    frames = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    af_mode = sys.argv[5] if len(sys.argv) > 5 else "none"
    af_code = AF_CODES.get(af_mode, AF_CODES["none"]) if driver == "csi" else ""
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)) or ".", exist_ok=True)
    init = DRIVER_INIT[driver] % (res, af_code) if driver == "csi" else DRIVER_INIT[driver] % res
    code = init + ("for _i in range(%d):\n" % frames) + (
        "".join("    " + ln if ln.strip() else ln
                for ln in FRAME_CODE.splitlines(True)))
    ser = open_ser()
    if not raw_enter(ser):
        print("[GRAB] 无法进入 raw REPL")
        ser.close()
        return 1
    ser.write(code.encode())
    ser.write(b"\r\n")
    ser.write(b"\x04")
    buf = b""
    frame_hex = []
    in_frame = False
    n_frame = 0
    start = time.time()
    while time.time() - start < 60:
        n = ser.in_waiting
        if n:
            buf += ser.read(n)
            while b"\r\n" in buf:
                line, buf = buf.split(b"\r\n", 1)
                if FRAME_START_RE.search(line):
                    in_frame = True
                    frame_hex = []
                elif in_frame and line.startswith(b"JPEG:"):
                    frame_hex.append(line[5:])
                elif in_frame and FRAME_END_RE.search(line):
                    try:
                        jpg = bytes.fromhex(b"".join(frame_hex).decode("ascii"))
                        path = "%s_%03d.jpg" % (out_prefix, n_frame)
                        with open(path, "wb") as f:
                            f.write(jpg)
                        import cv2
                        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            lap = cv2.Laplacian(img, cv2.CV_64F).var()
                            print("[GRAB] %s driver=%s res=%s 帧%d 清晰度=%.1f"
                                  % (path, driver, res, n_frame, lap))
                        else:
                            print("[GRAB] %s JPEG 解码失败" % path)
                    except ValueError:
                        pass
                    in_frame = False
                    frame_hex = []
                    n_frame += 1
                    if n_frame >= frames:
                        ser.close()
                        return 0
        else:
            time.sleep(0.005)
    ser.close()
    print("[GRAB] 超时退出，已收 %d/%d 帧" % (n_frame, frames))
    return 1


if __name__ == "__main__":
    sys.exit(main())

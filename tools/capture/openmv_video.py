# tools/openmv_video.py -- OpenMV 连续抓帧 -> GIF 视频（VCP 直传，兼容固件 4.5.0）
# 用法: python openmv_video.py <out.gif> [frames] [interval_ms] [res]
#   frames       抓取帧数（默认 6）
#   interval_ms  帧间隔（默认 150）
#   res          QVGA(默认) | VGA | QQVGA
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.device.openmv_repl import open_ser, raw_enter

JPEG_RE = re.compile(rb"JPEG:([0-9a-fA-F]+)")
FRAME_START = re.compile(rb"FRAME:(\d+)")

CODE_TEMPLATE = """
import sensor, time, binascii
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.{res})
sensor.skip_frames(80)
for i in range({frames}):
    img = sensor.snapshot()
    jpeg = img.compress(quality=70)
    hx = binascii.hexlify(jpeg).decode()
    print('FRAME:' + str(i))
    for k in range(0, len(hx), 3000):
        print('JPEG:' + hx[k:k+3000])
    print('FRAMEEND')
    time.sleep_ms({interval})
print('VIDEO DONE')
"""


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "data/collected/openmv_video.gif"
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    interval = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    res = sys.argv[4].upper() if len(sys.argv) > 4 else "QVGA"
    if res not in ("QVGA", "VGA", "QQVGA"):
        res = "QVGA"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    ser = open_ser()
    if not raw_enter(ser):
        print("[VIDEO] 无法进入 raw REPL")
        ser.close()
        sys.exit(1)

    code = CODE_TEMPLATE.format(res=res, frames=frames, interval=interval)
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
            time.sleep(0.02)
        if b"VIDEO DONE" in buf or time.time() - start > 90:
            break
    ser.close()

    # 解析帧：按 FRAME:idx 分组
    frame_jpegs = {}  # idx -> bytes
    # 定位所有 FRAME: 标记
    markers = list(FRAME_START.finditer(buf))
    for mi, m in enumerate(markers):
        idx = int(m.group(1))
        seg_start = m.end()
        seg_end = markers[mi + 1].start() if mi + 1 < len(markers) else buf.find(b"VIDEO DONE")
        if seg_end < 0:
            seg_end = len(buf)
        seg = buf[seg_start:seg_end]
        chunks = [g.group(1) for g in JPEG_RE.finditer(seg)]
        if chunks:
            hexdata = b"".join(chunks)
            try:
                frame_jpegs[idx] = bytes.fromhex(hexdata.decode("ascii"))
            except ValueError:
                pass

    if not frame_jpegs:
        print("[VIDEO] 未收到帧，设备输出:")
        print(buf.decode("utf-8", errors="replace")[:800])
        sys.exit(1)

    # 打印摘要（折叠 JPEG）
    clean = JPEG_RE.sub(b"[JPEG]", buf)
    sys.stdout.write(clean.decode("utf-8", errors="replace"))

    # PIL 合并 GIF
    try:
        from PIL import Image
    except ImportError:
        print("[VIDEO] 需要 Pillow 生成 GIF")
        sys.exit(1)
    import io
    ordered = [frame_jpegs[i] for i in sorted(frame_jpegs)]
    imgs = [Image.open(io.BytesIO(j)).convert("RGB") for j in ordered]
    gif_path = out_path
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:],
                 duration=interval, loop=0)
    print("[VIDEO] %d 帧 -> %s (%dx%d, 每帧 %dms)"
          % (len(imgs), gif_path, imgs[0].size[0], imgs[0].size[1], interval))


if __name__ == "__main__":
    main()

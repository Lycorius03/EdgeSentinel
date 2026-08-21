# 模块名: firmware.record_frames
# 功能: 红球运动视频录制（JPEG 帧连续存 SD 卡）
# 所属系统: EdgeSentinel — Phase D 数据采集（红球运动真值）
# 创建日期: 2026-08-20
# 最后修改: 2026-08-20
# 用法: OpenMV REPL 运行（tools/openmv_repl.py run_modules camera record_frames.py）
#       拍完帧在 /sdcard/record/run_<RUN_ID>/frame_XXXXX.jpg；PC 用 tools/read_sd_frames.py 读取。
# 配置: RES/QUALITY/DURATION_SEC/FPS_TARGET/RUN_ID 见下（拍摄前按需调整）。
import os
import time

from camera import init_camera

RES = "VGA"            # QVGA=320x240 | VGA=640x480（VGA 更清晰，红球更易标定）
QUALITY = 70           # JPEG 质量（0-100；70 体积/画质平衡）
DURATION_SEC = 40      # 录制时长（秒）
FPS_TARGET = 15        # 目标帧率（受 SD 写入/JPEG 压缩限制，实际可能更低）
RUN_ID = 1

cam = init_camera(qvga=(RES == "QVGA"), rgb565=True)
out = "/sdcard/record/run_%d" % RUN_ID
for _p in ("/sdcard/record", out):
    try:
        os.mkdir(_p)
    except OSError:
        pass
print("RECORD START: %s @%s quality=%d %ds" % (out, RES, QUALITY, DURATION_SEC))
start = time.ticks_ms()
i = 0
interval = 1000 // FPS_TARGET
while time.ticks_diff(time.ticks_ms(), start) < DURATION_SEC * 1000:
    t0 = time.ticks_ms()
    img = cam.snapshot()
    img.save("%s/frame_%05d.jpg" % (out, i), quality=QUALITY)
    i += 1
    if i % 10 == 0:
        el = max(time.ticks_diff(time.ticks_ms(), t0), 1)
        print("frame %d, %.0fms/frame (~%.1f fps)" % (i, el, 1000.0 / el))
    d = time.ticks_diff(time.ticks_ms(), t0)
    if d < interval:
        time.sleep_ms(interval - d)
print("RECORD DONE: %d frames -> %s" % (i, out))

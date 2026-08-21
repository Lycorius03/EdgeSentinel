# firmware/real_main.py -- 实时目标检测 + 画面叠加（真实摄像头）
# 检测: detect_red_blob（LAB 红色阈值），KF 跟踪，UART 发送 7 字节三元组。
# 画面叠加: 绿色检测框 / 红色十字(未检测) / 黄色数据文本(FPS/cx/det/area/UART/NIS)。
# 保持帧缓冲供 VSCode OpenMV 插件 / OpenMV IDE 帧预览抓取。
# 部署: 复制为 /flash/main.py（开机自启），或插件/IDE Run 本文件。
import sys
sys.path.insert(0, '/flash')
sys.path.insert(0, '/flash/lib')

import time
import math
import binascii
import pyb

from camera import init_camera, snapshot
from board_config import UART_NUM, BAUDRATE, RED_THRESH_1, RED_THRESH_2
from uart_protocol import pack_frame
from mini_pipeline import MiniKF
from hybrid_tracker import CVTracker
from data_collector import FrameState, CHI2_95_2DOF

HOLD_MS = 60          # 保持绘制帧时长(ms)，供帧预览抓取
RED_LABEL = "RED"     # 检测目标标签


def main():
    uart = pyb.UART(UART_NUM, BAUDRATE, timeout_char=1000)
    cam = init_camera()
    kf = MiniKF()
    state = FrameState()
    tracker = CVTracker(red_thresh=[RED_THRESH_1, RED_THRESH_2])
    roi_locked = False

    img = snapshot(cam)
    frame_count = 0
    fps_avg = 0.0
    t_last = time.ticks_ms()
    try:
        while True:
            t0 = time.ticks_ms()
            img = snapshot(cam)
            # --- 检测真实目标（ROI 内红色 blob 高频跟踪）---
            cv = tracker.track(img)
            cx, cy, area, det = cv["cx"], cv["cy"], cv["area"], cv["found"]
            if det:
                if not roi_locked:
                    # 首次命中建立 ROI，后续帧在 ROI 内跟踪
                    side = max(int((area ** 0.5) * 1.2), 24)
                    tracker.set_roi_from_box((cx - side, cy - side, cx + side, cy + side))
                    roi_locked = True
                kf_out = kf.update(cx, cy, u_t=0.3)
            else:
                roi_locked = False
                tracker.roi = None
                kf_out = kf.predict_occluded(state.no_gate_count + 1)
            state.update(det, kf_out["nis"] <= CHI2_95_2DOF, None)

            frame_count += 1
            dt = max(time.ticks_diff(time.ticks_ms(), t_last), 1)
            fps_avg = 0.9 * fps_avg + 0.1 * (1000.0 / dt)
            t_last = time.ticks_ms()

            # --- 检测框 ---
            if det:
                side = int(math.sqrt(area)) if area > 0 else 24
                img.draw_rectangle((int(cx - side // 2), int(cy - side // 2), side, side),
                                   color=(0, 255, 0), thickness=2)
            else:
                img.draw_cross((int(kf_out["cx"]), int(kf_out["cy"])), color=(255, 0, 0))

            # --- UART 发送 ---
            cx_off = int(kf_out["cx"] - img.width() // 2)
            frame_bytes = pack_frame(cx_off, det, int(area))
            uart.write(frame_bytes)
            uart_hex = binascii.hexlify(frame_bytes).decode()

            # --- 数据叠加 ---
            img.draw_string((3, 3),
                            'FPS:%.0f cx:%+d det:%d area:%d' %
                            (fps_avg, cx_off, det, int(area)),
                            color=(255, 255, 0), scale=1)
            img.draw_string((3, 15), 'UART:%s' % uart_hex, color=(255, 255, 0))
            img.draw_string((3, 27), 'NIS:%.1f' % kf_out["nis"], color=(255, 255, 0))

            time.sleep_ms(HOLD_MS)
    except KeyboardInterrupt:
        pass
    print('[RealDetect] done frames=%d' % frame_count)


if __name__ == "__main__":
    main()

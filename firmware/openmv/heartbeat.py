# firmware/heartbeat.py -- EdgeSentinel 最小心跳测试 (current-phase-guide Phase B step 1)
# 验证三项: 1) 摄像头初始化正常  2) UART 物理引脚接线正确(不要与USB调试口搞混)
#           3) STM32 端能正常接收解析假三元组
# 流程: 采一帧 -> 打印 FPS -> UART 发送固定假三元组 (cx_offset=0, detected=True, area=1200)
# 运行: OpenMV IDE 打开本文件点 Run；或由 main.py 分发(RUN_MODE="heartbeat")。
import pyb
import time

from board_config import UART_NUM, BAUDRATE
from camera import init_camera, snapshot
from uart_protocol import pack_frame

FAKE_CX = 0           # 假三元组: cx_offset=0(正中)
FAKE_DETECTED = True
FAKE_AREA = 1200      # 假面积(像素)


def run():
    # 心跳主循环：验证摄像头 + UART 链路；Ctrl-C 退出。
    uart = pyb.UART(UART_NUM, BAUDRATE, timeout_char=1000)
    cam = init_camera()

    print("[Heartbeat] camera OK, UART%d@%d" % (UART_NUM, BAUDRATE))

    fps_alpha = 0.1
    fps = 0.0
    start = time.ticks_ms()
    frame_count = 0

    while True:
        snapshot(cam)
        frame_count += 1
        dt_ms = time.ticks_diff(time.ticks_ms(), start)
        if dt_ms > 0:
            fps = fps_alpha * (frame_count * 1000.0 / dt_ms) + (1 - fps_alpha) * fps
        print("[Heartbeat] frame=%d FPS=%.1f" % (frame_count, fps))

        frame = pack_frame(FAKE_CX, FAKE_DETECTED, FAKE_AREA)
        uart.write(frame)
        time.sleep_ms(20)


if __name__ == "__main__":
    run()

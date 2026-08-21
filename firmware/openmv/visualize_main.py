# firmware/visualize_main.py -- 画面叠加可视化（VSCode OpenMV 插件 / IDE 运行版）
# 依赖: firmware 模块已部署到 /flash/lib（tools/deploy_modules.py）。
# 功能: csi 摄像头 + 全链路 pipeline + 画面叠加（检测框/GT/串口数据/FPS）+
#       每帧向 UART 发送 7 字节三元组。保持帧缓冲供插件/IDE 帧预览抓取。
# 运行: 插件/IDE 打开本文件 -> Run（不烧录，RAM 运行）。Ctrl-C 停止。
import sys
sys.path.insert(0, '/flash')
sys.path.insert(0, '/flash/lib')

import time
import math
import binascii
import pyb

from camera import init_camera, snapshot
from board_config import UART_NUM, BAUDRATE
from uart_protocol import pack_frame
from scenarios import ScenarioConfig
from mini_pipeline import MiniKF, MiniRules
from data_collector import ExperimentConfig, FrameState, collect_metrics

SCENARIO = "smooth"   # 可改: smooth / occlusion / noise / switch / mixed
RUN_ID = 1
HOLD_MS = 100         # 保持绘制帧时长(ms)，供帧预览抓取；调小可提高刷新率


def main():
    print('[Visualize] scenario=%s run=%d' % (SCENARIO, RUN_ID))
    uart = pyb.UART(UART_NUM, BAUDRATE, timeout_char=1000)
    cam = init_camera()
    cfg = ExperimentConfig(scenario=SCENARIO, mode='synthetic', run_id=RUN_ID)
    scen = ScenarioConfig(name=SCENARIO, mode='synthetic')
    state = FrameState()
    kf = MiniKF()
    rules = MiniRules()

    img = snapshot(cam)          # 取一帧（帧缓冲）
    frame_count = 0
    fps_avg = 0.0
    t_last = time.ticks_ms()
    try:
        while True:
            t0 = time.ticks_ms()
            m = collect_metrics(img, scen, cfg, state, kf, rules, t0)
            frame_count += 1
            dt = max(time.ticks_diff(time.ticks_ms(), t_last), 1)
            fps_avg = 0.9 * fps_avg + 0.1 * (1000.0 / dt)
            t_last = time.ticks_ms()

            # --- 检测框（KF 跟踪位置 + area 尺寸）---
            cx, cy = m['kalman_cx'], m['kalman_cy']
            area = m['area']
            side = int(math.sqrt(area)) if area > 0 else 24
            if m['detected']:
                img.draw_rectangle((int(cx - side // 2), int(cy - side // 2), side, side),
                                   color=(0, 255, 0), thickness=2)
            else:
                img.draw_cross((int(cx), int(cy)), color=(255, 0, 0))
            # GT 位置（synthetic 已知）
            img.draw_circle((int(m['gt_cx']), int(m['gt_cy']), 6), color=(0, 0, 255), thickness=1)

            # --- UART 发送 7 字节三元组 ---
            frame_bytes = pack_frame(m['cx_offset'], m['detected'], m['area'])
            uart.write(frame_bytes)
            uart_hex = binascii.hexlify(frame_bytes).decode()

            # --- 数据文本叠加 ---
            img.draw_string((3, 3),
                            'FPS:%.0f cx:%+d det:%d area:%d' %
                            (fps_avg, m['cx_offset'], m['detected'], m['area']),
                            color=(255, 255, 0), scale=1)
            img.draw_string((3, 15), 'UART:%s' % uart_hex, color=(255, 255, 0))
            img.draw_string((3, 27),
                            'NIS:%.1f conf:%.2f FSM:%d' %
                            (m['nis'], m['final_confidence'], m['fsm_state']),
                            color=(255, 255, 0))

            # --- 保持绘制帧（供插件/IDE 帧预览抓取），再取新帧 ---
            time.sleep_ms(HOLD_MS)
            img = snapshot(cam)
    except KeyboardInterrupt:
        pass
    print('[Visualize] done frames=%d' % frame_count)


if __name__ == "__main__":
    main()

# 模块名: firmware.record_sequence
# 功能: 时序录制——完整链路采集(51字段→frame.bin) + JPEG 帧存 SD + 关键字段串口上报
# 所属系统: EdgeSentinel — Phase C 时序数据采集
# 创建日期: 2026-08-20
# 最后修改: 2026-08-20
# 参数: %%DURATION%%(秒) / %%RUN_ID%%(轮次) / %%SCENARIO%%(场景)，由 tools/openmv_live.py 替换后推送。
# 依赖: /flash/lib 全部固件模块（tools/deploy_modules.py 部署）。
# 产物: /sdcard/record/run_<id>/frame_XXXXX.jpg + frame.bin(51字段) + REC/RECSTAT/RECORD_DONE 串口行。
import os
import sys
import time
import binascii

sys.path.insert(0, '/flash/lib')
sys.modules.pop('board_config', None)   # 强制读最新部署的配置（REPL 会话会缓存旧模块）
from camera import init_camera, snapshot
from scenarios import ScenarioConfig
from mini_pipeline import MiniKF, MiniRules
try:
    from yolox_detect import YOLOXDetector
except ImportError:
    YOLOXDetector = None   # NN 已移除（yolox_detect 归档），本录制为纯 CV 高频
from hybrid_tracker import CVTracker, HybridScheduler
from board_config import MODEL_PATH, RED_THRESH_1, RED_THRESH_2
from data_collector import (ExperimentConfig, FrameState, collect_metrics,
                            pack_record, RingBuffer, RING_CAPACITY)

DURATION_SEC = %%DURATION%%
RUN_ID = %%RUN_ID%%
SCENARIO = "%%SCENARIO%%"
QUALITY = 80

cam = init_camera(qvga=False, rgb565=True)   # VGA 640x480
out = "/sdcard/record/run_%d" % RUN_ID
for _p in ("/sdcard/record", out):
    try:
        os.mkdir(_p)
    except OSError:
        pass
bin_path = out + "/frame.bin"

cfg = ExperimentConfig(scenario=SCENARIO, mode="real", run_id=RUN_ID)
scen = ScenarioConfig(name=SCENARIO, mode="real", frame_w=640, frame_h=480)
state = FrameState()
kf = MiniKF()
rules = MiniRules()
detector = YOLOXDetector(MODEL_PATH) if YOLOXDetector is not None else None
tracker = CVTracker(red_thresh=[RED_THRESH_1, RED_THRESH_2], roi_pad=2.5)
scheduler = HybridScheduler(schedule="fixed", nn_period_ms=999999)   # 纯 CV 高频录制：NN 几乎不触发，帧率高
ring = RingBuffer(RING_CAPACITY)

start = time.ticks_ms()
i = 0
while time.ticks_diff(time.ticks_ms(), start) < DURATION_SEC * 1000:
    t0 = time.ticks_ms()
    img = snapshot(cam)
    m = collect_metrics(img, scen, cfg, state, kf, rules, detector, t0,
                        tracker=tracker, scheduler=scheduler)
    img.save("%s/frame_%05d.jpg" % (out, i), quality=QUALITY)
    ring.push(pack_record(m))
    i += 1
    if i % 10 == 0:
        with open(bin_path, "ab") as f:
            f.write(ring.drain())
    print("REC:%d,%d,%d,%d,%.3f,%.3f,%.2f,%.2f,%d,%d,%.2f,%.2f" % (
        i, m["timestamp_ms"], m["cx_offset"], m["detected"],
        m["detector_confidence"], m["final_confidence"], m["nis"], m["u_t"],
        m["fsm_state"], m["area"], m["rho_R1"], m["rho_R5"]))
    if i % 10 == 0:
        fps = i * 1000.0 / max(time.ticks_diff(time.ticks_ms(), start), 1)
        print("RECSTAT:%.1f,%d" % (fps, i))
    if i % 5 == 0:
        # 录制预览推流：每 5 帧推一帧 JPEG，web 画面实时动
        pj = bytes(img.compress(quality=70))
        print("FRAME:" + str(len(pj)))
        ph = binascii.hexlify(pj).decode()
        for k in range(0, len(ph), 2500):
            print("JPEG:" + ph[k:k+2500])
        print("FRAMEEND")
tail = ring.drain()
if tail:
    with open(bin_path, "ab") as f:
        f.write(tail)
print("RECORD_DONE:%d,%s" % (i, out))

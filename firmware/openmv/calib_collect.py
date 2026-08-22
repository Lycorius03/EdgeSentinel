# firmware/calib_collect.py -- NIS/R 标定专用采集：记录原始 blob 测量 + KF 输出
# 目的: R_DRIFT 诊断（真实创新方差 << R=8 假设）需要原始测量序列才能在 PC 端
#       重放 KF 扫参重标定 R_base/k_R。本脚本每帧把原始 blob (cx,cy,area)、
#       KF 输出、NIS、R_adapted 写 /sdcard/experiments/<ts>/calib.jsonl。
# 部署: 与 data_collector 相同方式推送到 /flash/lib 或直接 REPL run。
import sys
sys.path.insert(0, '/flash')
sys.path.insert(0, '/flash/lib')

import time
import json
import os
import pyb

from camera import init_camera, snapshot
from board_config import RED_THRESH_1, RED_THRESH_2
from mini_pipeline import MiniKF
from hybrid_tracker import CVTracker

cam = init_camera()
kf = MiniKF()
tracker = CVTracker(red_thresh=[RED_THRESH_1, RED_THRESH_2])
roi_locked = False

ts = time.localtime()
run_dir = '/sdcard/experiments/%04d%02d%02d_%02d%02d%02d' % (ts[0], ts[1], ts[2], ts[3], ts[4], ts[5])
try:
    os.mkdir('/sdcard/experiments')
except OSError:
    pass
try:
    os.mkdir(run_dir)
except OSError:
    pass
log = open(run_dir + '/calib.jsonl', 'w')
print('[CALIB] writing %s/calib.jsonl' % run_dir)

start = time.ticks_ms()
n = 0
try:
    while time.ticks_diff(time.ticks_ms(), start) < 29000:
        img = snapshot(cam)
        cv = tracker.track(img)
        cx, cy, area, det = cv['cx'], cv['cy'], cv['area'], cv['found']
        if det:
            if not roi_locked:
                side = max(int((area ** 0.5) * 1.2), 24)
                tracker.set_roi_from_box((cx - side, cy - side, cx + side, cy + side))
                roi_locked = True
            kf_out = kf.update(cx, cy, u_t=0.3)
        else:
            roi_locked = False
            tracker.roi = None
            kf_out = kf.predict_occluded(1)
        n += 1
        rec = {'f': n, 'det': int(det), 'raw_cx': cx, 'raw_cy': cy, 'raw_area': area,
               'kcx': kf_out['cx'], 'kcy': kf_out['cy'], 'nis': kf_out['nis'],
               'R': kf_out['R']}
        log.write(json.dumps(rec) + '\n')
        if n % 50 == 0:
            log.flush()
except KeyboardInterrupt:
    pass
finally:
    log.close()
print('[CALIB] done frames=%d' % n)

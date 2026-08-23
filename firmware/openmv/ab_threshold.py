# firmware/ab_threshold.py -- 同帧 A/B：紧阈值 vs 双阈值（运动鲁棒性对照）
# 同一帧分别用 [RED_THRESH_1]（紧）与 [RED_THRESH_1, RED_THRESH_2]（双）跑 find_blobs，
# 统计各自「检出任何 blob」的帧占比与平均 blob 数——匹配采样，消除两次采集运动幅度差异。
# 用法：openmv_repl.py run <本文件> <秒数>（运行期间请大幅快速甩动红球）
import time

from camera import init_camera
from board_config import RED_THRESH_1, RED_THRESH_2

N = 60
AREA_MIN = 30
cam = init_camera(qvga=True, rgb565=True)
tight = [RED_THRESH_1]
dual = [RED_THRESH_1, RED_THRESH_2]
t_det = 0
d_det = 0
t_cand = 0
d_cand = 0
print("AB-START: sweep the ball fast and wide for %d frames" % N)
for i in range(N):
    img = cam.snapshot()
    tb = img.find_blobs(tight, pixels_threshold=AREA_MIN, area_threshold=AREA_MIN, merge=True)
    db = img.find_blobs(dual, pixels_threshold=AREA_MIN, area_threshold=AREA_MIN, merge=True)
    if tb:
        t_det += 1
        t_cand += len(tb)
    if db:
        d_det += 1
        d_cand += len(db)
    time.sleep_ms(80)
print("AB-RESULT N=%d TIGHT_DET %.3f (cand %.2f) DUAL_DET %.3f (cand %.2f)" % (
    N, t_det / N, (t_cand / t_det) if t_det else 0.0,
    d_det / N, (d_cand / d_det) if d_det else 0.0))

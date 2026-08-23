# firmware/calib_lab.py -- 板端 LAB 阈值标定（2026-08-23）
# 协议：把红球握在画面中央（±70px 容差），脚本连拍 N 帧并网格搜索 LAB 阈值，
# 按「中心检出率最高 + 候选数最少」选优。免拉帧到 PC，设备上直接完成。
# 用法：openmv_repl.py run <本文件> <秒数>（运行期间请保持红球在画面中央）
import time

from camera import init_camera

N_FRAMES = 15          # 连拍帧数
CENTER_TOL = 70        # 中心容差 px（QVGA 320x240）
AREA_MIN = 30
AREA_MAX = 20000
L_RANGE = (12, 84)     # 亮度带固定（红球亮度区间宽，非判别轴）
GRID_A_LO = (0, 8, 16)
GRID_A_HI = (45, 60, 80)
GRID_B_LO = (-8, 0)
GRID_B_HI = (30, 45)

cam = init_camera(qvga=True, rgb565=True)
cx0 = cam.width() // 2
cy0 = cam.height() // 2

# 预生成候选阈值（L 固定，网格搜索 A/B 判别轴）
thresholds = []
for a_lo in GRID_A_LO:
    for a_hi in GRID_A_HI:
        if a_hi <= a_lo:
            continue
        for b_lo in GRID_B_LO:
            for b_hi in GRID_B_HI:
                if b_hi <= b_lo:
                    continue
                thresholds.append((L_RANGE[0], L_RANGE[1], a_lo, a_hi, b_lo, b_hi))
print("CALIB-LAB: %d thresholds x %d frames" % (len(thresholds), N_FRAMES))

# 累计每阈值的检出帧数与命中帧候选数
det_counts = [0] * len(thresholds)
cand_sums = [0] * len(thresholds)
for fi in range(N_FRAMES):
    img = cam.snapshot()
    for ti, thresh in enumerate(thresholds):
        blobs = img.find_blobs([thresh], pixels_threshold=AREA_MIN,
                               area_threshold=AREA_MIN, merge=True)
        hit = False
        for b in blobs:
            bx = b.cx if hasattr(b, "cx") else b.cx()
            by = b.cy if hasattr(b, "cy") else b.cy()
            ba = b.area if hasattr(b, "area") else b.area()
            if abs(bx - cx0) <= CENTER_TOL and abs(by - cy0) <= CENTER_TOL:
                if AREA_MIN <= ba <= AREA_MAX:
                    hit = True
                    break
        if hit:
            det_counts[ti] += 1
            cand_sums[ti] += len(blobs)
    print("frame %d/%d done" % (fi + 1, N_FRAMES))
    time.sleep_ms(100)

# 按 (检出率, -平均候选数) 排序
ranked = []
for ti, thresh in enumerate(thresholds):
    rate = det_counts[ti] / N_FRAMES
    mean_c = (cand_sums[ti] / det_counts[ti]) if det_counts[ti] else 99.0
    ranked.append((rate, -mean_c, thresh))
ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
print("CALIB-LAB RESULT (det_rate, mean_candidates, LAB threshold):")
for rate, neg_c, t in ranked[:5]:
    print("%.2f  %.2f  (%d,%d,%d,%d,%d,%d)" % (rate, -neg_c, t[0], t[1], t[2], t[3], t[4], t[5]))

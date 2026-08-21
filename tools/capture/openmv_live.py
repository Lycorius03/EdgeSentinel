# tools/openmv_live.py -- OpenMV 实时画面 + 时序录制控制 + 全指标可视化
# 模式:
#   stream  板端无限抓帧推流（MJPEG）+ 清晰度实时量化（对焦/预览用）
#   record  板端跑 firmware/record_sequence.py 完整链路采集: JPEG 帧存 SD + 51字段写 frame.bin
#           每帧 REC 行经串口上报 -> PC 实时显示时序字段; 到时长自动停并恢复推流
# 用法: python openmv_live.py [port] [res] [host]
#   res: QQVGA(默认) | QVGA | VGA（预览分辨率; 录制固定 VGA）
#   数据端点: /status JSON、/csv 清晰度历史、/record POST 开始录制、/stop POST 紧急停止
import json
import os
import re
import sys
import time
import threading
import http.server
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openmv_repl import open_ser, raw_enter, raw_exec

FRAME_START_RE = re.compile(rb"FRAME:\d+")
FRAME_END_RE = re.compile(rb"FRAMEEND")
REC_RE = re.compile(
    rb"REC:(\d+),(\d+),(-?\d+),(\d+),([\d.]+),([\d.]+),([\d.-]+),([\d.]+),"
    rb"(\d+),(\d+),([\d.-]+),([\d.-]+)")
RECSTAT_RE = re.compile(rb"RECSTAT:([\d.]+),(\d+)")
REC_DONE_RE = re.compile(rb"RECORD_DONE:(\d+),(.+)")
DET_RE = re.compile(
    rb"DET:(-?\d+),(\d+),(\d+)(?:,(\d+),(\d+),(\d+),(\d+))?")
MET_RE = re.compile(rb"MET:([\d.-]+),([\d.-]+),([\d.-]+)")

STREAM_CODE_TEMPLATE = """import csi, time, binascii, sys, gc
sys.path.insert(0, '/flash/lib')
for m in ('board_config', 'mini_pipeline', 'yolox_detect', 'hybrid_tracker', 'oosm'):
    sys.modules.pop(m, None)
from board_config import MODEL_PATH, RED_THRESH_1, RED_THRESH_2
from mini_pipeline import MiniKF, CHI2_95_2DOF
try:
    from yolox_detect import YOLOXDetector
except ImportError:
    YOLOXDetector = None
from hybrid_tracker import CVTracker, HybridScheduler
try:
    from oosm import OOSMBuffer
except ImportError:
    OOSMBuffer = None
cam = csi.CSI(); cam.reset()
cam.pixformat(csi.RGB565); cam.framesize(csi.{res})
cam.snapshot(time=1500)
IW = cam.width()
IH = cam.height()
gc.collect()
detector = YOLOXDetector(MODEL_PATH, img_w=IW, img_h=IH) if YOLOXDetector is not None else None
tracker = CVTracker(red_thresh=[RED_THRESH_1, RED_THRESH_2], img_w=IW, img_h=IH)
scheduler = HybridScheduler(schedule='trigger', nn_period_ms=5000, nn_min_gap_ms=600,
                            v3_triggers=True, trigger_delta=220.0)
kf = MiniKF()
last_cv = {"found": False, "cx": 0.0, "cy": 0.0, "area": 0.0, "color_match": 0.0, "shape_score": 0.0}
prev_cx = IW / 2.0
prev_area = 0.0
pos_var = kf.P[0] + kf.P[1]
lost_frames = 0
R3_W_MAX = 5
oosm_buf = OOSMBuffer(size=40, q_acc=0.5) if OOSMBuffer is not None else None
trig_times = []
NN_R = 8.0
print('LIVE_READY')
while True:
    img = cam.snapshot()
    now = time.ticks_ms()
    box = None
    # R3 遮挡窗口：丢失但未超窗 → KF 外推维持（不触发 NN，避免卡顿）
    if 0 < lost_frames < R3_W_MAX:
        run_nn = False
    else:
        run_nn = scheduler.should_run_nn(now, last_cv, None, prev_cx, prev_area, pos_var)
    if run_nn and detector is not None:
        # 触发预算硬上限：2s 内最多 1 次 NN（超限则抑制，纯 KF+CV 维持）
        cutoff = now - 2000
        trig_times = [t for t in trig_times if t >= cutoff]
        if len(trig_times) < 1:
            t0 = now
            dets = detector.detect(img)
            t_after = time.ticks_ms()
            if dets:
                x1, y1, x2, y2, score = dets[0]
                x1 = max(0, int(x1)); y1 = max(0, int(y1))
                x2 = min(IW, int(x2)); y2 = min(IH, int(y2))
                box = (x1, y1, x2, y2)
                tracker.set_roi_from_box(box)
                tracker.set_ref_from_box(box)
                ccx = (x1 + x2) / 2.0
                ccy = (y1 + y2) / 2.0
                # OOSM：NN 结果对应 t0 图像时刻，回溯更新 + 前向重演（消除 NIS 爆表）
                res = oosm_buf.apply_late_measurement(t0, t_after, ccx, ccy, NN_R) if oosm_buf is not None else None
                if res:
                    kf.x = res["x"]
                    kf.P = res["p"]
                    # 修复：_last_z 必须用 OOSM 修正后的当前估计(t_after)，不能用 t0 旧测量。
                    # 否则下帧差分 EMA 速度 = (观测 - 664ms旧位置)/1帧 → 速度爆炸 → NIS 爆 → det=0 丢球。
                    kf._last_z = (kf.x[0], kf.x[1])
                else:
                    kf.recapture_correction(ccx, ccy, 1.0)
                scheduler.on_nn_result(t_after, True)
                last_cv = {"found": True, "cx": ccx, "cy": ccy, "area": float((x2 - x1) * (y2 - y1)), "color_match": 1.0, "shape_score": 1.0}
            else:
                scheduler.on_nn_result(t_after, False)
            trig_times.append(t0)
        else:
            scheduler.on_nn_result(now, False)
    else:
        # CV 高频跟踪：ROI 内 + 身份签名（面积匹配目标参考）防跳转到背景红物
        cv = tracker.track(img)
        if cv["found"] and cv["similarity"] >= 0.35:
            last_cv = {"found": True, "cx": cv["cx"], "cy": cv["cy"],
                       "area": cv["area"], "shape_score": cv["shape_score"],
                       "color_match": 1.0, "similarity": cv["similarity"]}
            box = cv["box"]
            lost_frames = 0
        else:
            # 外观弱匹配或未找到：进入 R3 遮挡窗口（KF 外推维持，不立即丢失/触发）
            lost_frames += 1
            last_cv = {"found": False, "cx": 0.0, "cy": 0.0, "area": 0.0,
                       "shape_score": 0.0, "similarity": 0.0}
    if last_cv["found"]:
        kf_out = kf.update(last_cv["cx"], last_cv["cy"], 0.5)
        meas_area = last_cv["area"]
    else:
        kf_out = kf.predict_occluded(occluded_frames=1)
        meas_area = 0
    if oosm_buf is not None:
        oosm_buf.push(time.ticks_ms(), kf.x, kf.P)   # 记录状态历史（OOSM 回溯用）
    pos_var = kf.P[0] + kf.P[1]     # 事件触发输入：KF 位置方差和
    if meas_area > 0:
        half = max(24, int((meas_area ** 0.5) * 0.6))   # 目标半尺寸
    else:
        half = 40
    # ROI 自适应速度：快速移动时按帧间速度外扩搜索半径，防球移出 ROI
    rx = half * 2.2 + abs(kf_out.get("vx", 0.0)) * 1.5
    ry = half * 2.2 + abs(kf_out.get("vy", 0.0)) * 1.5
    tracker.set_roi_center(kf_out["cx"], kf_out["cy"], rx, ry)
    cx_out = int(kf_out["cx"] - IW // 2)
    # SAMC 尺度自适应多线索置信度（见 docs/theory-scale-adaptive-confidence.md）
    shape = last_cv.get("shape_score", 0.0) if last_cv["found"] else 0.0
    nis = kf_out["nis"]
    # SAMC 简化：形状 + 位置一致性（NIS），颜色线索实测不可靠（红球 LAB 均值低）
    C = shape * 0.5 + max(0.0, 1.0 - nis / (2.0 * CHI2_95_2DOF)) * 0.5
    det = 1 if (last_cv["found"] and C >= 0.4 and nis <= 2.0 * CHI2_95_2DOF) else 0
    rho1_v = 48.0 - abs(kf_out["cx"] - prev_cx)   # R1 鲁棒性（用上一帧 prev_cx）
    prev_cx = kf_out["cx"]
    if last_cv["found"]:
        prev_area = meas_area
    if box:
        print('DET:%d,%d,%d,%d,%d,%d,%d' % (cx_out, det, int(meas_area),
                                            box[0], box[1], box[2], box[3]))
    else:
        print('DET:%d,%d,%d' % (cx_out, det, int(meas_area)))
    nis_v = kf_out.get("nis", 0.0)
    print('MET:%.2f,%.1f,%.1f' % (nis_v, rho1_v, CHI2_95_2DOF - nis_v))
    jpeg = bytes(img.compress(quality=60))
    print('FRAME:' + str(len(jpeg)))
    hx = binascii.hexlify(jpeg).decode()
    for k in range(0, len(hx), 2500):
        print('JPEG:' + hx[k:k+2500])
    print('FRAMEEND')
"""


def make_record_code(template, duration, run_id, scenario):
    # 替换 firmware/record_sequence.py 的占位符
    return (template
            .replace("%%DURATION%%", str(duration))
            .replace("%%RUN_ID%%", str(run_id))
            .replace("%%SCENARIO%%", scenario))


def switch_code(ser, code, tries=4):
    # 中断当前脚本并推送新代码。推流中 Ctrl-C 中断 + 推送长代码存在传输竞态
    #（板端 SyntaxError），故分段写入 + 推送后验证 Traceback，失败重试整个序列。
    for _ in range(tries):
        ser.write(b"\x03")
        time.sleep(0.5)
        if raw_enter(ser):
            ser.write(b"\x03")   # raw REPL 内 Ctrl-C：清空输入缓冲（防残留混入代码）
            time.sleep(0.4)
            ser.reset_input_buffer()
            for k in range(0, len(code), 500):
                ser.write(code[k:k + 500].encode())
                time.sleep(0.05)
            ser.write(b"\r\n")
            ser.write(b"\x04")
            end = time.time() + 2.5
            out = b""
            while time.time() < end:
                n = ser.in_waiting
                if n:
                    out += ser.read(n)
                else:
                    time.sleep(0.05)
            if b"SyntaxError" not in out and b"ImportError" not in out:
                return True
            ser.write(b"\x03")   # 推送后立即报错：中断并重试
    return False


class LiveState:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpg = None
        self.frame_count = 0
        self.fps = 0.0
        self.sharpness = 0.0
        self.peak = 0.0
        self.bright = 0.0
        self.contrast = 0.0
        self.region = [[0.0] * 3 for _ in range(3)]
        self.history = deque(maxlen=240)
        self.mode = "stream"              # stream | record
        self.pending_record = None        # (duration, run_id, scenario)
        self.pending_stop = False
        self.rec_metrics = {}
        self.rec_frames = 0
        self.rec_fps = 0.0
        self.rec_done = False
        self.rec_dir = ""
        self.rec_start = 0.0
        self.rec_elapsed = 0.0
        self.rec_duration = 0
        self.det = (0, 0, 0, None)   # (cx_offset, detected, area, bbox4)
        self.met = {}                # 实时诊断: {nis, rho1, rho5}


def compute_sharpness(jpg):
    # JPEG bytes -> (全图Laplacian方差, 3x3网格方差, 亮度均值, 对比度std)
    import cv2
    import numpy as np
    arr = np.frombuffer(jpg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    lap = cv2.Laplacian(img, cv2.CV_64F)
    full = float(lap.var())
    grid = [[float(lap[i * h // 3:(i + 1) * h // 3,
                     j * w // 3:(j + 1) * w // 3].var())
             for j in range(3)] for i in range(3)]
    return full, grid, float(img.mean()), float(img.std())


def overlay_detection(jpg, det):
    # 在 JPEG 帧上画检测框（真实 bbox）+ 状态栏；未检测时显示红色 Object Lost。
    import cv2
    import numpy as np
    arr = np.frombuffer(jpg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jpg
    h, w = img.shape[:2]
    cx, detected, area, box = det
    if detected and box:
        x1, y1, x2, y2 = box
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        # 外圈光晕（半透明绿光）
        halo = img.copy()
        cv2.rectangle(halo, (x1, y1), (x2, y2), (0, 230, 60), 12)
        halo = cv2.GaussianBlur(halo, (15, 15), 0)
        img = cv2.addWeighted(halo, 0.35, img, 0.65, 0)
        # 主框（画面只画绿框；数据放页面下方表格）
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 230, 60), 2)
    else:
        tw = cv2.getTextSize("Object Lost", cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0]
        tx = (w - tw[0]) // 2
        ty = h // 2
        cv2.rectangle(img, (tx - 12, ty - tw[1] - 10),
                      (tx + tw[0] + 12, ty + 10), (10, 10, 10), -1)
        cv2.putText(img, "Object Lost", (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 40, 230), 3)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return enc.tobytes() if ok else jpg


def reader_thread(state, ser, stream_code, rec_template):
    """统一串口读循环：stream 解析 JPEG 推流，record 解析 REC 时序字段"""
    ser.write(stream_code.encode())
    ser.write(b"\r\n")
    ser.write(b"\x04")
    buf = b""
    frame_hex = []
    in_frame = False
    t0 = time.time()
    n0 = 0
    while True:
        if state.pending_record is not None:
            dur, rid, scen = state.pending_record
            state.pending_record = None
            if switch_code(ser, make_record_code(rec_template, dur, rid, scen)):
                state.mode = "record"
                state.rec_start = time.time()
                state.rec_duration = dur
                state.rec_done = False
                state.rec_frames = 0
                state.rec_metrics = {}
                t0, n0 = time.time(), 0
            else:
                state.mode = "stream"
        elif state.pending_stop:
            state.pending_stop = False
            if state.mode == "record":
                ser.write(b"\x03")
                time.sleep(0.5)
                switch_code(ser, stream_code)
                state.mode = "stream"
        if state.mode == "record" and time.time() - state.rec_start > state.rec_duration + 15:
            # 超时保护：录制脚本未正常结束则中断恢复推流，避免卡死
            switch_code(ser, stream_code)
            state.mode = "stream"
        n = ser.in_waiting
        if n:
            buf += ser.read(n)
            while b"\r\n" in buf:
                line, buf = buf.split(b"\r\n", 1)
                if not line:
                    continue
                if state.mode == "record":
                    m = REC_DONE_RE.search(line)
                    if m:
                        state.rec_frames = int(m.group(1))
                        state.rec_dir = m.group(2).decode(errors="replace")
                        state.rec_done = True
                        state.rec_elapsed = time.time() - state.rec_start
                        switch_code(ser, stream_code)
                        state.mode = "stream"
                        continue
                    m = RECSTAT_RE.search(line)
                    if m:
                        state.rec_fps = float(m.group(1))
                        state.rec_frames = int(m.group(2))
                        continue
                    m = REC_RE.search(line)
                    if m:
                        state.rec_metrics = {
                            "frame": int(m.group(1)), "ts": int(m.group(2)),
                            "cx": int(m.group(3)), "det": int(m.group(4)),
                            "conf": float(m.group(5)), "final": float(m.group(6)),
                            "nis": float(m.group(7)), "u": float(m.group(8)),
                            "fsm": int(m.group(9)), "area": int(m.group(10)),
                            "rho1": float(m.group(11)), "rho5": float(m.group(12)),
                        }
                        continue
                    # 录制预览：解析 FRAME/JPEG/FRAMEEND 行，画面实时动
                    if FRAME_START_RE.search(line):
                        in_frame = True
                        frame_hex = []
                    elif in_frame and line.startswith(b"JPEG:"):
                        frame_hex.append(line[5:])
                    elif in_frame and FRAME_END_RE.search(line):
                        try:
                            jpg = bytes.fromhex(b"".join(frame_hex).decode("ascii"))
                            with state.lock:
                                state.jpg = jpg
                        except ValueError:
                            pass
                        in_frame = False
                        frame_hex = []
                else:
                    m = DET_RE.search(line)
                    if m:
                        box = None
                        if m.group(4):
                            box = (int(m.group(4)), int(m.group(5)),
                                   int(m.group(6)), int(m.group(7)))
                        state.det = (int(m.group(1)), int(m.group(2)),
                                     int(m.group(3)), box)
                        continue
                    m = MET_RE.search(line)
                    if m:
                        state.met = {"nis": float(m.group(1)),
                                     "rho1": float(m.group(2)),
                                     "rho5": float(m.group(3))}
                        continue
                    if FRAME_START_RE.search(line):
                        in_frame = True
                        frame_hex = []
                    elif in_frame and line.startswith(b"JPEG:"):
                        frame_hex.append(line[5:])
                    elif in_frame and FRAME_END_RE.search(line):
                        try:
                            jpg = bytes.fromhex(b"".join(frame_hex).decode("ascii"))
                            with state.lock:
                                state.jpg = jpg
                                state.frame_count += 1
                        except ValueError:
                            pass
                        in_frame = False
                        frame_hex = []
                        now = time.time()
                        if now - t0 >= 5:
                            with state.lock:
                                state.fps = (state.frame_count - n0) / (now - t0)
                            t0, n0 = now, state.frame_count
        else:
            time.sleep(0.005)


def sharpness_worker(state):
    """每 0.4s 采样最新帧算清晰度/网格/亮度，更新峰值与历史曲线"""
    t0 = time.time()
    while True:
        with state.lock:
            jpg = state.jpg
        if jpg:
            res = compute_sharpness(jpg)
            if res:
                full, grid, bright, contrast = res
                with state.lock:
                    state.sharpness = full
                    state.region = grid
                    state.bright = bright
                    state.contrast = contrast
                    if full > state.peak:
                        state.peak = full
                    state.history.append((round(time.time() - t0, 1),
                                          round(full, 1)))
        time.sleep(0.4)


HTML = """<!DOCTYPE html><html><head><meta charset='utf-8'>
<meta http-equiv='Cache-Control' content='no-cache, no-store, must-revalidate'>
<meta http-equiv='Pragma' content='no-cache'>
<meta http-equiv='Expires' content='0'>
<title>OpenMV 采集平台</title><style>
body{font-family:sans-serif;background:#111;color:#eee;margin:12px}
h2{text-align:center;margin:6px 0}
.main{display:flex;gap:14px;flex-wrap:wrap;justify-content:center}
.video{text-align:center}
img{border:1px solid #444;border-radius:6px;width:min(640px,92vw)}
.panel{background:#181818;border:1px solid #333;border-radius:8px;padding:10px 14px;min-width:300px}
.big{font-family:monospace;font-size:2em;font-weight:bold;color:#ffd75e}
.mono{font-family:monospace}
table{border-collapse:collapse;width:100%}
td{padding:3px 8px;font-size:.93em}
td.k{color:#999}
button{background:#2c6;border:0;color:#111;padding:6px 14px;border-radius:4px;font-size:1em;margin:4px;cursor:pointer}
button.stop{background:#a33;color:#fff}
button:disabled{opacity:.5}
#bar{height:14px;background:#222;border-radius:4px;overflow:hidden;border:1px solid #444;margin:8px 0}
#fill{height:100%;width:0%;transition:width .3s}
.hint{color:#bbb;font-size:.82em;line-height:1.6;border-top:1px solid #333;margin-top:12px;padding-top:8px}
b{color:#ffd75e}
a{color:#6cf}
select,input{background:#222;color:#eee;border:1px solid #444;border-radius:4px;padding:3px}
.datapanel{margin-top:10px;padding:10px;background:#1a1a1a;border:1px solid #444;border-radius:6px}
.datapanel h3{margin:0 0 6px 0;color:#8ab4f8}
.dtrow{display:flex;flex-wrap:wrap;gap:8px}
.dti{background:#111;border:1px solid #333;border-radius:4px;padding:4px 10px;font-size:13px;color:#aaa}
.dti b{color:#7ee787;font-family:monospace;font-size:16px;margin-left:4px}
</style></head><body>
<h2>OpenMV 时序采集平台</h2>
<div style='background:#0a2a0a;color:#7ee787;padding:4px 10px;margin-bottom:8px;text-align:center;font-size:13px;font-family:monospace'>
EDGE-LIVE v14 | 服务器渲染帧号=@@RFRAME@@ | 时间=@@NOW@@
</div>
<div class='main'>
<div class='video'>
<img src='/stream'><br>
<div id='bar'><div id='fill'></div></div>
<div class='k'>清晰度 <b id='sharp'>--</b> / 峰值 <b id='peak'>--</b> / 亮度 <span id='bright'>--</span></div>
</div>
<div>
<div class='panel'>
<h3>录制控制</h3>
<label>时长 <select id='dur'><option>10</option><option selected>20</option><option>40</option></select>s</label>
<label>RUN_ID <input id='runid' type='number' value='2' style='width:60px'></label>
<label>场景 <select id='scen'><option>smooth</option><option>occlusion</option><option>switch</option><option>mixed</option></select></label><br>
<button id='btnrec' onclick='startRec()'>开始录制</button>
<button class='stop' onclick='stopRec()'>紧急停止</button>
<p class='k'>状态: <b id='recstate'>未录制</b></p>
<p class='k'>进度: <span class='mono' id='recprogress'>--</span></p>
</div>
</div>
</div>
</div>
<div class='datapanel'>
<h3>实时时序数据</h3>
<iframe src='/dash' style='width:100%;height:42px;border:0;background:#111;border-radius:4px'></iframe>
</div>
<div class='hint'>
<b>时序录制</b>：选时长/RUN_ID/场景 → 开始录制。录制期间板端以 VGA 保存每帧 JPEG + 51 字段到
<span class='mono'>/sdcard/record/run_&lt;id&gt;/</span>；到时长自动停止并恢复预览。
录制完成后可用 <span class='mono'>tools/read_sd_frames.py</span> 拉帧、<span class='mono'>tools/sd_parser.py</span> 转 CSV/JSONL。<br>
<b>对焦辅助</b>：清晰度 = Laplacian 方差（越大越清晰）；旋转镜头时看数值峰值。<br>
<b>做实验</b>：切换场景/目标/距离观察字段变化，<a href='/csv'>下载清晰度历史 CSV</a>。
</div>
<script>
let recTimer=null;
function startRec(){
  const dur=document.getElementById('dur').value;
  const rid=document.getElementById('runid').value;
  const scen=document.getElementById('scen').value;
  fetch('/record',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({duration:parseInt(dur),run_id:parseInt(rid),scenario:scen})});
  document.getElementById('btnrec').disabled=true;
  document.getElementById('recstate').textContent='录制中...';
}
function stopRec(){
  fetch('/stop',{method:'POST'});
}
setInterval(()=>{
  fetch('/status').then(r=>r.json()).then(d=>{
    const set=(id,v)=>{const e=document.getElementById(id);if(e)e.textContent=(v==null?'--':v);};
    set('live_status', 'JS 运行中 ' + new Date().toLocaleTimeString());
    set('sharp', d.sharp); set('peak', d.peak);
    set('bright', (d.bright!=null?d.bright:'--') + '/' + (d.contrast!=null?d.contrast:'--'));
    const p=Math.min((d.sharp||0)/400,1);
    const fill=document.getElementById('fill');
    if(fill){fill.style.width=(p*100)+'%';fill.style.background='hsl('+Math.round(p*110)+',80%,50%)';}
    // 实时预览数据（stream 模式，板端 DET/MET 行）
    if(d.det){
      set('rframe', d.frames); set('rfps', d.fps);
      set('rcx', d.det[0]); set('rdet', d.det[1]); set('rarea', d.det[2]);
    }
    if(d.met){
      set('rnis', d.met.nis); set('rr1', d.met.rho1); set('rr5', d.met.rho5);
    }
    const rc=d.rec;
    if(rc){
      document.getElementById('rframe').textContent=rc.frame;
      document.getElementById('rfps').textContent=d.rec_fps;
      document.getElementById('rcx').textContent=rc.cx;
      document.getElementById('rdet').textContent=rc.det;
      document.getElementById('rconf').textContent=rc.conf;
      document.getElementById('rfinal').textContent=rc.final;
      document.getElementById('rnis').textContent=rc.nis;
      document.getElementById('rut').textContent=rc.u;
      document.getElementById('rarea').textContent=rc.area;
      document.getElementById('rfsm').textContent=rc.fsm;
      document.getElementById('rr1').textContent=rc.rho1;
      document.getElementById('rr5').textContent=rc.rho5;
    }
    if(d.mode==='record'){
      document.getElementById('recstate').textContent='录制中 '+Math.round(d.rec_elapsed)+'s';
      document.getElementById('recprogress').textContent=d.rec_frames+' 帧 / '+d.rec_fps+' fps';
    }else if(d.rec_done){
      document.getElementById('recstate').textContent='录制完成 '+d.rec_frames+' 帧';
      document.getElementById('recprogress').textContent=d.rec_dir;
      document.getElementById('btnrec').disabled=false;
    }
  });
},400);
</script></body></html>"""

DASH_HTML = """<meta charset='utf-8'>
<meta http-equiv='refresh' content='1'>
<body style='background:#111;color:#eee;font-family:monospace;margin:4px;font-size:14px'>
<span style='color:#aaa'>帧号</span> [<b style='color:#7ee787'>@@RFRAME@@</b>]
<span style='color:#aaa'>帧率</span> [<b style='color:#7ee787'>@@RFPS@@</b>]
<span style='color:#aaa'>cx</span> [<b style='color:#7ee787'>@@RCX@@</b>]
<span style='color:#aaa'>det</span> [<b style='color:#7ee787'>@@RDET@@</b>]
<span style='color:#aaa'>area</span> [<b style='color:#7ee787'>@@RAREA@@</b>]
<span style='color:#aaa'>NIS</span> [<b style='color:#7ee787'>@@RNIS@@</b>]
<span style='color:#aaa'>R1</span> [<b style='color:#7ee787'>@@RR1@@</b>]
<span style='color:#aaa'>R5</span> [<b style='color:#7ee787'>@@RR5@@</b>]
</body>"""


class Handler(http.server.BaseHTTPRequestHandler):
    state = None

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            with self.state.lock:
                vals = {
                    "@@RFRAME@@": self.state.frame_count,
                    "@@RFPS@@": round(self.state.fps, 1),
                    "@@RCX@@": self.state.det[0],
                    "@@RDET@@": self.state.det[1],
                    "@@RAREA@@": self.state.det[2],
                    "@@RNIS@@": round((self.state.met or {}).get("nis", 0), 2),
                    "@@RR1@@": round((self.state.met or {}).get("rho1", 0), 1),
                    "@@RR5@@": round((self.state.met or {}).get("rho5", 0), 1),
                    "@@NOW@@": time.strftime("%H:%M:%S"),
                }
            html = HTML
            for k, v in vals.items():
                html = html.replace(k, str(v))
            self.wfile.write(html.encode())
        elif self.path == "/dash":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.end_headers()
            with self.state.lock:
                dv = {
                    "@@RFRAME@@": self.state.frame_count,
                    "@@RFPS@@": round(self.state.fps, 1),
                    "@@RCX@@": self.state.det[0],
                    "@@RDET@@": self.state.det[1],
                    "@@RAREA@@": self.state.det[2],
                    "@@RNIS@@": round((self.state.met or {}).get("nis", 0), 2),
                    "@@RR1@@": round((self.state.met or {}).get("rho1", 0), 1),
                    "@@RR5@@": round((self.state.met or {}).get("rho5", 0), 1),
                }
            dhtml = DASH_HTML
            for k, v in dv.items():
                dhtml = dhtml.replace(k, str(v))
            self.wfile.write(dhtml.encode())
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with self.state.lock:
                        jpg = self.state.jpg
                        det = self.state.det
                    if jpg:
                        out = overlay_detection(jpg, det)
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(out)
                        self.wfile.write(b"\r\n")
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif self.path == "/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            with self.state.lock:
                hist = list(self.state.history)
                avg = (sum(s for _, s in hist) / len(hist)) if hist else 0.0
                elapsed = (round(time.time() - self.state.rec_start, 1)
                           if self.state.mode == "record" else 0.0)
                self.wfile.write(json.dumps({
                    "sharp": round(self.state.sharpness, 1),
                    "peak": round(self.state.peak, 1),
                    "avg": round(avg, 1),
                    "bright": round(self.state.bright, 1),
                    "contrast": round(self.state.contrast, 1),
                    "region": self.state.region,
                    "fps": round(self.state.fps, 1),
                    "frames": self.state.frame_count,
                    "history": [[t, s] for t, s in hist],
                    "mode": self.state.mode,
                    "rec": self.state.rec_metrics,
                    "rec_frames": self.state.rec_frames,
                    "rec_fps": round(self.state.rec_fps, 1),
                    "rec_done": self.state.rec_done,
                    "rec_dir": self.state.rec_dir,
                    "rec_elapsed": elapsed,
                    "det": list(self.state.det),
                    "met": dict(self.state.met),
                }).encode())
        elif self.path == "/csv":
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", "attachment; filename=focus_hist.csv")
            self.end_headers()
            with self.state.lock:
                for t, s in self.state.history:
                    self.wfile.write(("%.1f,%.1f\n" % (t, s)).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/record":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode() or "{}")
            self.state.pending_record = (body.get("duration", 20),
                                         body.get("run_id", 2),
                                         body.get("scenario", "smooth"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        elif self.path == "/stop":
            self.state.pending_stop = True
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    res = sys.argv[2].upper() if len(sys.argv) > 2 else "QVGA"
    if res not in ("QVGA", "VGA", "QQVGA"):
        res = "QVGA"
    host = sys.argv[3] if len(sys.argv) > 3 else "0.0.0.0"
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rec_path = os.path.join(base, "firmware", "openmv", "record_sequence.py")
    with open(rec_path, "r", encoding="utf-8") as f:
        rec_template = f.read()

    ser = open_ser()
    # 硬复位板端清空内存（推流需加载模型 tensor，内存残留会导致分配失败）
    try:
        raw_enter(ser)
        raw_exec(ser, "import machine\nmachine.reset()", timeout=8)
    except Exception:
        pass
    ser.close()
    time.sleep(5)
    ser = open_ser()
    if not raw_enter(ser):
        print("[LIVE] 无法进入 raw REPL")
        ser.close()
        sys.exit(1)

    state = LiveState()
    stream_code = STREAM_CODE_TEMPLATE.replace("{res}", res)
    t = threading.Thread(target=reader_thread,
                         args=(state, ser, stream_code, rec_template),
                         daemon=True)
    t.start()
    threading.Thread(target=sharpness_worker, args=(state,), daemon=True).start()

    Handler.state = state
    httpd = http.server.ThreadingHTTPServer((host, port), Handler)
    print("[LIVE] 采集平台: http://localhost:%d/  (预览%s, Ctrl-C 停止)" % (port, res))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ser.write(b"\x03")
        ser.close()
        print("[LIVE] stopped")


if __name__ == "__main__":
    main()

# firmware/data_collector.py -- current-phase-guide 方案A: SD卡缓冲数据采集器（完整版）
# 设计:
#   RAM 环形缓冲 -> 每帧 177 字节二进制记录(51 字段) -> 每 FLUSH_EVERY 帧批量写盘
#   -> Ctrl-C 退出后 USB 切 U 盘模式拖走 -> PC 端 tools/sd_parser.py 转 CSV/JSONL
# 覆盖(论文数据完整性): 输出/GT/感知/跟踪(含椭圆)/CV/不确定性/伺服/红球候选/
#   规则(R1-R7)/融合/决策/分模块耗时/RAM/温度/FPS + 场景与实验配置(开关)
# 记录契约(177字节小端, 与 tools/sd_parser.py 严格对应, 改格式必须同步两处):
#   "<IBHBhBH" + "f"*40 + "BBBB"
# 依赖: scenarios.py(受控场景+GT) + mini_pipeline.py(无numpy KF/规则/融合/门控/ORU)
# 仅 MicroPython/OpenMV 环境可运行。
import math
import time
import pyb
import os
import struct
import gc
import json

from camera import init_camera, snapshot

from uart_protocol import pack_frame
from scenarios import ScenarioConfig, SCENARIO_NAMES
from mini_pipeline import MiniKF, MiniRules, fuse, CHI2_95_2DOF
try:
    from yolox_detect import YOLOXDetector
except ImportError:
    YOLOXDetector = None   # NN 已移除（yolox_detect 归档），real 模式回退纯 CV
from hybrid_tracker import CVTracker, HybridScheduler
from board_config import (UART_NUM, BAUDRATE, DEFAULT_SCENARIO, DEFAULT_MODE,
                          DEFAULT_RUN_ID, DEFAULT_PRINT_EVERY, MODEL_PATH,
                          RED_THRESH_1)
# UDCAT 无 numpy 移植 + 固件配置镜像（2026-08-23，P7）：真实 compute_action / u_t /
# 重捕获阶段替代 JSONL 硬编码占位（与 PC 端 src/udcat 语义对齐）。
from firmware_config import (UDCAT_COSTS, UDCAT_REDUCTIONS, UDCAT_BUDGET_MS,
                             UNCERTAINTY_WEIGHTS, DELTA_GAIN,
                             REACQ_THRESHOLDS, REACQ_RADIUS_GAIN, REACQ_VELOCITY_GAIN,
                             REACQ_LOST_GAIN, REACQ_MAX_RADIUS, REACQ_LOST_AFTER)
from udcat_mp import ActionSelector, Reacquisition, scene_uncertainty

_UDSELECTOR = ActionSelector(UDCAT_COSTS, UDCAT_REDUCTIONS, UNCERTAINTY_WEIGHTS, DELTA_GAIN)
_UDREACQ = Reacquisition(REACQ_THRESHOLDS, REACQ_RADIUS_GAIN, REACQ_VELOCITY_GAIN,
                         REACQ_LOST_GAIN, REACQ_MAX_RADIUS, REACQ_LOST_AFTER)

# --- 帧记录契约（与 tools/sd_parser.py 的 RECORD_STRUCT/FIELDS 严格一致）---
FIELDS = [
    # 帧元数据
    "timestamp_ms",        # I  u32
    "scenario_id",         # B  u8   场景: 0=smooth 1=occlusion 2=noise 3=switch 4=mixed
    "run_id",              # H  u16  实验轮次
    "module_flags",        # B  u8   位掩码 bit0=KF bit1=符号层 bit2=门控 bit3=增益 bit4=ORU
    # 输出（冻结接口）
    "cx_offset",           # h  i16  输出水平偏移
    "detected",            # B  u8   输出检测标志
    "area",                # H  u16  输出面积
    # Ground Truth
    "gt_cx", "gt_cy", "gt_area",               # f32 ×3
    # 感知
    "detector_confidence", "sharpness", "entropy",   # f32 ×3
    # 跟踪
    "kalman_cx", "kalman_cy", "kalman_vx", "kalman_vy",  # f32 ×4
    "nis", "R_adapted",                         # f32 ×2
    "ellipse_major", "ellipse_minor", "ellipse_angle",  # f32 ×3
    # CV 补足
    "cv_area", "area_diff", "mask_ratio", "circularity",  # f32 ×4
    # 不确定性
    "u_t",                                      # f32
    # 视觉伺服
    "K_gain", "cx_filtered",                    # f32 ×2
    # 红球候选
    "color_match", "shape_score",               # f32 ×2
    # 符号/规则
    "rho_R1", "rho_R3", "rho_R4", "rho_R5", "rho_R6", "rho_R7",  # f32 ×6
    "final_confidence",                         # f32
    "verdict_code",                             # B  u8
    # 决策
    "fsm_state", "switch_detected", "occl_state",  # B ×3
    # 性能（分模块耗时 ms）
    "perception_ms", "cv_ms", "kalman_ms", "symbolic_ms", "decision_ms", "pipeline_ms",  # f32 ×6
    # 资源
    "ram_kb", "temp_c", "fps",                  # f32 ×3
]
_RECORD_STRUCT = "<IBHBhBH" + "f" * 31 + "BBBB" + "f" * 9
RECORD_STRUCT = _RECORD_STRUCT
RECORD_SIZE = struct.calcsize(_RECORD_STRUCT)     # 177 字节
RING_CAPACITY = 400                               # RAM 环形缓冲帧数(177*400≈71KB)
FLUSH_EVERY = 50                                  # 每 50 帧批量写盘一次
BASE_DIR = "/sdcard/experiments"
R6_N = 3                                          # R6 持续丢失确认帧数

# 红色阈值来自 board_config（与 configs/thresholds.yaml 同步标定）。
# 2026-08-23 教训：单紧带即可，勿传重复/过宽阈值——find_blobs 多阈值 merge=True 会把
# 大片背景像素桥接合并成全帧 blob（det 恒 100% 但锁定全帧质心而非球，真机 diag 证实）。
RED_THRESH = [RED_THRESH_1]

# 模块开关位掩码（module_flags）
MODULE_FLAGS = {
    "adaptive_kf": 1 << 0,
    "symbolic":    1 << 1,
    "gating":      1 << 2,
    "gain_sched":  1 << 3,
    "oru":         1 << 4,
    "nn_frame":    1 << 5,   # 混合调度: 本帧测量来源为 NN（1）或 CV（0）
}


class ExperimentConfig:
    # 实验配置：场景/模式/轮次 + 模块开关（消融）
    def __init__(self, scenario="smooth", mode="synthetic", run_id=1,
                 enable_kf=True, enable_symbolic=True, enable_gating=True,
                 enable_gain=True, enable_oru=True):
        self.scenario = scenario
        self.mode = mode
        self.run_id = run_id
        self.flags = 0
        if enable_kf:     self.flags |= MODULE_FLAGS["adaptive_kf"]
        if enable_symbolic: self.flags |= MODULE_FLAGS["symbolic"]
        if enable_gating: self.flags |= MODULE_FLAGS["gating"]
        if enable_gain:   self.flags |= MODULE_FLAGS["gain_sched"]
        if enable_oru:    self.flags |= MODULE_FLAGS["oru"]


class FrameState:
    # 跨帧状态：R6 未关联计数 / 遮挡 / 重捕获 / R1 前帧位置 / 预测尺寸 / 参考颜色
    def __init__(self, r6_n=R6_N):
        self.r6_n = r6_n
        self.no_gate_count = 0
        self.in_occlusion = False
        self.recaptured = False
        self.reacq_frames = 0
        self.prev_cx = 160.0
        self.prev_area = 0.0
        self.size_pred = 500.0
        self.ref_color = 0.9   # V2 A3: 参考颜色分（确认帧 EMA 更新）
        self.last_cv = {"found": False, "cx": 0.0, "cy": 0.0, "area": 0.0,
                        "color_match": 0.0, "shape_score": 0.0}
        self.last_kf_out = {"nis": 0.0}

    def update(self, associated, gated, color_match=None):
        # associated=检测到目标, gated=门控通过; 更新遮挡/重捕获/R6 状态与参考颜色
        if associated and gated:
            self.recaptured = self.in_occlusion
            self.in_occlusion = False
            self.no_gate_count = 0
            self.reacq_frames = 0
            if color_match is not None:
                self.ref_color = 0.9 * self.ref_color + 0.1 * color_match
        else:
            self.no_gate_count += 1
            if self.in_occlusion:
                self.reacq_frames += 1
            if self.no_gate_count >= self.r6_n:
                self.in_occlusion = True
                self.recaptured = False


def detect_red_blob(img):
    # mode="real" 演示检测: 红色 blob -> (cx, cy, area, detected)
    # 注意: OpenMV 5.0.0 的 blob 的 area/cx/cy 是 int 属性（非方法），
    # 兼容旧固件用 hasattr 探测。RED_THRESH 已是阈值列表，勿再套一层 []
    # （2026-08-23 真机修复：双重包裹 find_blobs 偶发 "can't convert tuple to int"）。
    blobs = img.find_blobs(RED_THRESH, pixels_threshold=50,
                           area_threshold=50, merge=True)
    if blobs:
        b = max(blobs, key=lambda x: (x.area if hasattr(x, "area") else x.area()))
        cx = b.cx if hasattr(b, "cx") else b.cx()
        cy = b.cy if hasattr(b, "cy") else b.cy()
        area = b.area if hasattr(b, "area") else b.area()
        return cx, cy, area, True
    return 0.0, 0.0, 0, False


def _blob_stats(img):
    # 统计红色候选数 + 平均质量（roundness），供 U_scene 估计与 JSONL 补充字段
    blobs = img.find_blobs(RED_THRESH, pixels_threshold=50,
                           area_threshold=50, merge=True)
    if not blobs:
        return 0, 0.0
    q = 0.0
    for b in blobs:
        r = b.roundness if hasattr(b, "roundness") else b.roundness()
        q += max(0.0, min(1.0, r))
    return len(blobs), q / len(blobs)


def detect_real(img, detector):
    # real 模式检测：模型检测候选框 -> 框内红色 blob 颜色/形状/CV 面积。
    # 返回 (cx, cy, area, detected, conf, color_match, shape_score, cv_area, box)。
    # NN 已移除（yolox_detect 归档）：detector 为 None 时回退纯 CV 红 blob 检测。
    if detector is None:
        cx, cy, area, found = detect_red_blob(img)
        conf = 0.9 if found else 0.0
        return cx, cy, area, found, conf, 0.9, 0.8, float(area), None
    dets = detector.detect(img)
    if not dets:
        return 0.0, 0.0, 0.0, False, 0.0, 0.0, 0.0, 0.0, None
    x1, y1, x2, y2, score = dets[0]
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(img.width(), int(x2))
    y2 = min(img.height(), int(y2))
    if x2 - x1 < 5 or y2 - y1 < 5:
        return 0.0, 0.0, 0.0, False, 0.0, 0.0, 0.0, 0.0, None
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    area = (x2 - x1) * (y2 - y1)
    # CV 补足：框内红色 blob（颜色占比 + 圆形度 + 真实面积）
    blobs = img.find_blobs(RED_THRESH, roi=(x1, y1, x2 - x1, y2 - y1),
                           pixels_threshold=20, area_threshold=20, merge=True)
    if blobs:
        b = max(blobs, key=lambda x: (x.area if hasattr(x, "area") else x.area()))
        blob_area = b.area if hasattr(b, "area") else b.area()
        roundness = b.roundness if hasattr(b, "roundness") else b.roundness()
        color_match = min(1.0, blob_area / max(area, 1.0))
        shape_score = max(0.0, min(1.0, roundness))
        cv_area = float(blob_area)
    else:
        color_match = 0.0
        shape_score = 0.0
        cv_area = area
    return cx, cy, area, True, score, color_match, shape_score, cv_area, (x1, y1, x2, y2)


def _ms(us_a, us_b):
    # 微秒差转毫秒
    return (us_b - us_a) / 1000.0


def collect_metrics(img, scenario, cfg, state, kf, rules, detector, t_frame_start,
                    tracker=None, scheduler=None):
    # 采集钩子: 返回 FIELDS 全字段 dict。场景驱动，覆盖全链路。
    # real 模式走混合调度: NN 低频权威帧 + CV 高频 ROI 跟踪（tracker/scheduler 传入时启用）
    t_perc0 = time.ticks_us()
    gt = scenario.step()   # 推进场景，更新 GT
    nn_frame = False

    # --- 测量来源 ---
    if scenario.mode == "synthetic":
        meas_cx, meas_cy, meas_area, meas_det = scenario.synthetic_measurement()
        detector_conf = 0.9 if meas_det else 0.0
        sharpness = 0.8 if meas_det else 0.0
        entropy = 0.2 if meas_det else 1.0
        color_match = 0.9
        shape_score = 0.8
        cv_area = meas_area
    elif tracker is not None:
        # UDCAT 测量（P18）：恒走 CVTracker（ROI 约束 + 动态身份签名），
        # 替代全帧最大 blob 路径（真机证实脆弱且会锁全帧/背景）。NN 已移除，
        # 原 HybridScheduler 触发路径退化废弃，测量不再依赖 scheduler。
        cv = tracker.track(img)
        meas_cx, meas_cy, meas_area, meas_det = (cv["cx"], cv["cy"],
                                                 cv["area"], cv["found"])
        color_match = cv["color_match"]
        shape_score = cv["shape_score"]
        cv_area = cv["area"]
        detector_conf = min(color_match, shape_score)
        state.last_cv = cv
        sharpness = 0.5 if meas_det else 0.0
        entropy = 0.6 if meas_det else 1.0
        # 丢失重锚：CVTracker 连续丢失时周期性全帧探测重设 ROI（测量级渐进重捕获）
        if not meas_det and state.no_gate_count > 0 and state.no_gate_count % 5 == 0:
            fr = detect_red_blob(img)
            if fr[3]:
                tracker.set_roi_from_box((fr[0] - 25, fr[1] - 25, fr[0] + 25, fr[1] + 25))
    else:
        # 无 tracker（回退旧行为）：每帧全帧 CV 检测
        out = detect_real(img, detector)
        meas_cx, meas_cy, meas_area, meas_det, detector_conf = out[0:5]
        color_match, shape_score, cv_area = out[5:8]
        sharpness = 0.5 if meas_det else 0.0
        entropy = 0.6 if meas_det else 1.0

    # --- 不确定性（UDCAT 5 分量，替换硬编码占位；scene 在 JSONL 阶段补算）---
    u_components = (
        min(1.0, kf.P[0] / 400.0),
        min(1.0, math.sqrt(kf.x[2] * kf.x[2] + kf.x[3] * kf.x[3]) / 100.0),
        0.0 if meas_det else 1.0,
        min(1.0, state.no_gate_count / 15.0),
        0.0,
    )
    u_t = _UDSELECTOR.total(u_components)
    t_cv0 = time.ticks_us()

    # --- 跟踪 (KF) ---
    if (cfg.flags & MODULE_FLAGS["adaptive_kf"]) and meas_det:
        kf_out = kf.update(meas_cx, meas_cy, u_t)
    elif cfg.flags & MODULE_FLAGS["adaptive_kf"]:
        # V2 A4: 遮挡/未检测帧外推（速度阻尼 + Q 通胀 + P 上限），
        # 不再用静态 fallback——LOST 期间预测仍前进但受控不发散。
        kf_out = kf.predict_occluded(occluded_frames=state.no_gate_count + 1)
    else:
        kf_out = {"cx": meas_cx, "cy": meas_cy, "vx": 0.0, "vy": 0.0,
                  "nis": CHI2_95_2DOF + 1.0, "R": kf.r_base,
                  "ellipse_major": 0.0, "ellipse_minor": 0.0, "ellipse_angle": 0.0}
    t_kf0 = time.ticks_us()

    # --- 门控 (R5) + 状态更新 ---
    gated = kf_out["nis"] <= CHI2_95_2DOF if (cfg.flags & MODULE_FLAGS["gating"]) else meas_det
    state.update(meas_det, gated, color_match if meas_det else None)

    # --- ORU 回溯修正（重捕获帧）---
    if state.recaptured and (cfg.flags & MODULE_FLAGS["oru"]):
        kf.recapture_correction(meas_cx, meas_cy, dt_s=1.0)
        kf_out = {"cx": meas_cx, "cy": meas_cy, "vx": (meas_cx - state.prev_cx) / 1.0,
                  "vy": 0.0, "nis": 0.0, "R": kf.r_base,
                  "ellipse_major": 5.0, "ellipse_minor": 5.0, "ellipse_angle": 0.0}

    state.last_kf_out = kf_out

    # --- ROI 跟随 KF 预测 + 渐进扩大（P18：UDCAT 测量级渐进重捕获）---
    # 基础窗口由目标尺寸定；丢失帧越多窗口越大（贡献 3 的测量形态），
    # 快速球逃出小窗后仍能被渐进扩大的搜索窗重新捕获。
    if tracker is not None:
        base_half = max(int((max(cv_area, 100.0) ** 0.5) / 2.0 * tracker.roi_pad), tracker.roi_min)
        half = min(base_half + state.no_gate_count * 6, 160)
        tracker.set_roi_center(kf_out["cx"], kf_out["cy"], float(half), float(half))

    # --- 符号层: 规则 + 融合 ---
    abs_delta_cx = abs(kf_out["cx"] - state.prev_cx)
    rules_out = rules.evaluate(abs_delta_cx, state.no_gate_count, kf_out["nis"],
                               meas_area, state.size_pred, state.reacq_frames,
                               position_error=abs(kf_out["cx"] - gt["gt_x"]) if gt["gt_visible"] else 0.0,
                               color_score=color_match if meas_det else None,
                               ref_color=state.ref_color if meas_det else None)
    if cfg.flags & MODULE_FLAGS["symbolic"]:
        final_conf, verdict_code = fuse(detector_conf, rules_out["rho_R1"],
                                        rules_out["rho_R3"], rules_out["rho_R4"],
                                        rules_out["rho_R5"],
                                        color_match=color_match, shape_score=shape_score)
        rho_R1 = rules_out["rho_R1"]
        rho_R3 = rules_out["rho_R3"]
        rho_R4 = rules_out["rho_R4"]
        rho_R5 = rules_out["rho_R5"]
        rho_R6 = rules_out["rho_R6"]
        rho_R7 = rules_out["rho_R7"]
    else:
        final_conf = detector_conf
        verdict_code = 2 if final_conf >= 0.6 else (1 if final_conf >= 0.3 else 0)
        rho_R1 = rho_R3 = rho_R4 = rho_R5 = rho_R6 = rho_R7 = 0.0
    t_sym0 = time.ticks_us()

    # --- 决策: FSM / 切换 / 遮挡状态 ---
    if meas_det and gated:
        fsm_state = 1          # TRACKING
    elif state.in_occlusion:
        fsm_state = 3          # REACQ
    else:
        fsm_state = 4          # LOST
    switch_detected = 1 if gt["gt_switch"] else 0
    occl_state = 2 if state.recaptured else (1 if state.in_occlusion else 0)
    t_dec0 = time.ticks_us()

    # --- 状态滚动 ---
    state.prev_cx = kf_out["cx"]
    state.prev_area = meas_area
    if meas_det:
        state.size_pred = state.size_pred * 0.9 + meas_area * 0.1

    # --- 性能 / 资源 ---
    t_now = time.ticks_ms()
    pipeline_ms = time.ticks_diff(t_now, t_frame_start)
    fps = 1000.0 / max(pipeline_ms, 1)
    ram_kb = gc.mem_alloc() / 1024.0
    temp_c = 0.0   # OpenMV 未直接暴露内部温度，0 表示不可用

    return {
        "timestamp_ms": t_now,
        "scenario_id": scenario.id,
        "run_id": cfg.run_id,
        "module_flags": cfg.flags | (1 << 5 if nn_frame else 0),
        "cx_offset": int(kf_out["cx"] - img.width() // 2),
        "detected": 1 if (meas_det and gated) else 0,
        "area": int(meas_area),
        "gt_cx": gt["gt_x"], "gt_cy": gt["gt_y"], "gt_area": gt["gt_area"],
        "detector_confidence": detector_conf,
        "sharpness": sharpness, "entropy": entropy,
        "kalman_cx": kf_out["cx"], "kalman_cy": kf_out["cy"],
        "kalman_vx": kf_out["vx"], "kalman_vy": kf_out["vy"],
        "nis": kf_out["nis"], "R_adapted": kf_out["R"],
        "ellipse_major": kf_out["ellipse_major"], "ellipse_minor": kf_out["ellipse_minor"],
        "ellipse_angle": kf_out["ellipse_angle"],
        "cv_area": cv_area, "area_diff": abs(cv_area - gt["gt_area"]) if gt["gt_visible"] else 0.0,
        "mask_ratio": color_match, "circularity": shape_score,
        "measure_cx": float(meas_cx), "measure_cy": float(meas_cy),
        "u_t": u_t, "_u_components": u_components,
        "K_gain": 1.0 if (cfg.flags & MODULE_FLAGS["gain_sched"]) else 1.0,
        "cx_filtered": float(kf_out["cx"] - img.width() // 2),
        "color_match": color_match, "shape_score": shape_score,
        "rho_R1": rho_R1, "rho_R3": rho_R3, "rho_R4": rho_R4,
        "rho_R5": rho_R5, "rho_R6": rho_R6, "rho_R7": rho_R7,
        "final_confidence": final_conf, "verdict_code": verdict_code,
        "fsm_state": fsm_state, "switch_detected": switch_detected, "occl_state": occl_state,
        "perception_ms": _ms(t_perc0, t_cv0), "cv_ms": _ms(t_cv0, t_kf0),
        "kalman_ms": _ms(t_kf0, t_sym0), "symbolic_ms": _ms(t_sym0, t_dec0),
        "decision_ms": _ms(t_dec0, time.ticks_us()), "pipeline_ms": float(pipeline_ms),
        "ram_kb": ram_kb, "temp_c": temp_c, "fps": fps,
    }


def pack_record(m):
    # 将采集钩子返回的 dict 打包为 177 字节二进制记录（字段顺序与 FIELDS 一致）
    vals = []
    for name in FIELDS:
        v = m[name]
        if name == "timestamp_ms":
            vals.append(int(v) & 0xFFFFFFFF)
        elif name in ("run_id", "area"):
            vals.append(int(v) & 0xFFFF)
        elif name == "cx_offset":
            vals.append(int(v))
        elif name in ("scenario_id", "module_flags", "detected", "verdict_code",
                      "fsm_state", "switch_detected", "occl_state"):
            vals.append(int(v) & 0xFF)
        else:
            vals.append(float(v))
    return struct.pack(RECORD_STRUCT, *vals)


class RingBuffer:
    # 简易 RAM 环形缓冲: 追加打包记录, 超出容量时丢弃最旧帧
    def __init__(self, capacity):
        self._buf = bytearray()
        self._max_bytes = capacity * RECORD_SIZE

    def push(self, packed):
        self._buf += packed
        while len(self._buf) > self._max_bytes:
            self._buf = self._buf[RECORD_SIZE:]

    def drain(self):
        data = bytes(self._buf)
        self._buf = bytearray()
        return data


def run(write_sd=True, scenario=DEFAULT_SCENARIO, mode=DEFAULT_MODE,
        run_id=DEFAULT_RUN_ID, print_every=DEFAULT_PRINT_EVERY,
        base_dir=BASE_DIR):
    # 全链路主循环（唯一入口）。write_sd=True 写 SD（正式采集）；False 只打印诊断（调试）。
    # scenario/mode/run_id 由调用方传入：main.py 顶部配置，或 data_collector.main 的 argv。
    # 调试模式：每 print_every 帧打印一行诊断（FPS/cx/detected/NIS/门控/conf）。
    # 采集模式：周期 flush 到 <base_dir>/<ts>/frame.bin，Ctrl-C 退出后落盘尾部。
    # base_dir 默认 /sdcard/experiments；红球到位前无 SD 可传 /flash/experiments（纯数据文件）。
    if scenario not in SCENARIO_NAMES:
        print("[Collector] unknown scenario %s, use %s" % (scenario, SCENARIO_NAMES))
        return

    uart = pyb.UART(UART_NUM, BAUDRATE, timeout_char=1000)
    cam = init_camera()   # H7 Plus: csi 优先，旧固件 sensor 回退

    exp_dir = None
    bin_path = None
    jsonl_file = None
    if write_sd:
        ts = time.localtime()
        dir_name = "%04d%02d%02d_%02d%02d%02d" % (ts[0], ts[1], ts[2], ts[3], ts[4], ts[5])
        exp_dir = base_dir + "/" + dir_name
        try:
            os.mkdir(base_dir)
        except OSError:
            pass
        try:
            os.mkdir(exp_dir)
            bin_path = exp_dir + "/frame.bin"
            jsonl_file = open(exp_dir + "/frame_log.jsonl", "w")
            with open(exp_dir + "/experiment_meta.json", "w") as meta_file:
                json.dump({
                    "schema_version": "openmv-frame-v1",
                    "scenario": scenario,
                    "mode": mode,
                    "run_id": run_id,
                    "record_size_bytes": RECORD_SIZE,
                    "fields": FIELDS,
                    "module_flags": MODULE_FLAGS,
                    "storage": "OpenMV SD card raw binary; parse with tools/parsing/sd_parser.py",
                }, meta_file)
            with open(exp_dir + "/data_schema.json", "w") as schema_file:
                json.dump({"schema_version": "openmv-frame-v1", "fields": FIELDS,
                           "record_size_bytes": RECORD_SIZE,
                           "null_policy": "unavailable measurements use zero only where the binary contract defines no sentinel"},
                          schema_file)
        except OSError:
            # 存储不可写（无 SD 或无 /flash 空间）：自动降级为调试模式，避免采集循环崩溃。
            write_sd = False
            exp_dir = None
            print("[Collector] WARNING: %s 不可写，自动切换为调试模式（不写文件）" % base_dir)
    print("[Collector] scenario=%s mode=%s run=%d write_sd=%s%s"
          % (scenario, mode, run_id, write_sd,
             (" dir=" + exp_dir) if exp_dir else ""))

    cfg = ExperimentConfig(scenario=scenario, mode=mode, run_id=run_id)
    scen = ScenarioConfig(name=scenario, mode=mode)
    state = FrameState()
    kf = MiniKF()
    rules = MiniRules()
    detector = None
    tracker = None
    scheduler = None
    if mode == "real":
        detector = YOLOXDetector(MODEL_PATH) if YOLOXDetector is not None else None
        tracker = CVTracker(red_thresh=RED_THRESH)
        scheduler = HybridScheduler()

    ring = RingBuffer(RING_CAPACITY)
    frame_count = 0
    start = time.ticks_ms()

    try:
        while True:
            t0 = time.ticks_ms()
            img = snapshot(cam)
            m = collect_metrics(img, scen, cfg, state, kf, rules, detector, t0,
                                tracker=tracker, scheduler=scheduler)
            frame_count += 1

            if not write_sd and frame_count % print_every == 0:
                # 调试模式：周期打印诊断行
                dt = max(time.ticks_diff(time.ticks_ms(), start), 1)
                fps = frame_count * 1000.0 / dt
                gated = 1 if m["nis"] <= CHI2_95_2DOF else 0
                print("[DBG] %d f=%5.1f cx=%4d det=%d NIS=%5.2f g=%d conf=%.2f"
                      % (frame_count, fps, m["cx_offset"], m["detected"],
                         m["nis"], gated, m["final_confidence"]))

            if write_sd:
                m["perception_backend"] = "classical_cv" if detector is None else "legacy_detector"
                # UDCAT 真实 compute_action / candidate_count / U_scene / 重捕获阶段
                n_cand, mean_q = _blob_stats(img) if mode == "real" else (
                    (1 if m["detected"] else 0, 0.8 if m["detected"] else 0.0))
                scene_val = scene_uncertainty([{"quality": mean_q}] * n_cand) if n_cand else 0.0
                comps = list(m.get("_u_components", (0.0, 0.0, 0.0, 0.0, 0.0)))
                comps[4] = scene_val
                m["_u_components"] = tuple(comps)   # 回写分量，保证 u_t 与分量日志一致
                m["u_t"] = _UDSELECTOR.total(tuple(comps))
                ud = _UDSELECTOR.select(tuple(comps), UDCAT_BUDGET_MS)
                m["compute_action"] = ud["action"]
                m["compute_cost_ms"] = ud["cost_ms"]
                m["association_candidate_count"] = n_cand
                m["association_nis"] = m["nis"]
                m["association_score"] = min(m["color_match"], m["shape_score"])
                m["association_weight_position"] = 1.0
                m["association_weight_motion"] = 0.0
                m["association_weight_scale"] = 0.0
                m["association_weight_appearance"] = 0.0
                m["reacquisition_stage"] = _UDREACQ.stage(state.no_gate_count)
                m["decision_state"] = m["reacquisition_stage"]
                m["output_cx_offset"] = m["cx_offset"]
                m["output_detected"] = bool(m["detected"])
                m["output_area"] = m["area"]
                m["output_uart_frame_hex"] = pack_frame(m["cx_offset"], m["detected"], m["area"]).hex()
                m["resource_hardware_available"] = True
                jsonl_file.write(json.dumps(m) + "\n")
                if frame_count % FLUSH_EVERY == 0:
                    jsonl_file.flush()
                ring.push(pack_record(m))
                if frame_count % FLUSH_EVERY == 0:
                    with open(bin_path, "ab") as f:
                        f.write(ring.drain())
                    gc.collect()
                    fps = frame_count * 1000.0 / max(time.ticks_diff(time.ticks_ms(), start), 1)
                    print("[Collector] flushed %d frames (total=%d, FPS=%.1f)"
                          % (FLUSH_EVERY, frame_count, fps))

            uart.write(pack_frame(m["cx_offset"], m["detected"], m["area"]))
    except KeyboardInterrupt:
        pass
    finally:
        if write_sd:
            tail = ring.drain()
            if tail:
                with open(bin_path, "ab") as f:
                    f.write(tail)
            if jsonl_file is not None:
                jsonl_file.close()
            print("[Collector] done. total=%d frames -> %s" % (frame_count, bin_path))


def main():
    # IDE 直接运行 data_collector.py 时的入口；argv 缺省回退 board_config 默认值。
    # 正式用法：在 main.py 顶部改 RUN_MODE=collect 后 Run，等效调用 run(write_sd=True)。
    import sys
    scenario = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SCENARIO
    mode = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODE
    run_id = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_RUN_ID
    run(write_sd=True, scenario=scenario, mode=mode, run_id=run_id)


if __name__ == "__main__":
    main()

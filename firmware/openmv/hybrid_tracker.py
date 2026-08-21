# firmware/hybrid_tracker.py -- 低频 NN + 高频 CV 混合跟踪（V1/V2 触发集）
# CVTracker: 在 ROI 内做 HSV blob 高频跟踪；HybridScheduler: 触发状态机
# V1 触发: 固定周期 + CV 连续丢失(R6) + 位置跳变(R1)/面积突变(R2)
# V2 触发: NIS 门控失败(R5) + cv_conf 持续偏低
# 纯 MicroPython（无 numpy），供 data_collector real 模式与 real_main 使用。
import time


class CVTracker:
    # ROI 内红色 blob 高频跟踪: 输出 (cx, cy, area, color_match, shape_score, found)
    def __init__(self, img_w=320, img_h=240, roi_pad=1.5, roi_min=24,
                 red_thresh=None):
        self.img_w = img_w
        self.img_h = img_h
        self.roi_pad = roi_pad
        self.roi_min = roi_min
        self.red_thresh = red_thresh if red_thresh is not None else [
            (0, 102, 77, 20, 255, 255), (340, 102, 77, 360, 255, 255)]
        self.roi = None   # (cx, cy, half_w, half_h)
        self.ref_logA = None      # 目标参考 log(面积)（NN 权威建立；跟踪中随高置信观测慢速 EWMA 漂移）
        self.ref_sigma = 0.5      # log 面积标准差（按观测残差自适应放宽，容忍远近缩放）
        self.ref_roundness = 0.8
        self.similarity = 0.0     # 最佳候选外观相似度（低→触发 NN 重锚）

    def set_roi_from_box(self, box):
        # 由 NN 权威框建立 ROI: 中心 + 半边长 x roi_pad，clamp 到图像内
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        half_w = max((x2 - x1) / 2.0 * self.roi_pad, self.roi_min)
        half_h = max((y2 - y1) / 2.0 * self.roi_pad, self.roi_min)
        half_w = min(half_w, self.img_w / 2.0)
        half_h = min(half_h, self.img_h / 2.0)
        self.roi = (cx, cy, half_w, half_h)

    def set_roi_center(self, cx, cy, half_w, half_h):
        # 由 KF 预测位置更新 ROI 中心（球移动时 ROI 跟随预测，避免丢目标）
        half_w = max(half_w, self.roi_min)
        half_h = max(half_h, self.roi_min)
        self.roi = (max(0.0, min(float(self.img_w), cx)),
                    max(0.0, min(float(self.img_h), cy)),
                    min(half_w, self.img_w / 2.0),
                    min(half_h, self.img_h / 2.0))

    def roi_tuple(self):
        # find_blobs 用 (x, y, w, h) 整数 ROI；无 ROI 或过小时回退全图
        if self.roi is None:
            return (0, 0, self.img_w, self.img_h)
        cx, cy, half_w, half_h = self.roi
        x = max(0, int(cx - half_w))
        y = max(0, int(cy - half_h))
        w = min(self.img_w - x, int(2.0 * half_w))
        h = min(self.img_h - y, int(2.0 * half_h))
        if w < 8 or h < 8:
            return (0, 0, self.img_w, self.img_h)
        return (x, y, w, h)

    def set_ref_from_box(self, box):
        # NN 权威框建立目标参考签名（log 面积 + 形状），身份约束防跳转
        import math
        x1, y1, x2, y2 = box
        a = max(1.0, float((x2 - x1) * (y2 - y1)))
        self.ref_logA = math.log(a)
        self.ref_sigma = 0.5
        self.ref_roundness = 0.8

    def track(self, img):
        # 统计尺寸似然（对数正态）选 blob：log 面积偏离参考 >~2σ 拒绝（Neyman-Pearson）
        import math
        blobs = img.find_blobs(self.red_thresh, roi=self.roi_tuple(),
                               pixels_threshold=20, area_threshold=20, merge=True)
        # 首次捕获：ref 未建立时用"最大且较圆"的 blob 初始化（不依赖 NN，防漏检导致无身份约束）
        if self.ref_logA is None and blobs:
            big = None
            for b in blobs:
                ba = b.area if hasattr(b, "area") else b.area()
                br = b.roundness if hasattr(b, "roundness") else b.roundness()
                if ba >= 200 and br >= 0.35 and (big is None or ba > big.area):
                    big = b
            if big is not None:
                self.ref_logA = math.log(max(1.0, big.area))
        best = None
        best_score = -1.0
        self.similarity = 0.0
        for b in blobs:
            ba = b.area if hasattr(b, "area") else b.area()
            if ba < 100:
                continue
            br = b.roundness if hasattr(b, "roundness") else b.roundness()
            if self.ref_logA is not None:
                z = (math.log(ba) - self.ref_logA) / self.ref_sigma
                size_llr = -0.5 * z * z           # 对数正态似然（省略常数）
                if size_llr < -2.0:
                    continue                       # ~2σ 拒绝（NP 近似 95%）
                size_score = math.exp(size_llr)
            else:
                size_score = 0.5
            shape_score = max(0.0, min(1.0, br))
            score = 0.6 * size_score + 0.4 * shape_score
            if score > best_score:
                best_score, best = score, b
                self.similarity = score
        if best is None:
            return {"cx": 0.0, "cy": 0.0, "area": 0.0, "color_match": 0.0,
                    "shape_score": 0.0, "found": False, "similarity": 0.0}
        # 动态身份签名：仅高置信候选(形状分+尺寸分≥0.5)更新参考——球移近/移远
        # 尺度漂移时 ref 慢速跟随（防'面积超2.7倍就拒球'）；跳转目标尺寸不匹配
        # 首次即被拒、ref 不污染。σ 按观测残差 EWMA 自适应放宽（上限 1.0 ≈ e³ 倍）。
        if self.similarity >= 0.5:
            la = math.log(max(1.0, best.area if hasattr(best, "area") else best.area()))
            self.ref_logA = 0.95 * self.ref_logA + 0.05 * la
            resid = abs(la - self.ref_logA)
            self.ref_sigma = min(max(0.9 * self.ref_sigma + 0.1 * resid, 0.5), 1.0)
        cx = best.cx if hasattr(best, "cx") else best.cx()
        cy = best.cy if hasattr(best, "cy") else best.cy()
        area = best.area if hasattr(best, "area") else best.area()
        roundness = best.roundness if hasattr(best, "roundness") else best.roundness()
        bx = best.x if hasattr(best, "x") else best.x()
        by = best.y if hasattr(best, "y") else best.y()
        bw = best.w if hasattr(best, "w") else best.w()
        bh = best.h if hasattr(best, "h") else best.h()
        return {"cx": float(cx), "cy": float(cy), "area": float(area),
                "color_match": 1.0, "shape_score": max(0.0, min(1.0, roundness)),
                "similarity": self.similarity, "box": (bx, by, bx + bw, by + bh),
                "found": True}


class HybridScheduler:
    # 状态机触发: FAST_TRACK 期间评估 should_run_nn；NN 帧返回后更新 ROI 与节流
    def __init__(self, schedule="trigger", nn_period_ms=700, nn_min_gap_ms=400,
                 cv_conf_min=0.35, cv_conf_fail_frames=3, nn_miss_max=2,
                 r6_n=3, j_max=60.0, delta_a_burst=0.4,
                 v2_triggers=False, tau_g=5.991,
                 v3_triggers=False, trigger_delta=150.0,
                 nn_backoff_ms=1500):
        # V3 事件触发: KF 位置方差和 P[0]+P[1] 超 trigger_delta 即触发 NN（理论见 docs）
        self.schedule = schedule
        self.nn_period_ms = nn_period_ms
        self.nn_min_gap_ms = nn_min_gap_ms
        self.cv_conf_min = cv_conf_min
        self.cv_conf_fail_frames = cv_conf_fail_frames
        self.nn_miss_max = nn_miss_max
        self.r6_n = r6_n
        self.j_max = j_max
        self.delta_a_burst = delta_a_burst
        self.v2_triggers = v2_triggers
        self.tau_g = tau_g
        self.v3_triggers = v3_triggers
        self.trigger_delta = trigger_delta
        self.nn_backoff_ms = nn_backoff_ms
        self.last_nn_ms = None   # 首次 NN 前不适用周期检查
        self.low_conf_frames = 0
        self.cv_lost_frames = 0
        self.nn_miss_count = 0

    def should_run_nn(self, now_ms, cv_track, kf_out=None,
                      prev_cx=None, prev_area=None, pos_var=None):
        # V1: 固定周期兜底 + CV 连续丢失 + 位置跳变/面积突变；V2: + NIS + cv_conf；V3: + 事件触发
        if self.last_nn_ms is None:
            # 首次运行: fixed 模式按周期排程首次 NN，trigger 模式等触发条件
            if self.schedule == "fixed":
                return now_ms >= self.nn_period_ms
        else:
            gap = now_ms - self.last_nn_ms
            if gap < self.nn_min_gap_ms:
                return False
            if gap >= self.nn_period_ms:
                return True          # 周期兜底（两种模式共有）
            if self.schedule == "fixed":
                return False         # fixed 模式仅周期驱动
        # V3 事件触发: KF 位置方差超阈值（按需高精度观测，见理论文档定理 3）
        if self.v3_triggers and pos_var is not None and pos_var >= self.trigger_delta:
            return True
        # trigger 模式: V1/V2 触发条件
        if not cv_track["found"]:
            self.cv_lost_frames += 1
            if self.cv_lost_frames >= self.r6_n:
                return True
        else:
            self.cv_lost_frames = 0
            if prev_cx is not None and abs(cv_track["cx"] - prev_cx) > self.j_max:
                return True
            if (prev_area is not None and prev_area > 0.0 and
                    abs(cv_track["area"] - prev_area) / prev_area > self.delta_a_burst):
                return True
        if self.v2_triggers:
            if kf_out is not None and kf_out.get("nis", 0.0) > self.tau_g:
                return True
            if cv_track["found"]:
                cv_conf = min(cv_track["color_match"], cv_track["shape_score"])
            else:
                cv_conf = 0.0
            if cv_conf < self.cv_conf_min:
                self.low_conf_frames += 1
                if self.low_conf_frames >= self.cv_conf_fail_frames:
                    return True
            else:
                self.low_conf_frames = 0
        return False

    def on_nn_result(self, now_ms, detected):
        # NN 帧结束: 记录时间与连续无检测计数；miss 时 backoff 推迟下次触发（减少连续卡顿）
        self.last_nn_ms = now_ms
        if detected:
            self.nn_miss_count = 0
        else:
            self.nn_miss_count += 1
            self.last_nn_ms = now_ms + self.nn_backoff_ms

    def nn_miss_exceeded(self):
        # NN 连续无检测且 CV 丢失时允许 detected=0
        return self.nn_miss_count >= self.nn_miss_max

    def reset(self):
        # 重新初始化节流与计数
        self.last_nn_ms = None
        self.low_conf_frames = 0
        self.cv_lost_frames = 0
        self.nn_miss_count = 0

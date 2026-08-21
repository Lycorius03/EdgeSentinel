# firmware/tests/test_hybrid_scheduler.py -- 混合调度单元测试（PC 上纯 Python 运行）
# CVTracker: ROI 建立/膨胀/clamp/track；HybridScheduler: V1/V2 触发、节流、miss 降级
import pytest

from firmware.openmv.hybrid_tracker import CVTracker, HybridScheduler


class FakeBlob:
    # 模拟 OpenMV blob（属性式接口）
    def __init__(self, cx, cy, area, roundness=0.9):
        self.cx = cx
        self.cy = cy
        self.area = area
        self.roundness = roundness
        # bbox 四角（track() 返回 box 需要；与 OpenMV blob 的 x/y/w/h 属性对齐）
        half = (area ** 0.5) / 2.0
        self.x = cx - half
        self.y = cy - half
        self.w = 2 * half
        self.h = 2 * half


class FakeImg:
    # 模拟 OpenMV image.find_blobs(thresholds, roi=...)
    def __init__(self, blobs, width=320, height=240):
        self._blobs = blobs
        self.width = width
        self.height = height

    def find_blobs(self, thresholds, roi=None, pixels_threshold=20,
                   area_threshold=20, merge=True):
        if roi is None:
            return list(self._blobs)
        x, y, w, h = roi
        kept = []
        for b in self._blobs:
            if x <= b.cx <= x + w and y <= b.cy <= y + h:
                kept.append(b)
        return kept


def test_cv_tracker_roi_clamp():
    # ROI 建立后 clamp 到图像边界
    tr = CVTracker(img_w=320, img_h=240, roi_pad=1.5, roi_min=24)
    tr.set_roi_from_box((300, 220, 320, 240))   # 右下角框
    x, y, w, h = tr.roi_tuple()
    assert x + w <= 320 and y + h <= 240
    assert w >= 8 and h >= 8


def test_cv_tracker_track_found_and_lost():
    # ROI 内 blob 命中返回 found=True；无 blob 返回 found=False
    tr = CVTracker(img_w=320, img_h=240)
    img = FakeImg([FakeBlob(100, 90, 500, 0.85)])
    out = tr.track(img)
    assert out["found"] and out["cx"] == 100.0 and out["area"] == 500.0
    assert out["shape_score"] == 0.85
    empty = FakeImg([])
    out2 = tr.track(empty)
    assert not out2["found"]


def test_v1_fixed_period():
    # fixed 模式: 周期到期即触发，节流期内不触发
    sched = HybridScheduler(schedule="fixed", nn_period_ms=700, nn_min_gap_ms=400)
    cv = {"found": True, "cx": 100.0, "area": 500.0, "color_match": 1.0,
          "shape_score": 0.9}
    assert not sched.should_run_nn(0, cv)
    assert sched.should_run_nn(700, cv)          # 首次按周期排程
    sched.on_nn_result(700, detected=True)
    assert not sched.should_run_nn(800, cv)      # 节流期内
    assert not sched.should_run_nn(1200, cv)     # 距上次 500ms < 700
    assert sched.should_run_nn(1500, cv)         # 距上次 800ms，触发


def test_v1_cv_lost_trigger():
    # CV 连续丢失 r6_n 帧触发 NN（R6 语义）
    sched = HybridScheduler(schedule="trigger", r6_n=3)
    lost = {"found": False, "cx": 0.0, "area": 0.0, "color_match": 0.0,
            "shape_score": 0.0}
    assert not sched.should_run_nn(0, lost)
    assert not sched.should_run_nn(0, lost)
    assert sched.should_run_nn(0, lost)


def test_v1_jump_trigger():
    # 位置跳变超 J_max 触发 NN（R1 语义）
    sched = HybridScheduler(schedule="trigger", j_max=60.0)
    cv = {"found": True, "cx": 200.0, "area": 500.0, "color_match": 1.0,
          "shape_score": 0.9}
    assert sched.should_run_nn(10, cv, prev_cx=100.0)


def test_v2_nis_and_cv_conf_triggers():
    # V2: NIS 门控失败 / cv_conf 持续偏低触发；未启用时忽略
    sched = HybridScheduler(schedule="trigger", v2_triggers=False, tau_g=5.991)
    cv = {"found": True, "cx": 100.0, "area": 500.0, "color_match": 0.2,
          "shape_score": 0.1}
    kf = {"nis": 9.0}
    assert not sched.should_run_nn(0, cv, kf_out=kf, prev_cx=100.0)
    sched2 = HybridScheduler(schedule="trigger", v2_triggers=True,
                             cv_conf_min=0.35, cv_conf_fail_frames=2)
    assert sched2.should_run_nn(0, cv, kf_out=kf, prev_cx=100.0)   # NIS 触发
    sched3 = HybridScheduler(schedule="trigger", v2_triggers=True,
                             cv_conf_min=0.35, cv_conf_fail_frames=2,
                             tau_g=99.0)
    assert not sched3.should_run_nn(0, cv, kf_out={"nis": 1.0}, prev_cx=100.0)
    assert sched3.should_run_nn(0, cv, kf_out={"nis": 1.0}, prev_cx=100.0)  # 第 2 帧


def test_nn_miss_handling():
    # NN 连续无检测计数与上限判定
    sched = HybridScheduler(nn_miss_max=2)
    sched.on_nn_result(0, detected=True)
    sched.on_nn_result(100, detected=False)
    assert not sched.nn_miss_exceeded()
    sched.on_nn_result(200, detected=False)
    assert sched.nn_miss_exceeded()

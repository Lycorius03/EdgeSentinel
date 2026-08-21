# firmware/scenarios.py -- 受控场景 + Ground Truth 生成（数据采集完整性）
# 为论文受控实验提供: 已知运动轨迹的 GT、周期性遮挡、测量噪声、目标切换、混合场景。
# 两种模式:
#   mode="synthetic"  场景注入合成测量(gt + 噪声)，GT 已知，用于验证跟踪/规则/融合层
#   mode="real"       摄像头真实检测(blob)，GT 由外部参考/离线标注提供（record 里填 0）
# 仅 MicroPython/OpenMV 环境可运行。
import random
import math

SCENARIO_NAMES = ["smooth", "occlusion", "noise", "switch", "mixed"]
SCENARIO_IDS = {n: i for i, n in enumerate(SCENARIO_NAMES)}


class ScenarioConfig:
    # 场景配置与逐帧推进: 输出当前帧 GT 位置/面积/可见性/是否切换帧
    def __init__(self, name="smooth", mode="synthetic",
                 frame_w=320, frame_h=240, rng_seed=1):
        # name 场景名; mode real/synthetic; frame_w/h 图像尺寸; rng_seed 噪声随机种子
        # 注意: MicroPython 的 random 模块没有 Random 类（PC 端才有），
        # 用 random.seed() + 模块级函数保证 PC/MCU 双侧确定性一致。
        self.name = name if name in SCENARIO_IDS else "smooth"
        self.id = SCENARIO_IDS[self.name]
        self.mode = mode
        self.frame_w = frame_w
        self.frame_h = frame_h
        random.seed(rng_seed)
        self.phase = 0
        self.gt_x = frame_w // 2
        self.gt_y = frame_h // 2
        self.gt_area = 500
        self.gt_visible = True
        self.gt_switch = False

    # --- 每帧推进 ---
    def step(self):
        # 推进一帧, 更新 GT; 返回 dict(gt_x/gt_y/gt_area/gt_visible/gt_switch)
        self.phase += 1
        n = self.phase
        w, h = self.frame_w, self.frame_h
        self.gt_switch = False

        if self.name == "smooth":
            x = w // 2 + int(70 * math.sin(n * 0.05))
            y = h // 2 + int(40 * math.cos(n * 0.04))
            area = 400 + int(200 * math.sin(n * 0.03))
            visible = True
        elif self.name == "occlusion":
            x = w // 2 + int(70 * math.sin(n * 0.05))
            y = h // 2 + int(40 * math.cos(n * 0.04))
            area = 400 + int(200 * math.sin(n * 0.03))
            visible = (n % 60) >= 10      # 每 60 帧遮挡 10 帧
        elif self.name == "noise":
            x = w // 2 + int(70 * math.sin(n * 0.05)) + random.randint(-10, 10)
            y = h // 2 + int(40 * math.cos(n * 0.04)) + random.randint(-10, 10)
            area = 400 + int(200 * math.sin(n * 0.03))
            visible = True
        elif self.name == "switch":
            if n < 100:
                x = w // 2 + int(90 * math.sin(n * 0.05))
                y = h // 2
            else:
                # 第 100 帧切换目标到另一轨迹
                x = w // 2 - int(90 * math.sin((n - 100) * 0.05))
                y = h // 2 - 50
                if n == 100:
                    self.gt_switch = True
            area = 400
            visible = True
        else:  # mixed
            x = w // 2 + int(70 * math.sin(n * 0.06)) + random.randint(-4, 4)
            y = h // 2 + int(50 * math.cos(n * 0.05)) + random.randint(-4, 4)
            area = 400 + int(150 * math.sin(n * 0.04))
            visible = (n % 80) >= 8

        self.gt_x, self.gt_y, self.gt_area = x, y, area
        self.gt_visible = visible
        return {"gt_x": self.gt_x, "gt_y": self.gt_y, "gt_area": self.gt_area,
                "gt_visible": visible, "gt_switch": self.gt_switch}

    # --- 合成测量注入（mode="synthetic"）---
    def synthetic_measurement(self):
        # 返回带噪声的测量 (meas_cx, meas_cy, area, detected)；遮挡时 detected=0
        noise = 0.0
        if self.name == "noise":
            noise = 12.0
        elif self.name in ("occlusion", "mixed"):
            noise = 5.0
        elif self.name == "switch":
            noise = 4.0
        else:
            noise = 3.0
        if not self.gt_visible:
            return (0.0, 0.0, 0, 0)
        # 用 uniform 保证各 MicroPython 固件版本兼容（噪声为确定性均匀分布）
        cx = self.gt_x + random.uniform(-noise, noise)
        cy = self.gt_y + random.uniform(-noise, noise)
        return (cx, cy, self.gt_area, 1)

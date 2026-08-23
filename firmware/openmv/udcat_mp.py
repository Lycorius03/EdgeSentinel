# firmware/udcat_mp.py -- MicroPython 无 numpy 的 UDCAT 核心移植
# （计算动作选择 / 5 分量不确定性 + 场景歧义 / 渐进重捕获 + 自适应门限）
# 供 data_collector 在 MCU 上产出论文受控实验的真实 compute_action / u_t /
# 重捕获阶段，替代 JSONL 补充字段的硬编码占位。
# 与 PC 端语义对齐：src/udcat/compute/action_selector、core/uncertainty+scene、
# reacquisition/progressive、tracking/adaptive_gate。
# 仅标准库（math），MicroPython 可直接运行。
import math


class ComputeAction:
    # 计算动作档位（与 PC 端 udcat.compute.ComputeAction 对齐）
    LOCAL = "local"
    EXPANDED = "expanded"
    ENHANCED = "enhanced"
    GLOBAL = "global"
    ORDER = (LOCAL, EXPANDED, ENHANCED, GLOBAL)


class ActionSelector:
    # 查表 argmax E[ΔU]/C(a)：预算内可行动作中收益/成本最高者；
    # 无可行动作时退最廉档（预算低于所有成本仍产出决策）。
    # reductions 为 5 档分箱表（每动作元组长度 5），成本为 {动作: ms}。
    def __init__(self, costs, reductions,
                 weights=(0.30, 0.20, 0.20, 0.15, 0.15), delta_gain=0.5):
        self.costs = dict(costs)
        self.reductions = dict(reductions)
        self.weights = list(weights)
        self.delta_gain = float(delta_gain)

    def total(self, uncertainty):
        # uncertainty: (pos, motion, obs, lost, scene) 5 元组，返回加权裁剪标量
        s = 0.0
        for w, v in zip(self.weights, uncertainty):
            s += w * max(0.0, min(1.0, v))
        return max(0.0, min(1.0, s))

    def select(self, uncertainty, budget_ms, previous_total=None):
        raw = self.total(uncertainty)
        eff = raw
        if previous_total is not None:
            eff = max(0.0, min(1.0, raw + self.delta_gain * (raw - previous_total)))
        feasible = [a for a in ComputeAction.ORDER if self.costs[a] <= budget_ms]
        if not feasible:
            feasible = [min(self.costs, key=self.costs.get)]
        bin_index = min(4, int(eff * 5.0))
        best_action = ComputeAction.LOCAL
        best_value = -1.0
        best_reduction = 0.0
        for action in feasible:
            table = self.reductions[action]
            reduction = table[min(bin_index, len(table) - 1)]
            value = reduction / self.costs[action]
            if value > best_value:
                best_value = value
                best_action = action
                best_reduction = reduction
        return {"action": best_action, "uncertainty": raw, "cost_ms": self.costs[best_action],
                "expected_reduction": best_reduction, "value_per_ms": best_value}


def scene_uncertainty(candidates, candidate_ref=5.0, weights=(0.6, 0.4)):
    # U_scene = w_n·min(1, N_cand/ref) + w_f·(1 - mean q_i)，无候选 -> 0
    # candidates: 带 quality 属性的对象或 {"quality": q} dict 列表
    if not candidates:
        return 0.0
    count = min(1.0, len(candidates) / max(candidate_ref, 1.0))
    quality_sum = 0.0
    for c in candidates:
        if isinstance(c, dict):
            quality_sum += max(0.0, min(1.0, c.get("quality", 0.5)))
        else:
            quality_sum += max(0.0, min(1.0, c.quality))
    false_term = 1.0 - quality_sum / len(candidates)
    return max(0.0, min(1.0, weights[0] * count + weights[1] * false_term))


class Reacquisition:
    # 渐进重捕获：丢失帧映射阶段 + 搜索半径 R_t = k√tr(P) + λ_v·v + λ_l·N_lost
    def __init__(self, thresholds=(0, 1, 2, 4, 8, 15), radius_gain=2.5,
                 velocity_gain=1.0, lost_gain=6.0, max_radius=320.0, lost_after=30):
        self.thresholds = tuple(int(x) for x in thresholds)
        self.radius_gain = float(radius_gain)
        self.velocity_gain = float(velocity_gain)
        self.lost_gain = float(lost_gain)
        self.max_radius = float(max_radius)
        self.lost_after = int(lost_after)

    def stage(self, lost_frames):
        n = max(0, int(lost_frames))
        if n >= self.lost_after:
            return "lost"
        stages = ("track", "degraded", "predict", "local_reacq", "regional_reacq", "global_reacq")
        for i in range(len(self.thresholds) - 1, -1, -1):
            if n >= self.thresholds[i]:
                return stages[i]
        return "track"

    def radius(self, covariance, speed, lost_frames):
        r = (self.radius_gain * math.sqrt(max(0.0, covariance))
             + self.velocity_gain * max(0.0, speed)
             + self.lost_gain * max(0, int(lost_frames)))
        return min(self.max_radius, max(1.0, r))

    def adaptive_gate(self, gate_base, uncertainty, delta_speed, scene,
                      tau_max=15.0, k_u=1.0, k_v=0.02, k_s=1.0):
        scale = 1.0 + k_u * max(0.0, uncertainty) + k_v * max(0.0, delta_speed) + k_s * max(0.0, scene)
        return min(tau_max, max(gate_base, gate_base * scale))

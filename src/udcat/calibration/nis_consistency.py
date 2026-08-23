# calibration.nis_consistency — V2 A1: NIS 门控一致性标定与诊断（纯 Python，无 numpy）
# 背景：自适应 R 时变 + 门控截断使 NIS 偏离卡方分布（Chen 2023 / Barak Or 2025），
# 固定 χ² 阈值 τ_g 的统计有效性需用硬件数据验证。本模块提供：
#   1) 一致性率（滑动窗内 NIS∈[χ²0.05, χ²0.95] 的帧比例，理论 90%）
#   2) 经验 p95 与理论 χ²₀.₉₅(2) 的偏差
#   3) 标定判定：CONSISTENT / R_DRIFT / TAU_NEEDS_RECAL
# 供 Phase C 硬件采集数据（frame.bin → sd_parser → 本模块）标定 τ_g。
# 弃用说明（2026-08-18）：KITTI 已全部弃用（用户决策），本模块待红球运动真值（OpenMV 录制视频）就绪后实施。
from typing import List, Optional, Sequence

# χ²(2) 自由度：5%/95% 分位数
CHI2_LOW = 0.103
CHI2_HIGH = 5.991

# 标定默认阈值
DEFAULT_MIN_RATE = 0.85     # 一致性率低于此值 → R 标定漂移
DEFAULT_MAX_REL_DEV = 0.20  # 经验 p95 相对偏差超过此值 → τ_g 需重标


def consistency_rate(nis_seq: Sequence[float], chi2_low: float = CHI2_LOW,
                     chi2_high: float = CHI2_HIGH,
                     window: Optional[int] = None) -> float:
    # 滑动窗内 NIS 落在 [chi2_low, chi2_high] 内的帧比例（理论 ≈ 0.90）。
    # nis_seq: NIS 序列；window: 只统计最近 N 帧（None 统计全部）。空序列返回 0.0。
    seq = list(nis_seq)
    if window is not None:
        seq = seq[-window:]
    if not seq:
        return 0.0
    inside = sum(1.0 for n in seq if chi2_low <= n <= chi2_high)
    return inside / len(seq)


def empirical_p95(nis_seq: Sequence[float]) -> float:
    # 排序后取 95% 分位（线性索引 int(0.95*(n-1))，与 numpy.percentile 的默认线性插值近似）。
    # 空序列返回 0.0。
    seq = sorted(float(n) for n in nis_seq)
    if not seq:
        return 0.0
    idx = int(0.95 * (len(seq) - 1))
    return seq[idx]


def threshold_deviation(nis_seq: Sequence[float],
                        theoretical: float = CHI2_HIGH) -> float:
    # 经验 p95 相对理论 χ²₀.₉₅ 的偏差 (p95 - theoretical) / theoretical。
    # 正值 = NIS 偏大（门控过紧）；负值 = NIS 偏小（门控过松）。空序列返回 0.0。
    p95 = empirical_p95(nis_seq)
    if theoretical == 0.0 or not list(nis_seq):
        return 0.0
    return (p95 - theoretical) / theoretical


class NisConsistencyAnalyzer:
    # 标定判定器：输入 NIS 序列，输出一致性诊断与 τ_g 建议。
    # min_rate: 一致性率下界；max_rel_dev: p95 相对偏差上界。
    # 判定语义：CONSISTENT（无需调整）/ R_DRIFT（R/k_R 标定漂移，先重标 R）/
    # TAU_NEEDS_RECAL（τ_g 取经验 p95）/ NO_DATA（无数据）。
    def __init__(self, chi2_low: float = CHI2_LOW, chi2_high: float = CHI2_HIGH,
                 min_rate: float = DEFAULT_MIN_RATE,
                 max_rel_dev: float = DEFAULT_MAX_REL_DEV) -> None:
        self.chi2_low = chi2_low
        self.chi2_high = chi2_high
        self.min_rate = min_rate
        self.max_rel_dev = max_rel_dev

    def evaluate(self, nis_seq: Sequence[float]) -> dict:
        # 对 NIS 序列做一次性一致性标定，返回 dict：consistency_rate / empirical_p95 /
        # theoretical_p95 / rel_dev / tau_g_recommended / status。
        seq = list(nis_seq)
        if not seq:
            return {"status": "NO_DATA", "consistency_rate": 0.0,
                    "empirical_p95": 0.0, "theoretical_p95": self.chi2_high,
                    "rel_dev": 0.0, "tau_g_recommended": self.chi2_high}
        rate = consistency_rate(seq, self.chi2_low, self.chi2_high)
        p95 = empirical_p95(seq)
        rel_dev = threshold_deviation(seq, self.chi2_high)
        if rate < self.min_rate:
            status = "R_DRIFT"
        elif abs(rel_dev) > self.max_rel_dev:
            status = "TAU_NEEDS_RECAL"
        else:
            status = "CONSISTENT"
        return {
            "status": status,
            "consistency_rate": rate,
            "empirical_p95": p95,
            "theoretical_p95": self.chi2_high,
            "rel_dev": rel_dev,
            "tau_g_recommended": p95 if status == "TAU_NEEDS_RECAL" else self.chi2_high,
        }


def load_nis_from_csv(path: str, column: str = "nis") -> List[float]:
    # 从 sd_parser 产出的 CSV 读取 NIS 列（Phase C 硬件数据回传后的便捷入口）。
    # path: CSV 路径；column: NIS 字段名。返回 NIS 值列表（跳过缺失/空行）。
    import csv

    values: List[float] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw = row.get(column)
            if raw is not None and raw != "":
                values.append(float(raw))
    return values


def load_nis_from_jsonl(path: str, drop_recapture: bool = True,
                        recapture_nis_max: float = 0.05) -> List[float]:
    # 从真机 frame_log.jsonl 提取 NIS（仅 detected=1 帧）；drop_recapture 排除
    # 重捕获硬编码 NIS=0（recapture_correction 设 0，不参与一致性统计）
    import json

    seq: List[float] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("detected") != 1 or rec.get("nis") is None:
                continue
            n = float(rec["nis"])
            if drop_recapture and n <= recapture_nis_max:
                continue
            seq.append(n)
    return seq


def analyze_jsonl(path: str, drop_recapture: bool = True,
                  chi2_low: float = CHI2_LOW, chi2_high: float = CHI2_HIGH,
                  min_rate: float = DEFAULT_MIN_RATE,
                  max_rel_dev: float = DEFAULT_MAX_REL_DEV) -> dict:
    # 真机 JSONL 一致性一键诊断：load（排除重捕获帧）→ NisConsistencyAnalyzer 判定
    analyzer = NisConsistencyAnalyzer(chi2_low, chi2_high, min_rate, max_rel_dev)
    seq = load_nis_from_jsonl(path, drop_recapture)
    result = analyzer.evaluate(seq)
    result["n_frames"] = len(seq)
    result["jsonl"] = path
    return result

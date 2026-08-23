"""
Tests for calibration.nis_consistency — V2 A1 NIS 门控一致性标定。
"""
from udcat.calibration.nis_consistency import (
    CHI2_HIGH,
    NisConsistencyAnalyzer,
    consistency_rate,
    empirical_p95,
    threshold_deviation,
)


class TestNisStats:
    # 纯统计函数：一致性率 / 经验 p95 / 阈值偏差

    def test_consistency_rate_all_inside(self):
        # 全部落在 [0.103, 5.991] → 1.0
        assert consistency_rate([1.0, 2.0, 3.0, 4.0]) == 1.0

    def test_consistency_rate_partial(self):
        # 部分越界 → 命中数/总数
        assert consistency_rate([0.01, 1.0, 2.0, 10.0]) == 0.5

    def test_consistency_rate_empty(self):
        assert consistency_rate([]) == 0.0

    def test_consistency_rate_window(self):
        # 只统计最近 window 个
        seq = [0.01] * 100 + [1.0, 2.0, 3.0]
        assert consistency_rate(seq, window=3) == 1.0

    def test_empirical_p95(self):
        # 排序后 95% 分位：len=10, idx=int(0.95*9)=8 → 第 9 个排序值 = 9.0
        seq = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        assert empirical_p95(seq) == 9.0

    def test_threshold_deviation(self):
        # (p95 - theoretical) / theoretical
        seq = [5.991] * 10
        assert abs(threshold_deviation(seq, CHI2_HIGH)) < 1e-9


class TestNisConsistencyAnalyzer:
    # 标定判定器：一致 / R 漂移 / 阈值需重标

    def test_consistent(self):
        # NIS 大多落在 χ² 界内且 p95 接近理论值 → CONSISTENT
        seq = [1.0, 2.0, 3.0, 4.0, 5.5, 1.0, 2.0, 3.0, 4.0, 5.5]
        out = NisConsistencyAnalyzer().evaluate(seq)
        assert out["status"] == "CONSISTENT"
        assert out["consistency_rate"] >= 0.85
        assert out["tau_g_recommended"] == CHI2_HIGH  # 不替换

    def test_r_drift(self):
        # NIS 系统性偏大（R 低估）→ 一致性率过低 → R_DRIFT
        seq = [10.0, 12.0, 11.0, 9.0, 13.0]
        out = NisConsistencyAnalyzer().evaluate(seq)
        assert out["status"] == "R_DRIFT"

    def test_tau_needs_recal(self):
        # NIS 系统性偏小（R 高估）→ p95 偏离大 → TAU_NEEDS_RECAL
        seq = [1.0, 2.0, 1.5, 2.5, 1.8]
        out = NisConsistencyAnalyzer().evaluate(seq)
        assert out["status"] == "TAU_NEEDS_RECAL"
        # 建议 τ_g 取经验 p95
        assert out["tau_g_recommended"] == out["empirical_p95"]

    def test_empty_sequence(self):
        out = NisConsistencyAnalyzer().evaluate([])
        assert out["status"] == "NO_DATA"


class TestJsonlEntry:
    # 真机 frame_log.jsonl → NIS 序列（排除重捕获硬编码 NIS=0）→ 一致性判定

    def test_load_nis_from_jsonl_drops_recapture_and_lost(self):
        # 合成 JSONL：50 正常帧 + 10 重捕获帧(NIS=0) + 1 丢失帧(detected=0)
        import json
        import os
        import tempfile

        path = tempfile.mktemp(suffix=".jsonl")
        try:
            with open(path, "w", encoding="utf-8") as f:
                for i in range(50):
                    f.write(json.dumps({"detected": 1, "nis": 0.5 + i % 5}) + "\n")
                for _ in range(10):
                    f.write(json.dumps({"detected": 1, "nis": 0.0}) + "\n")
                f.write(json.dumps({"detected": 0, "nis": 0.0}) + "\n")
            from udcat.calibration.nis_consistency import load_nis_from_jsonl
            seq = load_nis_from_jsonl(path)
            assert len(seq) == 50
            assert all(n > 0.05 for n in seq)
        finally:
            os.remove(path)

    def test_analyze_jsonl_consistent(self):
        # 合成一致 NIS（均值 3、p95<5.991 附近）→ 判定不报警
        import json
        import os
        import tempfile

        path = tempfile.mktemp(suffix=".jsonl")
        try:
            with open(path, "w", encoding="utf-8") as f:
                for i in range(200):
                    f.write(json.dumps({"detected": 1, "nis": 1.0 + (i % 30) / 6.0}) + "\n")
            from udcat.calibration.nis_consistency import analyze_jsonl
            r = analyze_jsonl(path)
            assert r["n_frames"] == 200
            assert r["status"] in ("CONSISTENT", "TAU_NEEDS_RECAL")
            assert r["tau_g_recommended"] > 0.0
        finally:
            os.remove(path)

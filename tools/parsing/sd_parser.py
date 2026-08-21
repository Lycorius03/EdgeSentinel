"""
模块名: tools.sd_parser
功能: 将 OpenMV 硬件采集的二进制 frame.bin 转成 CSV/JSONL（方案A 数据回传后解析）
所属系统: EdgeSentinel — 硬件数据采集链路的 PC 端
创建日期: 2026-08-08
"""
import argparse
import csv
import json
import struct
import sys
from pathlib import Path

from udcat.calibration.nis_consistency import NisConsistencyAnalyzer

# 与 firmware/data_collector.py 的 RECORD_STRUCT/FIELDS 严格对应（177 字节小端），改格式需同步两处
RECORD_STRUCT = "<IBHBhBH" + "f" * 31 + "BBBB" + "f" * 9
RECORD_SIZE = struct.calcsize(RECORD_STRUCT)
FIELDS = [
    "timestamp_ms", "scenario_id", "run_id", "module_flags",
    "cx_offset", "detected", "area",
    "gt_cx", "gt_cy", "gt_area",
    "detector_confidence", "sharpness", "entropy",
    "kalman_cx", "kalman_cy", "kalman_vx", "kalman_vy",
    "nis", "R_adapted", "ellipse_major", "ellipse_minor", "ellipse_angle",
    "cv_area", "area_diff", "mask_ratio", "circularity",
    "u_t", "K_gain", "cx_filtered", "color_match", "shape_score",
    "rho_R1", "rho_R3", "rho_R4", "rho_R5", "rho_R6", "rho_R7",
    "final_confidence", "verdict_code",
    "fsm_state", "switch_detected", "occl_state",
    "perception_ms", "cv_ms", "kalman_ms", "symbolic_ms", "decision_ms", "pipeline_ms",
    "ram_kb", "temp_c", "fps",
]

SCENARIO_NAMES = ["smooth", "occlusion", "noise", "switch", "mixed"]
FSM_NAMES = {0: "INIT", 1: "TRACKING", 2: "ATTENUATED", 3: "REACQ", 4: "LOST"}
VERDICT_NAMES = {0: "LOW", 1: "MODERATE", 2: "HIGH", 3: "HARD"}


def parse_bin(path):
    # 逐条解包 177 字节记录；末尾不足一条的残缺字节丢弃并告警
    data = Path(path).read_bytes()
    records = []
    n_full = len(data) // RECORD_SIZE
    tail = len(data) % RECORD_SIZE
    if tail:
        print("[sd_parser] WARNING: %d trailing bytes dropped (incomplete record)" % tail)
    for i in range(n_full):
        chunk = data[i * RECORD_SIZE:(i + 1) * RECORD_SIZE]
        vals = struct.unpack(RECORD_STRUCT, chunk)
        records.append(dict(zip(FIELDS, vals)))
    return records


def write_csv(records, out_path):
    # 写 CSV（每帧一行，枚举字段转为可读名）
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in records:
            row = dict(r)
            row["fsm_state"] = FSM_NAMES.get(int(row["fsm_state"]), row["fsm_state"])
            row["verdict_code"] = VERDICT_NAMES.get(int(row["verdict_code"]), row["verdict_code"])
            w.writerow(row)


def write_jsonl(records, out_path):
    # 写 JSONL（每帧一条 JSON）
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _mean(vals):
    vals = list(vals)
    return sum(vals) / len(vals) if vals else 0.0


def print_summary(records):
    # 打印采集摘要：帧数/检出率/GT 跟踪误差/规则均值/状态分布/资源
    n = len(records)
    if n == 0:
        print("[sd_parser] empty records")
        return
    det = sum(1 for r in records if r["detected"])
    scen = SCENARIO_NAMES[int(records[0]["scenario_id"])] if records else "?"
    run = records[0]["run_id"] if records else 0
    flags = records[0]["module_flags"] if records else 0

    # GT 跟踪误差（GT 可见帧）
    errs = [abs(r["kalman_cx"] - r["gt_cx"]) for r in records if r["gt_area"] > 0]
    gt_err = _mean(errs)

    # 规则均值
    r5 = _mean(r["rho_R5"] for r in records)
    r1 = _mean(r["rho_R1"] for r in records)
    nis = _mean(r["nis"] for r in records)
    conf = _mean(r["final_confidence"] for r in records)
    u = _mean(r["u_t"] for r in records)
    ram = _mean(r["ram_kb"] for r in records)
    fps = _mean(r["fps"] for r in records)

    fsm_dist = {}
    for r in records:
        s = FSM_NAMES.get(int(r["fsm_state"]), str(r["fsm_state"]))
        fsm_dist[s] = fsm_dist.get(s, 0) + 1
    fsm_str = ", ".join("%s=%.0f%%" % (k, 100.0 * v / n) for k, v in sorted(fsm_dist.items()))

    print("[sd_parser] scenario=%s run=%d flags=0x%02x  frames=%d  detected=%d (%.1f%%)"
          % (scen, run, flags, n, det, 100.0 * det / n))
    print("[sd_parser] GT err(cx)=%.2fpx  mean final_conf=%.3f  mean u_t=%.3f" % (gt_err, conf, u))
    print("[sd_parser] mean NIS=%.3f  mean rho_R1=%.1f  mean rho_R5=%.3f" % (nis, r1, r5))

    # V2 A1: NIS 门控一致性标定（Phase C 硬件数据标定 τ_g 的直接入口）
    nis_an = NisConsistencyAnalyzer().evaluate([r["nis"] for r in records])
    print("[sd_parser] NIS consistency=%s  rate=%.3f (theo 0.90)  p95=%.2f (theo %.2f)"
          % (nis_an["status"], nis_an["consistency_rate"],
             nis_an["empirical_p95"], nis_an["theoretical_p95"]))
    if nis_an["status"] != "CONSISTENT":
        print("[sd_parser] NIS WARNING: %s — τ_g 建议 %.2f，R/k_R 需重标定"
              % (nis_an["status"], nis_an["tau_g_recommended"]))

    print("[sd_parser] mean RAM=%.1fKB  mean FPS=%.1f" % (ram, fps))
    print("[sd_parser] FSM dist: %s" % fsm_str)
    return {
        "frame_count": n,
        "detected_rate": det / n,
        "mean_tracking_error_cx_px": gt_err,
        "mean_final_confidence": conf,
        "mean_uncertainty": u,
        "mean_nis": nis,
        "mean_rho_R1": r1,
        "mean_rho_R5": r5,
        "mean_ram_kb": ram,
        "mean_fps": fps,
        "fsm_distribution": fsm_dist,
        "nis_consistency": nis_an,
    }


def main():
    parser = argparse.ArgumentParser(description="EdgeSentinel SD frame.bin -> CSV/JSONL")
    parser.add_argument("input", help="frame.bin path (OpenMV SD card 采集产物)")
    parser.add_argument("--out", default=None, help="输出前缀（默认同输入文件名）")
    args = parser.parse_args()

    records = parse_bin(args.input)
    out = args.out or (str(Path(args.input))[:-4] if str(Path(args.input)).endswith(".bin") else str(Path(args.input)))
    write_csv(records, out + ".csv")
    write_jsonl(records, out + ".jsonl")
    summary = print_summary(records)
    out_dir = Path(out).parent
    (out_dir / "summary_statistics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    anomalies = {
        "nis_over_gate_frames": [i for i, r in enumerate(records) if r["nis"] > 5.991],
        "non_finite_frames": [i for i, r in enumerate(records)
                              if any(isinstance(v, float) and not __import__("math").isfinite(v)
                                     for v in r.values())],
    }
    (out_dir / "anomalies.json").write_text(
        json.dumps(anomalies, indent=2), encoding="utf-8"
    )
    metadata_path = out_dir / "experiment_meta.json"
    if not metadata_path.exists():
        metadata_path.write_text(json.dumps({
            "source": str(Path(args.input)),
            "record_size_bytes": RECORD_SIZE,
            "field_count": len(FIELDS),
            "parser": "tools.parsing.sd_parser",
        }, indent=2), encoding="utf-8")
    print("[sd_parser] wrote %s.csv / %s.jsonl" % (out, out))
    return 0 if records else 1


if __name__ == "__main__":
    sys.exit(main())

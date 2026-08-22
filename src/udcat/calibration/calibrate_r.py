"""Calibrate the MiniKF R_base/k_R/q_acc against real on-device measurements.

Replays the raw red-blob measurements recorded by firmware/calib_collect.py
through a PC port of the MiniKF with swept noise parameters and picks the
settings whose NIS is chi-squared(2)-consistent (rate ~0.9, p95 ~5.991).
The on-device collector logs raw (cx, cy), the KF output, NIS and R per frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from udcat.calibration.nis_consistency import NisConsistencyAnalyzer

DAMP = 0.9        # occl_damp_factor
Q_INFLATE = 1.5   # occl_q_inflate
P_CAP = 400.0     # occl_p_cap
U_T = 0.3         # measurement uncertainty used by the on-device collector


@dataclass(frozen=True)
class KfParams:
    r_base: float = 8.0
    k_r: float = 2.0
    q_acc: float = 0.5


def replay(raw: list[dict], p: KfParams) -> list[float]:
    """Port of firmware mini_pipeline.MiniKF over the raw measurement sequence."""
    x = [160.0, 120.0, 0.0, 0.0]
    px = [100.0, 100.0, 10.0, 10.0]
    last_z = None
    nis_seq: list[float] = []
    for rec in raw:
        zx, zy, det = float(rec["raw_cx"]), float(rec["raw_cy"]), int(rec["det"])
        if det:
            r = p.r_base * (1.0 + p.k_r * U_T)
            if last_z is not None:
                x[2] = 0.7 * x[2] + 0.3 * (zx - last_z[0])
                x[3] = 0.7 * x[3] + 0.3 * (zy - last_z[1])
            last_z = (zx, zy)
            x[0] += x[2]
            x[1] += x[3]
            px[0] += px[2] + p.q_acc
            px[1] += px[3] + p.q_acc
            px[2] += p.q_acc
            px[3] += p.q_acc
            kx = px[0] / (px[0] + r)
            ky = px[1] / (px[1] + r)
            inx = zx - x[0]
            iny = zy - x[1]
            x[0] += kx * inx
            x[1] += ky * iny
            px[0] *= 1.0 - kx
            px[1] *= 1.0 - ky
            px[2] *= 1.0 - kx
            px[3] *= 1.0 - ky
            nis_seq.append(inx * inx / (px[0] + r) + iny * iny / (px[1] + r))
        else:
            x[2] *= DAMP
            x[3] *= DAMP
            q = p.q_acc * Q_INFLATE
            x[0] += x[2]
            x[1] += x[3]
            px[0] += px[2] + q
            px[1] += px[3] + q
            px[2] += q
            px[3] += q
            px = [min(v, P_CAP) for v in px]
    return nis_seq


def load_raw(path: Path) -> list[dict]:
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # dropped truncated tail record
    return out


def calibrate(path: Path, out_path: Path | None = None) -> dict:
    """Sweep R_base/k_R/q_acc and report the chi-squared-consistent settings."""
    raw = load_raw(path)
    if not raw:
        raise ValueError("no calibration records")
    det_frames = [r for r in raw if r["det"]]
    print(f"[calibrate_r] records={len(raw)} det={len(det_frames)} "
          f"({100.0 * len(det_frames) / len(raw):.1f}%)")

    analyzer = NisConsistencyAnalyzer()
    rows: list[dict] = []
    for r_base in (4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0):
        for k_r in (0.0, 1.0, 2.0, 3.0):
            for q_acc in (0.25, 0.5, 1.0, 2.0):
                nis = replay(raw, KfParams(r_base, k_r, q_acc))
                result = analyzer.evaluate(nis)
                score = abs(0.9 - result["consistency_rate"]) + 0.1 * abs(5.991 - result["empirical_p95"])
                rows.append({
                    "r_base": r_base, "k_r": k_r, "q_acc": q_acc,
                    "rate": result["consistency_rate"], "p95": result["empirical_p95"],
                    "status": result["status"], "score": score,
                })
    rows.sort(key=lambda r: r["score"])
    best = rows[0]
    print(f"[calibrate_r] best: r_base={best['r_base']} k_r={best['k_r']} "
          f"q_acc={best['q_acc']} rate={best['rate']:.3f} p95={best['p95']:.2f} "
          f"status={best['status']}")
    print("\n[calibrate_r] top 8 candidates:")
    for row in rows[:8]:
        print(f"  r_base={row['r_base']:6.0f} k_r={row['k_r']:.0f} q_acc={row['q_acc']:.2f} "
              f"rate={row['rate']:.3f} p95={row['p95']:6.2f} {row['status']}")
    report = {"source": str(path), "records": len(raw), "det_frames": len(det_frames),
              "best": best, "top_candidates": rows[:8]}
    if out_path is not None:
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[calibrate_r] wrote {out_path}")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Calibrate MiniKF noise params from real data")
    parser.add_argument("data", type=Path, help="calib_*.jsonl from firmware/calib_collect.py")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    calibrate(args.data, args.output)

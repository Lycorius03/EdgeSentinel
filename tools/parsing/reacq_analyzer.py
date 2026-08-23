"""
模块名: tools.parsing.reacq_analyzer
功能: 解析板端 frame_log.jsonl，提取丢失/重捕获段并统计重捕获跳变（eps_reacq 标定用）
所属系统: EdgeSentinel — 真机 UDCAT 重捕获验证的 PC 端分析
创建日期: 2026-08-23
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# 阶段排序与 firmware Reacquisition.stage() 输出对齐（重捕获深度单调递增）
STAGE_RANK = {"track": 0, "degraded": 1, "predict": 2, "local_reacq": 3,
              "regional_reacq": 4, "global_reacq": 5, "lost": 6}


def load_frames(jsonl_path: str) -> list[dict]:
    # 逐行解析板端 JSONL；跳过空行与损坏记录
    frames: list[dict] = []
    for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            frames.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return frames


def _measure(frame: dict) -> tuple[float, float] | None:
    # measure_cx/measure_cy 是 CVTracker 原始测量（缺失时回退 kalman 估计）
    cx = frame.get("measure_cx")
    cy = frame.get("measure_cy")
    if cx is None or cy is None:
        cx = frame.get("kalman_cx")
        cy = frame.get("kalman_cy")
    if cx is None or cy is None:
        return None
    return float(cx), float(cy)


def lost_segments(frames: list[dict], det_key: str = "detected",
                  stage_key: str = "reacquisition_stage") -> list[dict]:
    # 连续 detected=0 帧组成一段；记录段内最大重捕获阶段与重捕获跳变
    segments: list[dict] = []
    start: int | None = None
    for i, frame in enumerate(frames):
        lost = int(frame.get(det_key, 0)) == 0
        if lost and start is None:
            start = i
        elif not lost and start is not None:
            segments.append(_finalize(frames, start, i - 1, stage_key))
            start = None
    if start is not None:
        segments.append(_finalize(frames, start, len(frames) - 1, stage_key))
    return segments


def _finalize(frames: list[dict], start: int, end: int, stage_key: str) -> dict:
    # 段收尾：最大阶段、前/后测量、跳变距离、是否恢复
    ranks = [STAGE_RANK.get(str(frames[k].get(stage_key)), 0) for k in range(start, end + 1)]
    max_stage = max((k for k in STAGE_RANK if STAGE_RANK[k] == max(ranks)),
                    key=lambda s: STAGE_RANK[s])
    pre = _measure(frames[start - 1]) if start > 0 else None
    post = _measure(frames[end + 1]) if end + 1 < len(frames) else None
    jump = math.hypot(post[0] - pre[0], post[1] - pre[1]) if (pre and post) else None
    return {"start": start, "end": end, "duration": end - start + 1,
            "max_stage": max_stage, "pre_measure": pre, "post_measure": post,
            "reacq_jump_px": jump, "recovered": post is not None}


def summarize(segments: list[dict]) -> dict[str, Any]:
    # 汇总：段数/恢复数/各阶段计数/恢复时长分位/重捕获跳变 p95（eps_reacq 建议）
    durations = sorted(s["duration"] for s in segments)
    jumps = sorted(s["reacq_jump_px"] for s in segments if s["reacq_jump_px"] is not None)
    stages: dict[str, int] = {}
    for s in segments:
        stages[s["max_stage"]] = stages.get(s["max_stage"], 0) + 1
    return {"n_segments": len(segments), "n_recovered": len(jumps),
            "stages_reached": stages,
            "p50_duration": float(np.percentile(durations, 50, method="nearest")) if durations else None,
            "p90_duration": float(np.percentile(durations, 90, method="nearest")) if durations else None,
            "p95_duration": float(np.percentile(durations, 95, method="nearest")) if durations else None,
            "p50_jump_px": float(np.percentile(jumps, 50, method="nearest")) if jumps else None,
            "p90_jump_px": float(np.percentile(jumps, 90, method="nearest")) if jumps else None,
            "p95_jump_px": float(np.percentile(jumps, 95, method="nearest")) if jumps else None}


def main(argv: list[str] | None = None) -> int:
    # CLI：输入板端 frame_log.jsonl，打印重捕获段明细与 eps_reacq 标定建议
    import argparse

    parser = argparse.ArgumentParser(description="分析板端 frame_log.jsonl 的重捕获段")
    parser.add_argument("jsonl", help="板端 frame_log.jsonl 路径")
    parser.add_argument("--verbose", action="store_true", help="打印逐段明细")
    args = parser.parse_args(argv)
    frames = load_frames(args.jsonl)
    segs = lost_segments(frames)
    s = summarize(segs)
    if args.verbose:
        for seg in segs:
            jump = ("%.1fpx" % seg["reacq_jump_px"]) if seg["reacq_jump_px"] is not None else "n/a"
            print("[seg] frames %d-%d dur=%d stage=%s jump=%s recovered=%s"
                  % (seg["start"], seg["end"], seg["duration"], seg["max_stage"],
                     jump, seg["recovered"]))
    print("segments=%d recovered=%d" % (s["n_segments"], s["n_recovered"]))
    print("stages:", s["stages_reached"])
    print("duration p50/p90/p95:", s["p50_duration"], s["p90_duration"], s["p95_duration"])
    print("jump p50/p90/p95:", s["p50_jump_px"], s["p90_jump_px"], s["p95_jump_px"])
    print("=> eps_reacq 建议值 = p95_jump_px = %s" % s["p95_jump_px"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

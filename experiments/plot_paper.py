"""Publication-quality figures for the UDCAT paper.

Nine figures, all IEEE-compliant (serif, thin marks, bold panel letters,
colourblind-safe palette, vector PDF + 300 dpi PNG):

  fig1  method             closed-loop State->Uncertainty->Compute->Observation
  fig2  ablation           accuracy/robustness Pareto + RMSE/retention/uncertainty
  fig3  budget             budget sensitivity of full UDCAT (B=5 starved, B>=10 saturated)
  fig4  scenario           full-UDCAT robustness per scenario (design budget)
  fig5  perception         candidate richness and empty-rate on the ball dataset
  fig6  nis_calibration    NIS distributions before/after R calibration + chi2(2)
  fig7  trajectory         GT vs KF estimate through an occlusion + recovery
  fig8  adaptivity         closed loop: uncertainty -> compute action -> search radius
  fig9  recovery           B=5 starved (never recovers) vs B=10 (recovers) comparison

Run: PYTHONPATH=src python -m experiments.plot_paper
Visual QA of every figure is automated with a vision model
(.tmp_vision_qa.py) and used to iterate before shipping.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.plot_style import (PAL, CALIB, GRID, NARROW, PERCEPTION, OUT,
                                    WIDE, bars, load_json, load_rows, panel,
                                    save, setup_style)

EXPERIMENTS = ["b0_blob", "b1_blob_kalman", "b2_association", "b3_identity",
               "b4_adaptive_roi", "b5_progressive_reacquisition", "full_udcat"]
SHORT = ["B0", "B1", "B2", "B3", "B4", "B5", "Full"]
METRICS = ["track_retention", "rmse_px", "lost_frame_count",
           "mean_compute_cost_ms", "mean_uncertainty"]

# Stage families share one hue; the full system is the red accent.
FAMILY_COLOR = {e: PAL["grey"] for e in EXPERIMENTS}
FAMILY_COLOR.update({"b2_association": PAL["blue"], "b3_identity": PAL["sky"],
                     "b4_adaptive_roi": PAL["green"], "b5_progressive_reacquisition": PAL["orange"],
                     "full_udcat": PAL["red"]})


# ---------------------------------------------------------------- data helpers

def _stat(rows, metric):
    """Mean, standard error of the mean and n for a run list.

    Error bars throughout the figures are ±SEM (std / sqrt(n)); the raw
    standard deviation across runs is far larger than the mean in several
    ablation cells (mixed scenarios/seeds), which renders as a long clutter
    line. SEM is the honest uncertainty of the mean estimate.
    """
    vals = [float(r[metric]) for r in rows]
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0
    mean = sum(vals) / n
    std = (sum((v - mean) ** 2 for v in vals) / max(n - 1, 1)) ** 0.5
    return mean, std / math.sqrt(n), n


def ablation_b20(rows, budget=20.0) -> dict:
    """Per-stage stats at a fixed budget so the ablation is apples-to-apples."""
    out = {}
    for e in EXPERIMENTS:
        rs = [r for r in rows if r["experiment"] == e and r["budget_ms"] == budget]
        out[e] = {m: _stat(rs, m) for m in METRICS}
    return out


def scenario_full(rows, budget=20.0) -> dict:
    """Per-scenario stats of the deployed full system at the design budget."""
    out = {}
    for s in ["smooth", "switch", "occlusion", "noise", "mixed"]:
        rs = [r for r in rows if r["experiment"] == "full_udcat"
              and r["scenario"] == s and r["budget_ms"] == budget]
        out[s] = {"track_retention": _stat(rs, "track_retention"),
                  "rmse_px": _stat(rs, "rmse_px")}
    return out


def load_frame_log(scenario: str, budget: float) -> list[dict]:
    base = GRID / "subexperiments/full_udcat/runs"
    want = f"budget_ms-{budget:.1f}_scenario-{scenario}_seed-42_source_run-run_1"
    for d in base.glob("*"):
        if want in d.name:
            return [json.loads(l) for l in
                    (d / "frame_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    raise FileNotFoundError(f"no frame_log for {want}")


def _occ_rows(rows, scenario="occlusion", budget=10.0):
    return load_frame_log(scenario, budget)


# ------------------------------------------------------------------- fig 1

def fig_method():
    """UDCAT closed loop: State -> Uncertainty -> Compute -> Observation.

    The objective is a single title line at the top, the four boxes sit in a
    loop with perimeter arrows (nothing crosses text), the UART output is a
    centred bottom line, and the compute actions form a footer row. Every text
    element lives in its own horizontal band, so no arrow or label can collide.
    """
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(NARROW, 3.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 8.9); ax.axis("off")

    def box(cx, cy, w, h, text, fill):
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.03",
            linewidth=0.9, edgecolor=PAL["dark"], facecolor=fill))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=8)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(mpatches.FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
            linewidth=1.0, color=PAL["dark"]))

    # Title band (top), boxes span y 5.3-6.7 / 1.7-3.1, footer at the bottom.
    ax.text(5.0, 8.45,
            r"objective:  $a_t^*=\mathrm{argmax}_{a}\,\mathrm{E}[\Delta U]/C(a)$"
            r"    s.t.  $C(a)\leq B_t$",
            ha="center", va="center", fontsize=7.5, color=PAL["dark"])

    box(2.4, 6.0, 2.6, 1.4, "State $s_t$", "#EEF1F4")
    box(7.6, 6.0, 2.6, 1.4, "Uncertainty $U_t$", "#EEF1F4")
    box(7.6, 2.4, 2.6, 1.4, "Action $a_t^*$", "#DCE9F5")
    box(2.4, 2.4, 2.6, 1.4, "Observation $z_t$", "#EEF1F4")

    arrow(3.7, 6.0, 6.3, 6.0)      # State -> Uncertainty (top edge)
    arrow(7.6, 5.3, 7.6, 3.1)      # Uncertainty -> Action (right edge)
    arrow(6.3, 2.4, 3.7, 2.4)      # Action -> Observation (bottom edge)
    arrow(2.4, 3.1, 2.4, 5.3)      # Observation -> State (left gap, box top edge to State)

    # UART output (centred, clear of the left arrow at x=2.4).
    ax.text(5.0, 1.25, r"output:  $y_t=(c_x^{\mathrm{off}},\,\det,\,A)$",
            ha="center", va="center", fontsize=7.5, color=PAL["dark"])

    # Compute-action footer row.
    for i, (name, rad, cost) in enumerate(
            [("local", 15, 1), ("expanded", 30, 3), ("enhanced", 60, 8), ("global", 120, 15)]):
        ax.text(1.3 + 2.47 * i, 0.5, f"{name} ({rad}px, {cost}ms)", ha="center",
                va="center", fontsize=6.5, color=PAL["dark"])
    save(fig, "udcat_fig1_method")


# ------------------------------------------------------------------- fig 2

def fig_ablation(grid, rows):
    import matplotlib.pyplot as plt

    st = ablation_b20(rows)
    rmse = [st[e]["rmse_px"][0] for e in EXPERIMENTS]
    rmse_s = [st[e]["rmse_px"][1] for e in EXPERIMENTS]
    ret = [st[e]["track_retention"][0] for e in EXPERIMENTS]
    ret_s = [st[e]["track_retention"][1] for e in EXPERIMENTS]
    unc = [st[e]["mean_uncertainty"][0] for e in EXPERIMENTS]
    unc_s = [st[e]["mean_uncertainty"][1] for e in EXPERIMENTS]
    colors = [FAMILY_COLOR[e] for e in EXPERIMENTS]

    fig, axes = plt.subplots(2, 2, figsize=(WIDE, 5.2))
    # (a) accuracy-robustness Pareto (lower RMSE + higher retention = ideal).
    ax = axes[0, 0]
    for i in range(len(EXPERIMENTS) - 1):
        ax.plot([rmse[i], rmse[i + 1]], [ret[i], ret[i + 1]], color=PAL["light"],
                linewidth=1.2, zorder=1)
    ax.errorbar(rmse, ret, xerr=rmse_s, yerr=ret_s, fmt="none", ecolor=PAL["grey"],
                elinewidth=0.7, capsize=2.2, zorder=2)
    markers = ["o", "s", "o", "^", "s", "^", "D"]
    for i in range(6):
        ax.scatter([rmse[i]], [ret[i]], s=34, marker=markers[i], color=colors[i], zorder=3,
                   edgecolor=PAL["dark"], linewidth=0.4)
    ax.scatter([rmse[6]], [ret[6]], s=50, marker=markers[6], color=PAL["red"], zorder=3,
               edgecolor=PAL["dark"], linewidth=0.4)
    # Leader-line labels around the point cloud (explicit data positions).
    label_pos = {"b0_blob": (62.0, 0.72), "b1_blob_kalman": (50.5, 0.62),
                 "b2_association": (20.5, 0.32), "b3_identity": (3.5, 0.36),
                 "b4_adaptive_roi": (7.5, 0.72), "b5_progressive_reacquisition": (4.6, 0.93),
                 "full_udcat": (10.5, 0.86)}
    for i, e in enumerate(EXPERIMENTS):
        ax.annotate(SHORT[i], xy=(rmse[i], ret[i]), xytext=label_pos[e], fontsize=6.2,
                    color=PAL["dark"], ha="center",
                    arrowprops=dict(arrowstyle="-", color=PAL["grey"], lw=0.5))
    ax.set_xlabel("RMSE (px), lower is better")
    ax.set_ylabel("Track retention")
    ax.set_xlim(0, 66); ax.set_ylim(0.2, 1.0)
    ax.set_xticks([0, 20, 40, 60]); ax.set_xticklabels(["0", "20", "40", "60"])
    ax.annotate("ideal", xy=(0.8, 0.975), xytext=(2.2, 0.99), fontsize=6.5,
                color=PAL["green"], arrowprops=dict(arrowstyle="-|>", color=PAL["green"], lw=0.8))
    panel(ax, "a")

    # (b) RMSE bars with the improvement vs the naive baseline on the last bar.
    ax = axes[0, 1]
    bars(ax, SHORT, rmse, rmse_s, colors, "RMSE (px)", ylim=(0, 72))
    pct = 100.0 * (1.0 - rmse[-1] / rmse[0])
    ax.text(6, rmse[-1] + rmse_s[-1] + 4.5, f"{rmse[-1]:.1f}px ({pct:.0f}%)",
            ha="center", fontsize=6.5, color=PAL["red"], fontweight="bold")
    panel(ax, "b")

    # (c) retention bars with the 0.9 target reference.
    ax = axes[1, 0]
    bars(ax, SHORT, ret, ret_s, colors, "Track retention", ylim=(0, 1.22))
    ax.axhline(0.9, color=PAL["grey"], ls="--", lw=0.7)
    ax.text(3.5, 1.14, "target 0.9", fontsize=6, color=PAL["grey"], ha="center")
    ax.text(6, min(ret[-1] + ret_s[-1] + 0.07, 1.19), f"{ret[-1]:.2f}",
            ha="center", fontsize=6.5, color=PAL["red"])
    panel(ax, "c")

    # (d) mean uncertainty (UDCAT drives uncertainty down).
    ax = axes[1, 1]
    bars(ax, SHORT, unc, unc_s, colors, "Mean uncertainty $U_t$", ylim=(0, 0.62))
    ax.text(6, unc[-1] + unc_s[-1] + 0.05, f"{unc[-1]:.2f}",
            ha="center", fontsize=6.5, color=PAL["red"])
    panel(ax, "d")
    save(fig, "udcat_fig2_ablation")


# ------------------------------------------------------------------- fig 3

def fig_budget(grid):
    import matplotlib.pyplot as plt

    s = grid["budget_sensitivity_full_udcat"]
    budgets = [5.0, 10.0, 15.0, 20.0]
    panels = [("rmse_px", "RMSE (px)", PAL["red"], (0, 16)),
              ("track_retention", "Track retention", PAL["blue"], (0.35, 1.05)),
              ("lost_frame_count", "Lost frames", PAL["orange"], (0, 220)),
              ("mean_compute_cost_ms", "Mean compute cost (ms)", PAL["green"], (1.85, 2.5))]
    fig, axes = plt.subplots(2, 2, figsize=(WIDE, 5.0), sharex=True)
    for (key, ylabel, color, ylim), ax in zip(panels, axes.flat):
        mean = [s[key][f"{b:.1f}"]["mean"] for b in budgets]
        std = [s[key][f"{b:.1f}"]["std"] / (s[key][f"{b:.1f}"]["n"] ** 0.5)
               for b in budgets]
        ax.axvspan(4.2, 5.8, color=PAL["light"], zorder=0)
        ax.errorbar(budgets, mean, yerr=std, marker="o", ms=3.5, color=color,
                    lw=1.3, capsize=2.2, elinewidth=0.6, zorder=3)
        ax.set_ylabel(ylabel, labelpad=1)
        ax.set_ylim(*ylim)
        ax.set_xlim(4.2, 20.8)
        ax.set_xticks(budgets)
        ax.set_xticklabels([f"{b:.0f}" for b in budgets])
    axes[0, 0].text(5.0, 0.92, "starved", transform=axes[0, 0].get_yaxis_transform(),
                    ha="center", fontsize=6.5, color=PAL["grey"])
    for letter, ax in zip("abcd", axes.flat):
        panel(ax, letter)
    for ax in axes[1, :]:
        ax.set_xlabel("Budget $B_t$ (ms)")
    save(fig, "udcat_fig3_budget")


# ------------------------------------------------------------------- fig 4

def fig_scenario(rows):
    import matplotlib.pyplot as plt

    scen = scenario_full(rows)
    order = ["smooth", "switch", "occlusion", "noise", "mixed"]
    labels = [s.capitalize() for s in order]
    ret = [scen[s]["track_retention"][0] for s in order]
    ret_s = [scen[s]["track_retention"][1] for s in order]
    rmse = [scen[s]["rmse_px"][0] for s in order]
    rmse_s = [scen[s]["rmse_px"][1] for s in order]

    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.9))
    bars(axes[0], labels, ret, ret_s, PAL["blue"], "Track retention", ylim=(0, 1.22))
    axes[0].axhline(0.9, color=PAL["grey"], ls="--", lw=0.7)
    axes[0].text(4.45, 1.0, "target 0.9", fontsize=6, color=PAL["grey"], ha="center")
    panel(axes[0], "a")
    bars(axes[1], labels, rmse, rmse_s, PAL["orange"], "RMSE (px)", ylim=(0, 30))
    panel(axes[1], "b")
    save(fig, "udcat_fig4_scenario")


# ------------------------------------------------------------------- fig 5

def fig_perception(perc):
    import matplotlib.pyplot as plt

    scen = perc["scenarios"]
    labels = [{"p1_occlusion": "P1 Occ", "p2_red_clutter": "P2 Clutter",
               "p3_motion_blur": "P3 Blur", "p4_scale_edge": "P4 Scale",
               "p5_multi_light": "P5 Light", "p6_static_ref": "P6 Ref"}[s["scenario"]]
              for s in scen]
    cands = [s["mean_candidates"] for s in scen]
    cand_s = [s["std_candidates"] / (max(s["images"], 1) ** 0.5) for s in scen]
    empty = [s["empty_rate"] * 100.0 for s in scen]

    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.9))
    bars(axes[0], labels, cands, cand_s, PAL["sky"], "Mean candidates", ylim=(0, 11))
    axes[0].axhline(1.0, color=PAL["grey"], ls="--", lw=0.7)
    axes[0].text(2.8, 1.7, "target only", fontsize=6, color=PAL["grey"], ha="center")
    panel(axes[0], "a")
    bars(axes[1], labels, empty, [0.0] * len(empty), PAL["red"], "Empty frames (%)",
         ylim=(0, 16))
    for i, v in enumerate(empty):
        # Explicit labels on every bar so the measured zeros read as data.
        axes[1].annotate(f"{v:.0f}", (i, v), textcoords="offset points",
                         xytext=(0, 3), ha="center", fontsize=6, color=PAL["dark"])
    panel(axes[1], "b")
    save(fig, "udcat_fig5_perception")


# ------------------------------------------------------------------- fig 6

def fig_nis(calib_path):
    import matplotlib.pyplot as plt
    from udcat.calibration.calibrate_r import KfParams, load_raw, replay
    from udcat.calibration.nis_consistency import CHI2_LOW, CHI2_HIGH

    raw = load_raw(Path(calib_path))
    # Show the gate region (0-18); the far tail (NIS > 18) is a tiny outlier
    # fraction and only adds empty space.
    xmax = 18.0
    old = [n for n in replay(raw, KfParams(8.0, 2.0, 0.5)) if n <= xmax]
    new = [n for n in replay(raw, KfParams(32.0, 2.0, 1.0)) if n <= xmax]

    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.9))
    ax = axes[0]
    bins = np.linspace(0, xmax, 72)
    ax.hist(old, bins=bins, alpha=0.55, color=PAL["grey"],
            label="R=8 (pre-calibration)")
    ax.hist(new, bins=bins, alpha=0.6, color=PAL["blue"],
            label="R=32 (calibrated)")
    x = np.linspace(0, xmax, 200)
    width = bins[1] - bins[0]
    ax.plot(x, 0.5 * np.exp(-x / 2) * len(new) * width, color=PAL["dark"], lw=1.0,
            label=r"$\chi^2_2$")
    ax.axvline(CHI2_HIGH, color=PAL["red"], ls="--", lw=0.9, label=f"gate {CHI2_HIGH:.0f}")
    ax.set_xlim(0, xmax)
    ax.set_xlabel("NIS"); ax.set_ylabel("Frames")
    ax.legend(fontsize=6, loc="upper right", frameon=False)
    panel(ax, "a")

    ax = axes[1]
    rs = [4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0]
    rates = []
    for r in rs:
        nis = replay(raw, KfParams(r, 2.0, 1.0))
        rates.append(sum(1 for n in nis if CHI2_LOW <= n <= CHI2_HIGH) / len(nis))
    r32 = rates[rs.index(32.0)]
    ax.plot(rs, rates, marker="o", ms=3.5, color=PAL["green"], lw=1.3)
    ax.axvline(32.0, color=PAL["red"], ls="--", lw=0.9)
    ax.annotate(f"selected R=32\n({r32:.2f})", xy=(32.0, r32), xytext=(42, r32 + 0.04),
                fontsize=6.5, color=PAL["red"],
                arrowprops=dict(arrowstyle="-|>", color=PAL["red"], lw=0.7))
    ax.set_xlabel("Measurement noise $R_{\\mathrm{base}}$")
    ax.set_ylabel("Consistency rate")
    ax.set_ylim(0.52, 0.78)
    panel(ax, "b")
    save(fig, "udcat_fig6_nis_calibration")


# ------------------------------------------------------------------- fig 7

def fig_trajectory():
    import matplotlib.pyplot as plt

    rows = load_frame_log("occlusion", 10.0)
    f = [r["frame_index"] for r in rows]
    gt_x = [r["ground_truth_cx"] for r in rows]
    gt_y = [r["ground_truth_cy"] for r in rows]
    est_x = [r["predicted_cx"] for r in rows]
    est_y = [r["predicted_cy"] for r in rows]
    err = [r["tracking_error_px"] for r in rows]
    lost = [r["lost_frames"] > 0 for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.9))
    ax = axes[0]
    ax.plot(gt_x, gt_y, color=PAL["black"], lw=1.4, zorder=2)
    ax.plot(est_x, est_y, color=PAL["blue"], lw=1.3, ls="--", zorder=3)
    occ_pts = [(x, y) for x, y, l in zip(gt_x, gt_y, lost) if l]
    if occ_pts:
        ox, oy = zip(*occ_pts)
        ax.plot(ox, oy, color=PAL["orange"], lw=3.2, zorder=4, alpha=0.85)
    ax.scatter([gt_x[0]], [gt_y[0]], marker="o", s=30, color=PAL["green"], zorder=6,
               edgecolor=PAL["dark"], linewidth=0.4)
    ax.scatter([gt_x[-1]], [gt_y[-1]], marker="s", s=30, color=PAL["red"], zorder=6,
               edgecolor=PAL["dark"], linewidth=0.4)
    ax.text(gt_x[0] + 3, gt_y[0] + 4, "start", fontsize=6, color=PAL["dark"])
    ax.text(gt_x[-1] - 3, gt_y[-1] - 4, "end", fontsize=6, color=PAL["dark"], ha="right")
    ax.annotate("ground truth", xy=(341, 279), xytext=(360, 288), fontsize=6.5,
                color=PAL["black"], ha="left",
                arrowprops=dict(arrowstyle="-", color=PAL["black"], lw=0.5))
    ax.annotate("estimate", xy=(381, 227), xytext=(386, 234), fontsize=6.5,
                color=PAL["blue"], ha="left",
                arrowprops=dict(arrowstyle="-", color=PAL["blue"], lw=0.5))
    if occ_pts:
        ax.annotate("occluded", xy=(356, 224), xytext=(318, 232), fontsize=6.5,
                    color=PAL["orange"], ha="center",
                    arrowprops=dict(arrowstyle="-", color=PAL["orange"], lw=0.5))
    ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
    ax.set_xlim(250, 398)
    panel(ax, "a")

    ax = axes[1]
    ax.fill_between(f, 0, 1, where=lost, color=PAL["orange"], alpha=0.25,
                    transform=ax.get_xaxis_transform())
    ax.plot(f, err, color=PAL["red"], lw=1.1)
    ax.text(49.5, 0.75, "occlusion", fontsize=6.5, color=PAL["orange"],
            transform=ax.get_xaxis_transform(), ha="center")
    ax.set_xlabel("Frame"); ax.set_ylabel("Tracking error (px)")
    ax.set_ylim(0, 20)
    panel(ax, "b")
    save(fig, "udcat_fig7_trajectory")


# ------------------------------------------------------------------- fig 8

def fig_adaptivity():
    import matplotlib.pyplot as plt

    rows = load_frame_log("occlusion", 10.0)
    f = [r["frame_index"] for r in rows]
    cost = [r["compute_cost_ms"] for r in rows]
    rad = [r["reacquisition_radius"] for r in rows]
    unc = [r["uncertainty_total"] for r in rows]
    lost = [r["lost_frames"] > 0 for r in rows]

    fig, axes = plt.subplots(3, 1, figsize=(WIDE, 5.2), sharex=True,
                             gridspec_kw={"hspace": 0.2})
    for ax in axes:
        ax.fill_between(f, 0, 1, where=lost, color=PAL["orange"], alpha=0.22,
                        transform=ax.get_xaxis_transform())
    # Temporal alignment lines: escalation at f50, recovery at f55.
    for x_ev in (50.0, 55.0):
        for ax in axes:
            ax.axvline(x_ev, color=PAL["grey"], ls="--", lw=0.6, alpha=0.6, zorder=1)
    axes[0].step(f, cost, where="post", color=PAL["red"], lw=1.3, zorder=2)
    axes[0].set_ylabel("Compute cost\n(ms/frame)", labelpad=1)
    axes[0].set_ylim(0, 8)
    axes[0].annotate("escalate", xy=(50, 6), xytext=(52.6, 7.2), fontsize=6.5,
                     color=PAL["red"], ha="center",
                     arrowprops=dict(arrowstyle="-|>", color=PAL["red"], lw=0.7))
    panel(axes[0], "a")
    axes[1].plot(f, rad, color=PAL["blue"], lw=1.2, zorder=2)
    axes[1].set_ylabel("Search radius\n(px)", labelpad=1)
    axes[1].set_ylim(0, 40)
    axes[1].annotate("radius grows", xy=(52, 30), xytext=(58, 36), fontsize=6.5,
                     color=PAL["blue"], ha="center",
                     arrowprops=dict(arrowstyle="-|>", color=PAL["blue"], lw=0.7))
    panel(axes[1], "b")
    axes[2].plot(f, unc, color=PAL["green"], lw=1.4, zorder=2)
    axes[2].set_ylabel("Uncertainty $U_t$", labelpad=1)
    axes[2].set_ylim(0.12, 0.36)
    axes[2].set_yticks([0.15, 0.20, 0.25, 0.30])
    axes[2].set_xticks(range(40, 63, 5))
    axes[2].set_xlabel("Frame")
    axes[2].annotate("recovers", xy=(55.5, 0.20), xytext=(58.2, 0.315), fontsize=6.5,
                     color=PAL["green"], ha="center",
                     arrowprops=dict(arrowstyle="-|>", color=PAL["green"], lw=0.7))
    panel(axes[2], "c")
    axes[0].set_xlim(38, 62)
    save(fig, "udcat_fig8_adaptivity")


# ------------------------------------------------------------------- fig 9

def fig_recovery():
    import matplotlib.pyplot as plt

    lo = load_frame_log("occlusion", 5.0)
    hi = load_frame_log("occlusion", 10.0)
    f5 = [r["frame_index"] for r in lo]
    r5 = [r["reacquisition_radius"] for r in lo]
    lost5 = [r["lost_frames"] > 0 for r in lo]
    f10 = [r["frame_index"] for r in hi]
    r10 = [r["reacquisition_radius"] for r in hi]

    fig, ax = plt.subplots(figsize=(NARROW, 2.6))
    ax.fill_between(f5, 0, 1, where=lost5, color=PAL["orange"], alpha=0.2,
                    transform=ax.get_xaxis_transform())
    ax.text(48, 0.6, "occlusion", fontsize=6.5, color=PAL["orange"],
            transform=ax.get_xaxis_transform(), ha="center")
    ax.plot(f5, r5, marker="o", ms=2.8, mec=PAL["dark"], mew=0.3, color=PAL["grey"],
            lw=1.1, label="B=5 ms (starved)", zorder=3)
    ax.plot(f10, r10, marker="s", ms=3.0, mec=PAL["dark"], mew=0.3, color=PAL["green"],
            lw=1.1, label="B=10 ms", zorder=3)
    ax.annotate("no recovery", xy=(76, 15.5), xytext=(68, 19), fontsize=6.5,
                color=PAL["grey"],
                arrowprops=dict(arrowstyle="-|>", color=PAL["grey"], lw=0.7))
    ax.annotate("recaptures @ f55", xy=(55, 28), xytext=(56.5, 34.5), fontsize=6.5,
                color=PAL["green"],
                arrowprops=dict(arrowstyle="-|>", color=PAL["green"], lw=0.7))
    ax.set_xlabel("Frame"); ax.set_ylabel("Search radius (px)")
    ax.set_ylim(0, 36)
    ax.set_xlim(0, 86)
    ax.set_xticks(range(0, 86, 10))
    ax.legend(fontsize=6, loc="upper left", frameon=False)
    save(fig, "udcat_fig9_recovery")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render UDCAT paper figures")
    parser.add_argument("--nis-data", default=str(CALIB))
    parser.add_argument("--skip", nargs="*", default=[], help="figure names to skip")
    args = parser.parse_args()

    setup_style()
    OUT.mkdir(exist_ok=True)
    grid = load_json(GRID / "analysis_grid_summary.json")
    rows = load_rows()
    perc = load_json(PERCEPTION)

    figures = {
        "method": fig_method,
        "ablation": lambda: fig_ablation(grid, rows),
        "budget": lambda: fig_budget(grid),
        "scenario": lambda: fig_scenario(rows),
        "perception": lambda: fig_perception(perc),
        "nis": lambda: fig_nis(args.nis_data),
        "trajectory": fig_trajectory,
        "adaptivity": fig_adaptivity,
        "recovery": fig_recovery,
    }
    for name, fn in figures.items():
        if name not in args.skip:
            fn()

    # Headline numbers behind the figures (source-of-truth audit).
    st = ablation_b20(rows)
    print("\n== ablation at B=20 (mean over 60 runs) ==")
    for e in EXPERIMENTS:
        print(f"{e:<26} ret={st[e]['track_retention'][0]:.3f} "
              f"rmse={st[e]['rmse_px'][0]:.2f} unc={st[e]['mean_uncertainty'][0]:.3f}")
    print(f"[plot] {len(figures)} figures -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

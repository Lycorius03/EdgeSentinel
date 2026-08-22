"""Publication-quality figures for the UDCAT paper.

Renders the ablation, budget-sensitivity, scenario and perception-benchmark
results from the collected experiment data using the SciencePlots IEEE style,
a colourblind-safe Okabe-Ito palette, vector PDF plus 300 dpi PNG output and
the IEEE font/print conventions (serif body, thin axes, no top/right spines).

Run: PYTHONPATH=src python -m experiments.plot_paper
Outputs to figures/ (udcat_fig1_ablation, udcat_fig2_budget, ...).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

try:
    import scienceplots  # noqa: F401  registers the 'science'/'ieee' styles
    plt.style.use(["science", "ieee", "no-latex"])
except Exception:
    # Fallback to the hand-configured publication rcParams (no LaTeX needed).
    mpl.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.linewidth": 0.5,
        "savefig.dpi": 300, "pdf.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False, "grid.alpha": 0.2,
    })

# Colourblind-safe Okabe-Ito palette.
OKABE_ITO = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "vermillion": "#D55E00", "yellow": "#F0E442", "grey": "#999999",
}

GRID = "experiments/runs/batch_20260822T132022Z_realdata_grid/analysis_grid_summary.json"
PERCEPTION = "experiments/runs/perception_benchmark.json"
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

EXPERIMENT_LABELS = {
    "b0_blob": "B0 MaxBlob", "b1_blob_kalman": "B1 MaxBlob+KF",
    "b2_association": "B2 Assoc.", "b3_identity": "B3 +Identity",
    "b4_adaptive_roi": "B4 +ROI", "b5_progressive_reacquisition": "B5 +Reacq.",
    "full_udcat": "Full UDCAT",
}


def _save(fig, name: str) -> None:
    """Write vector PDF and 300 dpi PNG, then close the figure."""
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {name}.pdf / {name}.png")


def _bars(ax, labels, means, stds, color, ylabel, title=None):
    """Bars with error bars; x labels at 45 deg for readability."""
    x = range(len(labels))
    ax.bar(x, means, yerr=stds, capsize=2.5, color=color, edgecolor="black",
           linewidth=0.4, error_kw={"elinewidth": 0.6})
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=9, pad=3)


def fig_ablation(grid: dict) -> None:
    """Two panels: RMSE and retention across the ablation grid."""
    exps = ["b0_blob", "b1_blob_kalman", "b2_association", "b3_identity",
            "b4_adaptive_roi", "b5_progressive_reacquisition", "full_udcat"]
    labels = [EXPERIMENT_LABELS[e] for e in exps]
    rmse = [grid["per_experiment"][e]["rmse_px"]["mean"] for e in exps]
    rmse_std = [grid["per_experiment"][e]["rmse_px"]["std"] for e in exps]
    ret = [grid["per_experiment"][e]["track_retention"]["mean"] for e in exps]
    ret_std = [grid["per_experiment"][e]["track_retention"]["std"] for e in exps]
    colors = [OKABE_ITO["grey"]] * 3 + [OKABE_ITO["blue"], OKABE_ITO["sky"],
                                        OKABE_ITO["green"], OKABE_ITO["red"]]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6))
    _bars(axes[0], labels, rmse, rmse_std, colors, "Tracking error (px)", "(a) RMSE")
    axes[0].axhline(5.99, color=OKABE_ITO["grey"], ls="--", lw=0.6)
    axes[0].text(6.3, 6.3, "5.99px", fontsize=6, color=OKABE_ITO["grey"])
    _bars(axes[1], labels, ret, ret_std, colors, "Retention", "(b) Track retention")
    axes[1].axhline(0.9, color=OKABE_ITO["grey"], ls="--", lw=0.6)
    axes[1].text(6.3, 0.905, "0.9", fontsize=6, color=OKABE_ITO["grey"])
    fig.tight_layout()
    _save(fig, "udcat_fig1_ablation")


def fig_budget(grid: dict) -> None:
    """Budget sensitivity of Full UDCAT: B=5 degrades, B>=10 saturates."""
    budgets = ["5.0", "10.0", "15.0", "20.0"]
    sens = grid["budget_sensitivity_full_udcat"]
    rmse = [sens["rmse_px"][b]["mean"] for b in budgets]
    rmse_std = [sens["rmse_px"][b]["std"] for b in budgets]
    ret = [sens["track_retention"][b]["mean"] for b in budgets]
    lost = [sens["lost_frame_count"][b]["mean"] for b in budgets]
    cost = [sens["mean_compute_cost_ms"][b]["mean"] for b in budgets]
    x = range(len(budgets))
    bl = [float(b) for b in budgets]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
    axes[0].bar(x, rmse, yerr=rmse_std, capsize=2.5, color=OKABE_ITO["red"],
                edgecolor="black", linewidth=0.4, error_kw={"elinewidth": 0.6})
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(budgets)
    axes[0].set_xlabel("Budget (ms)"); axes[0].set_ylabel("RMSE (px)")
    axes[0].set_title("(a) RMSE", fontsize=9, pad=3)
    axes[1].bar(x, ret, color=OKABE_ITO["blue"], edgecolor="black",
                linewidth=0.4)
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(budgets)
    axes[1].set_xlabel("Budget (ms)"); axes[1].set_ylabel("Retention")
    axes[1].set_ylim(0.6, 0.9); axes[1].set_title("(b) Retention", fontsize=9, pad=3)
    axes[2].bar(x, lost, color=OKABE_ITO["green"], edgecolor="black",
                linewidth=0.4)
    axes[2].set_xticks(list(x)); axes[2].set_xticklabels(budgets)
    axes[2].set_xlabel("Budget (ms)"); axes[2].set_ylabel("Lost frames")
    axes[2].set_title("(c) Lost frames", fontsize=9, pad=3)
    fig.tight_layout()
    _save(fig, "udcat_fig2_budget")
    print(f"[plot] budget compute cost per frame: {[f'{c:.1f}ms' for c in cost]}")


def fig_scenario(grid: dict) -> None:
    """Per-scenario robustness (retention), averaged over all configs."""
    scen = grid["per_scenario"]
    order = ["smooth", "switch", "occlusion", "mixed", "noise"]
    labels = [s.capitalize() for s in order]
    ret = [scen[s]["track_retention"]["mean"] for s in order]
    ret_std = [scen[s]["track_retention"]["std"] for s in order]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    _bars(ax, labels, ret, ret_std, OKABE_ITO["purple"], "Retention")
    ax.set_ylim(0.4, 0.9)
    fig.tight_layout()
    _save(fig, "udcat_fig3_scenario")


def fig_perception(perc: dict) -> None:
    """Perception benchmark: mean candidate count per scenario with empty rate."""
    scen = perc["scenarios"]
    labels = [s["scenario"].replace("p", "p").replace("_", " ") for s in scen]
    cands = [s["mean_candidates"] for s in scen]
    empty = [s["empty_rate"] * 100.0 for s in scen]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4))
    axes[0].bar(range(len(labels)), cands, color=OKABE_ITO["sky"],
                edgecolor="black", linewidth=0.4)
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    axes[0].set_ylabel("Mean candidates"); axes[0].set_title("(a) Candidates",
                                                            fontsize=9, pad=3)
    axes[1].bar(range(len(labels)), empty, color=OKABE_ITO["red"],
                edgecolor="black", linewidth=0.4)
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    axes[1].set_ylabel("Empty frames (%)"); axes[1].set_title("(b) Empty rate",
                                                             fontsize=9, pad=3)
    fig.tight_layout()
    _save(fig, "udcat_fig4_perception")


def fig_nis(calib_path: str) -> None:
    """NIS distribution on real data before/after calibration vs chi-squared(2)."""
    import numpy as np
    from udcat.calibration.calibrate_r import KfParams, load_raw, replay
    from udcat.calibration.nis_consistency import CHI2_HIGH

    raw = load_raw(Path(calib_path))
    old_nis = replay(raw, KfParams(8.0, 2.0, 0.5))      # R_DRIFT (pre-calibration)
    new_nis = replay(raw, KfParams(32.0, 2.0, 1.0))     # calibrated
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    bins = np.linspace(0, 30, 60)
    ax.hist([n for n in old_nis if n <= 30], bins=bins, alpha=0.55,
            color=OKABE_ITO["grey"], label="R=8 (pre-calibration)")
    ax.hist([n for n in new_nis if n <= 30], bins=bins, alpha=0.7,
            color=OKABE_ITO["blue"], label="R=32 (calibrated)")
    ax.axvline(CHI2_HIGH, color=OKABE_ITO["red"], ls="--", lw=0.8,
               label=f"gate {CHI2_HIGH}")
    ax.set_xlabel("NIS"); ax.set_ylabel("Frames")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    _save(fig, "udcat_fig5_nis_calibration")


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Render UDCAT paper figures")
    parser.add_argument("--nis-data", default="data/real_collect/calib_000809.jsonl",
                        help="calibration jsonl for the NIS figure")
    args = parser.parse_args()
    grid = json.loads(Path(GRID).read_text(encoding="utf-8"))
    perc = json.loads(Path(PERCEPTION).read_text(encoding="utf-8"))
    fig_ablation(grid)
    fig_budget(grid)
    fig_scenario(grid)
    fig_perception(perc)
    fig_nis(args.nis_data)
    print(f"[plot] figures written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared style, colourblind-safe palette and figure helpers for the UDCAT paper.

Single source of truth for the IEEE-style rcParams (SciencePlots "science+ieee"
when available, hand-configured serif fallback otherwise), the validated
Okabe-Ito palette, the vector-PDF/300-dpi-PNG save path and the bold panel
letters used by every figure in experiments/plot_paper.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Colourblind-safe Okabe-Ito palette (fixed hue order, validated against the
# dataviz six checks; blue #0072B2 is the primary categorical accent).
PAL = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#8C8C8C",
    "black": "#000000",
    "dark": "#333333",
    "light": "#DDDDDD",
}

# IEEE double-column / single-column print widths in inches.
WIDE = 7.16
NARROW = 3.5

GRID = Path("experiments/runs/batch_20260822T132022Z_realdata_grid")
PERCEPTION = Path("experiments/runs/_legacy_aggregate/perception_benchmark.json")
CALIB = Path("data/real_collect/calib_000809.jsonl")
OUT = Path("figures")


def setup_style() -> None:
    """Apply IEEE publication rcParams; SciencePlots is an optional enhancer."""
    try:
        import scienceplots  # noqa: F401  registers the 'science'/'ieee' styles
        plt.style.use(["science", "ieee", "no-latex"])
    except Exception:
        pass
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "xtick.top": False,
        "ytick.right": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linewidth": 0.5,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Deterministic output: override the SciencePlots ieee style that sets
        # figure.dpi=600 and savefig.bbox=tight (the latter expands the canvas
        # when tight_layout cannot fit and crops it otherwise).
        "figure.dpi": 100,
        "savefig.bbox": None,
        "figure.autolayout": False,
    })


def save(fig, name: str) -> None:
    """Layout via tight_layout, then write vector PDF and 300 dpi PNG."""
    try:
        fig.tight_layout(pad=0.5)
    except Exception:
        pass  # schematic figures with axis-off skip tight_layout
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"[plot] {name}.pdf / {name}.png")


def panel(ax, letter: str) -> None:
    """Bold panel letter inside the axes top-left (Nature/IEEE convention)."""
    ax.text(0.03, 0.965, f"({letter})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left")


def bars(ax, labels, means, stds, colors, ylabel, xlabel=None, ylim=None,
         xrotation=0):
    """Thin categorical bars with colour-matched +-SEM caps and a fixed x-range.

    The error bars reuse the bar colour so their lower segment (which runs
    through the bar fill) is invisible; only the upper segment shows, which
    reads as clean and centred. SEM (std/sqrt(n)) is passed in so the whiskers
    stay compact instead of the huge run-to-run std. The x-range is fixed so
    bars sit at identical horizontal positions across every panel.
    """
    x = list(range(len(labels)))
    if isinstance(colors, str):
        colors = [colors] * len(labels)
    ax.bar(x, means, color=colors, width=0.62, edgecolor=PAL["dark"],
           linewidth=0.5, zorder=2)
    # Per-bar error bars in the bar colour: the lower segment blends into the
    # bar fill, leaving only a clean centred whisker above the bar top.
    for xi, m, s, c in zip(x, means, stds, colors):
        ax.errorbar([xi], [m], yerr=[s], fmt="none", ecolor=c, elinewidth=0.7,
                    capsize=2.2, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=xrotation, ha="right" if xrotation else "center")
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(-0.6, len(labels) - 0.2)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows() -> list[dict]:
    """Per-run summary rows from the realdata grid (2100 runs)."""
    lines = (GRID / "realdata_summary.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]

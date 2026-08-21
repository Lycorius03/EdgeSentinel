# calibration.distribution_plotter - Histogram + percentile-mark visualisation for EdgeSentinel calibration statistics (created 2026-07-21, last modified 2026-07-21)
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless environments
import matplotlib.pyplot as plt
import numpy as np

from udcat.calibration.stats_collector import StatsCollector


class DistributionPlotter:
    # Renders histograms of the four calibration statistics, annotating each with its calibrated threshold line; all plots saved as PNG files into save_dir.

    def __init__(self, stats_collector: StatsCollector, save_dir: str) -> None:
        # Args: stats_collector=Populated StatsCollector instance, save_dir=Directory where PNG plots are written.
        self.stats = stats_collector
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    # Per-statistic plot methods
    def plot_delta_cx_distribution(self, percentile: float = 99.5) -> str:
        # Histogram of |Δcx| with J_max threshold line.
        values = self.stats.delta_cx_values
        threshold = self.stats.get_J_max(percentile)
        path = os.path.join(self.save_dir, "delta_cx_distribution.png")
        self._plot_histogram(
            values, r"$|\Delta cx|$ (pixels)", "J_max",
            threshold, percentile, path, log_scale=False,
        )
        return path

    def plot_area_change_distribution(self, percentile: float = 99.5) -> str:
        # Histogram of area-change rate with p99.5 threshold line.
        values = self.stats.area_change_rates
        threshold = self.stats.get_area_change_max(percentile)
        path = os.path.join(self.save_dir, "area_change_distribution.png")
        self._plot_histogram(
            values, r"$|A_t / A_{t-1} - 1|$", "area_change_rate_max",
            threshold, percentile, path, log_scale=True,
        )
        return path

    def plot_reacq_error_distribution(self, percentile: float = 95.0) -> str:
        # Histogram of reacquisition L2 error with ε_reacq threshold line.
        values = self.stats.reacq_errors
        threshold = self.stats.get_eps_reacq(percentile)
        path = os.path.join(self.save_dir, "reacq_error_distribution.png")
        self._plot_histogram(
            values, "Reacquisition error (pixels)", r"$\epsilon_{reacq}$",
            threshold, percentile, path, log_scale=False,
        )
        return path

    def plot_lost_duration_distribution(self) -> str:
        # Histogram of lost durations with W_max candidate line.
        values = [float(d) for d in self.stats.lost_durations]
        candidate = float(self.stats.get_W_max_candidate())
        path = os.path.join(self.save_dir, "lost_duration_distribution.png")
        self._plot_histogram(
            values, "Lost duration (frames)", "W_max",
            candidate, 95.0, path, log_scale=False,
        )
        return path

    def plot_all(self) -> list[str]:
        # Generate all four distribution plots and return their file paths.
        return [
            self.plot_delta_cx_distribution(),
            self.plot_area_change_distribution(),
            self.plot_reacq_error_distribution(),
            self.plot_lost_duration_distribution(),
        ]

    # Internal helpers
    @staticmethod
    def _plot_histogram(
        values: list[float],
        xlabel: str,
        param_name: str,
        threshold: float,
        percentile: float,
        path: str,
        log_scale: bool = False,
    ) -> None:
        # Generic histogram with a labelled vertical threshold marker; produces an empty-chart placeholder when values is empty.
        if not values:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=14)
            ax.set_title(f"{param_name} distribution (empty)")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            return

        arr = np.asarray(values, dtype=np.float64)
        # Rule-of-thumb bin count
        n_bins = max(20, min(100, int(np.sqrt(len(arr)) * 2)))

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(arr, bins=n_bins, color="steelblue", edgecolor="white",
                alpha=0.85)

        if log_scale:
            ax.set_yscale("log")

        ax.axvline(threshold, color="crimson", linestyle="--", linewidth=2,
                   label=f"{param_name} = {threshold:.2f}  (p{percentile})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.set_title(f"{param_name} distribution  (n={len(arr):,})")
        ax.legend(loc="upper right")

        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

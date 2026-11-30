"""Figures for the SGD baseline and the initial-LR sweep.

Usage:
    python visualization.py --out ../milestones/milestone1/figures

Reads results/baseline/ and results/lr_sweep/ (see train_baseline.py).
"""

import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASELINE_DIR = os.path.join("results", "baseline")
SWEEP_DIR = os.path.join("results", "lr_sweep")

# Single series: categorical slot 1. LR sweep is ordinal, so one blue hue light -> dark.
SERIES = "#2a78d6"
LR_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

PANELS = [("acc", "Training accuracy"), ("nc1", r"NC1: $\mathrm{Tr}(\Sigma_W\Sigma_B^\dagger)/C$"),
          ("nc2", "NC2: distance to simplex ETF"), ("nc3", "NC3: self-duality distance"),
          ("nc4", "NC4: NCC disagreement"), ("feature_norm", r"Mean feature norm $\|h\|$")]


def read_csv(path):
    """Read a run CSV into a list of dicts with numeric fields as floats (no TensorFlow import)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k: (v if k == "schedule" else float(v) if v != "" else float("nan")) for k, v in r.items()}
            for r in rows]


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK, "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
        "savefig.bbox": "tight", "savefig.dpi": 300,
    })


def stack(runs, key):
    """(n_runs, n_epochs) array of one column across runs of equal length."""
    return np.array([[r[key] for r in run] for run in runs])


def mark_lr_drops(ax, epochs):
    for e in (epochs // 3, 2 * epochs // 3):
        ax.axvline(e, color=INK_MUTED, linewidth=0.6, linestyle=":")


def plot_baseline(out):
    runs = [read_csv(p) for p in sorted(glob.glob(os.path.join(BASELINE_DIR, "seed*.csv")))]
    epochs = np.array([r["epoch"] for r in runs[0]])
    T = int(epochs[-1])
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 3.4), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, PANELS):
        vals = stack(runs, key)
        mean, std = vals.mean(0), vals.std(0)
        ax.fill_between(epochs, mean - std, mean + std, color=SERIES, alpha=0.25, linewidth=0)
        ax.plot(epochs, mean, color=SERIES)
        mark_lr_drops(ax, T)
        ax.set_title(title, color=INK)
        ax.set_xlim(0, T)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.savefig(os.path.join(out, "baseline_curves.pdf"))
    plt.close(fig)


def sweep_runs():
    """{lr: [run rows, ...]} for every LR in the sweep, sorted by LR."""
    by_lr = {}
    for p in glob.glob(os.path.join(SWEEP_DIR, "lr*_seed*.csv")):
        lr = float(os.path.basename(p).split("_")[0][2:])
        by_lr.setdefault(lr, []).append(read_csv(p))
    return dict(sorted(by_lr.items()))


def plot_sweep(out, zoom=400):
    by_lr = sweep_runs()
    T = int(next(iter(by_lr.values()))[0][-1]["epoch"])
    keys = [("acc", "Training accuracy"), ("nc1", "NC1"), ("nc3", "NC3")]
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.9), constrained_layout=True)
    for ax, (key, title) in zip(axes, keys):
        for color, (lr, runs) in zip(LR_RAMP, by_lr.items()):
            epochs = np.array([r["epoch"] for r in runs[0]])
            vals = stack(runs, key)
            # Median across seeds: robust to the transient NC1 spikes at lr = 0.3.
            ax.plot(epochs, np.median(vals, axis=0), color=color, label=f"{lr:g}")
        mark_lr_drops(ax, T)
        ax.set_xlim(0, zoom)
        ax.set_title(title, color=INK)
        ax.set_xlabel("Epoch")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Initial LR", frameon=False, loc="outside right center", title_fontsize=7)
    fig.savefig(os.path.join(out, "lr_sweep_curves.pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()
    plot_baseline(args.out)
    plot_sweep(args.out)
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()

"""Learning curves (mean +- std over seeds) from runs/<algo>/<run>/progress.csv.

python -m rl.analysis.curves --groups "PPO=runs/ppo/final_s*" "SAC=runs/sac/final_s*" --tag eval/success_rate --out fig.pdf
"""
import argparse
import csv
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#2c6fbb", "#c0392b", "#27ae60", "#8e44ad", "#e67e22", "#7f8c8d"]


def load(run, tag):
    steps, values = [], []
    with open(f"{run}/progress.csv") as f:
        for row in csv.DictReader(f):
            if row["tag"] == tag:
                steps.append(int(row["step"]))
                values.append(float(row["value"]))
    return np.array(steps), np.array(values)


def curve(runs, tag, grid):
    ys = []
    for run in runs:
        s, v = load(run, tag)
        if len(s):
            ys.append(np.interp(grid, s, v, left=np.nan, right=np.nan))
    return np.array(ys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", required=True, help="LABEL=glob")
    p.add_argument("--tag", default="eval/success_rate")
    p.add_argument("--xlabel", default="environment steps")
    p.add_argument("--ylabel", default="success rate")
    p.add_argument("--logx", action="store_true")
    p.add_argument("--out", default="curves.pdf")
    p.add_argument("--width", type=float, default=3.4)
    p.add_argument("--height", type=float, default=2.2)
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(args.width, args.height))
    for k, group in enumerate(args.groups):
        label, pattern = group.split("=", 1)
        runs = sorted(glob.glob(pattern))
        max_step = max(load(r, args.tag)[0].max() for r in runs)
        grid = np.linspace(0, max_step, 200)
        ys = curve(runs, args.tag, grid)
        mean, std = np.nanmean(ys, 0), np.nanstd(ys, 0)
        ax.plot(grid, mean, color=COLORS[k], lw=1.4, label=f"{label} (n={len(ys)})")
        ax.fill_between(grid, mean - std, mean + std, color=COLORS[k], alpha=0.2, lw=0)
    if args.logx:
        ax.set_xscale("log")
    ax.set_xlabel(args.xlabel, fontsize=8)
    ax.set_ylabel(args.ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()

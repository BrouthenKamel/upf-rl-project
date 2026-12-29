"""Validation success on `defender` for every seed: from scratch vs warm-started from keeper (defender_seeds.sh).
One line per seed (not mean +- std), because from scratch the seeds disagree too much for a mean to be useful.

python experiments/plot_defender_seeds.py --out experiments/figs/defender_seeds.png
"""
import argparse
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rl.analysis.curves import COLORS, load

SCRIPTED = 0.283  # scripted corner-shooter on defender, from the report (Table 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="experiments/figs/defender_seeds.png")
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(5, 3))
    for k, (label, pattern) in enumerate([("from scratch", "runs/sac/eq_scratch_s*"),
                                          ("warm-start from keeper", "runs/sac/eq_warm_s*")]):
        for i, run in enumerate(sorted(glob.glob(pattern))):
            steps, values = load(run, "eval/success_rate")
            ax.plot(steps, values, color=COLORS[k], lw=1.2, alpha=0.85, label=label if i == 0 else None)
            ax.annotate(f"s{run[-1]}", (steps[-1], values[-1]), fontsize=7, color=COLORS[k],
                        xytext=(3, 0), textcoords="offset points", va="center")
    ax.axhline(SCRIPTED, color="gray", ls="--", lw=1, label="scripted striker")
    ax.set_xlabel("environment steps", fontsize=8)
    ax.set_ylabel("validation success rate", fontsize=8)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()

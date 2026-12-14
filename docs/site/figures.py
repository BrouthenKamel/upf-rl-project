"""Slide-only plots from the published runs (docs/logs/teams/*/progress.csv), written as SVG to docs/site/figs/.

    python docs/site/figures.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/site"))
from style import BLUE, INK2, ORANGE, mpl  # noqa: E402

FIGS = ROOT / "docs/site/figs"
RUNS = {"motor_500m": ("motor control", ORANGE), "macro_500m": ("macro-actions", BLUE)}
mpl()


def series(run, tag, k=31):
    p = pd.read_csv(ROOT / f"docs/logs/teams/{run}/progress.csv")
    s = p[p.tag == tag].sort_values("step")
    y = s.value.to_numpy(float)
    if len(y) > k:
        y = np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    return s.step.to_numpy() / 1e6, y


PANELS = [  # (tag, title, note)
    ("main/approx_kl", "approximate KL per update", "below 0.01: small policy updates"),
    ("main/clipfrac", "clipped fraction", "share of samples clipped by PPO"),
    ("main/value", "value loss", "stable after the first updates"),
    ("main/action_std", "action standard deviation σ", "decays to the minimum e⁻¹·⁶ ≈ 0.2"),
    ("main/choice_entropy", "entropy of the football choice (nats)", "macro-actions only: decreases gradually"),
    ("main/score_vs_snapshot", "score against past versions", "above 0.5: the policy keeps improving"),
]


def fig_diagnostics():
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.4))  # shown 1040 px wide
    for ax, (tag, title, note) in zip(axes.flat, PANELS):
        for run, (label, color) in RUNS.items():
            x, y = series(run, tag)
            if len(x):
                ax.plot(x, y, color=color, label=label)
        ax.set_title(title, loc="left")
        ax.text(0.0, -0.34, note, transform=ax.transAxes, fontsize=11, color=INK2)
        if tag == "main/score_vs_snapshot":
            ax.axhline(0.5, color=INK2, lw=1, ls="--")
        ax.set_xticks([0, 250, 500])
        ax.set_xticklabels(["0", "250M", "500M"])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07), fontsize=11)
    fig.tight_layout(h_pad=2.4, w_pad=1.6)
    fig.savefig(FIGS / "fig_diagnostics.svg")
    plt.close(fig)
    print("wrote fig_diagnostics.svg")


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    fig_diagnostics()

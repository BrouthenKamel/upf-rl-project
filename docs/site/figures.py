"""Slide-only plots from the published runs (docs/logs/teams/*/progress.csv), written as SVG to docs/site/figs/.

    python docs/site/figures.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "docs/site/figs"
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
RUNS = {"motor_500m": ("motor control", ORANGE), "macro_500m": ("macro-actions", BLUE)}
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 12, "axes.titlesize": 13, "axes.edgecolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "lines.linewidth": 2, "legend.frameon": False, "svg.fonttype": "none", "savefig.bbox": "tight",
})


def series(run, tag, k=31):
    p = pd.read_csv(ROOT / f"docs/logs/teams/{run}/progress.csv")
    s = p[p.tag == tag].sort_values("step")
    y = s.value.to_numpy(float)
    if len(y) > k:
        y = np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    return s.step.to_numpy() / 1e6, y


PANELS = [  # (tag, title, note)
    ("main/approx_kl", "policy change per update (KL)", "below 0.01: each update stays close to the last policy"),
    ("main/clipfrac", "clipped fraction", "share of samples the PPO clip touches"),
    ("main/value", "value loss", "the critic keeps up"),
    ("main/action_std", "action noise σ", "exploration narrows to its floor, e⁻¹·⁶ ≈ 0.2"),
    ("main/choice_entropy", "entropy of the football choice (nats)", "macro only: narrows slowly as choices firm up"),
    ("main/score_vs_snapshot", "score against its past versions", "above 0.5: it keeps beating its past"),
]


def fig_diagnostics():
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for ax, (tag, title, note) in zip(axes.flat, PANELS):
        for run, (label, color) in RUNS.items():
            x, y = series(run, tag)
            if len(x):
                ax.plot(x, y, color=color, label=label)
        ax.set_title(title, loc="left")
        ax.text(0.0, -0.22, note, transform=ax.transAxes, fontsize=10.5, color=INK2)
        if tag == "main/score_vs_snapshot":
            ax.axhline(0.5, color=INK2, lw=1, ls="--")
        ax.set_xticks([0, 250, 500])
        ax.set_xticklabels(["0", "250M", "500M steps"])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05), fontsize=13)
    fig.tight_layout(h_pad=2.4)
    fig.savefig(FIGS / "fig_diagnostics.svg")
    plt.close(fig)
    print("wrote fig_diagnostics.svg")


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    fig_diagnostics()

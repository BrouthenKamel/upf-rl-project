"""Slide-only training diagnostic plots from docs/logs/teams/*/progress.csv, written as SVG to docs/site/figs/.

    python docs/site/figures.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/site"))
from style import BLUE, GREEN, INK, INK2, ORANGE, mpl  # noqa: E402

FIGS = ROOT / "docs/site/figs"
RUNS = {"motor_500m": ("motor control", ORANGE), "macro_500m": ("macro-actions", BLUE)}
mpl()

_CACHE = {}


def load_run(run):
    if run not in _CACHE:
        by_tag = defaultdict(list)
        with open(ROOT / f"docs/logs/teams/{run}/progress.csv") as f:
            for r in csv.DictReader(f):
                by_tag[r["tag"]].append((int(r["step"]), float(r["value"])))
        for vals in by_tag.values():
            vals.sort()
        _CACHE[run] = by_tag
    return _CACHE[run]


def series(run, tag, k=31):
    pts = load_run(run).get(tag, [])
    if not pts:
        return np.array([]), np.array([])
    x = np.array([s for s, _ in pts], float) / 1e6
    y = np.array([v for _, v in pts], float)
    if k > 1 and len(y) > k:
        y = np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    return x, y


def style_ax(ax, title, insight, insight_color=INK):
    ax.set_title(title, loc="left", fontsize=13, fontweight="semibold", color=INK, pad=8)
    ax.set_xticks([0, 250, 500])
    ax.set_xticklabels(["0", "250M", "500M"])
    ax.set_xlim(-10, 515)
    ax.text(0.0, -0.34, insight, transform=ax.transAxes, fontsize=10.2, fontweight="medium", color=insight_color)


def fig_diagnostics():
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 5.7))

    # Row 1: RL Optimization Health (Scientific)
    ax = axes[0, 0]
    for run, (label, color) in RUNS.items():
        x, y = series(run, "main/policy", k=41)
        ax.plot(x, y, color=color, lw=2.0, label=label)
    ax.axhline(0, color=INK2, lw=0.8, ls=":")
    style_ax(ax, "PPO policy loss", "Bounded surrogate updates over 500M")

    ax = axes[0, 1]
    for run, (label, color) in RUNS.items():
        x, y = series(run, "main/value", k=21)
        ax.plot(x, y, color=color, lw=2.0)
    ax.set_ylim(0, 0.25)
    style_ax(ax, "Critic value loss", "Drops fast early, then tracks league")

    ax = axes[0, 2]
    for run, (label, color) in RUNS.items():
        x, y = series(run, "main/approx_kl", k=31)
        ax.plot(x, y, color=color, lw=2.0)
    ax.axhline(0.01, color=GREEN, lw=1.0, ls="--", alpha=0.8)
    ax.text(495, 0.0102, "0.01 trust bound", ha="right", va="bottom", fontsize=9.5, color=GREEN, fontweight="semibold")
    ax.set_ylim(0.002, 0.0115)
    style_ax(ax, "Approximate KL per update", "Under 0.01: stable trust-region steps", GREEN)

    # Row 2: Football Behaviour & Self-Play Progress (Domain)
    ax = axes[1, 0]
    for run, (label, color) in RUNS.items():
        x, y = series(run, "main/score_vs_scripted", k=15)
        ax.plot(x, y, color=color, lw=2.0)
    ax.axhline(0.5, color=INK2, lw=0.9, ls="--")
    ax.axvline(260, color=INK2, lw=0.9, ls=":", alpha=0.7)
    ax.set_ylim(0, 1.02)
    style_ax(ax, "Score vs. scripted teams", "Macro plateaus ~0.6; motor overtakes")

    ax = axes[1, 1]
    for run, (_, color) in RUNS.items():
        x_f, y_f = series(run, "eval/possession_goals_for", k=1)
        x_a, y_a = series(run, "eval/possession_goals_against", k=1)
        ax.plot(x_f, y_f, color=color, lw=2.2, ls="-", marker="o", ms=3.0)
        ax.plot(x_a, y_a, color=color, lw=1.6, ls="--", alpha=0.75)
    ax.set_ylim(0, 5.4)
    ax.legend(handles=[
        Line2D([0], [0], color=INK, lw=2.0, ls="-", label="scored"),
        Line2D([0], [0], color=INK, lw=1.5, ls="--", alpha=0.75, label="conceded"),
    ], loc="upper right", ncol=2, fontsize=9.2, handlelength=1.4, columnspacing=0.9, frameon=False)
    style_ax(ax, "Goals / 5-min game (vs. possession)", "Motor fixes defense first, then attacks")

    ax = axes[1, 2]
    for run, (_, color) in RUNS.items():
        x, y = series(run, "main/score_vs_snapshot", k=21)
        ax.plot(x, y, color=color, lw=2.0)
    ax.axhline(0.5, color=INK2, lw=0.9, ls="--")
    ax.set_ylim(0.47, 0.82)
    style_ax(ax, "Score vs. past snapshots", "Above 0.5: steady gain, no forgetting", GREEN)

    # Row labels on left margin
    fig.text(0.012, 0.72, "RL optimization", rotation=90, va="center", ha="center",
             fontsize=11.5, fontweight="semibold", color=INK2)
    fig.text(0.012, 0.25, "Football progress", rotation=90, va="center", ha="center",
             fontsize=11.5, fontweight="semibold", color=INK2)

    handles = [
        Line2D([0], [0], color=ORANGE, lw=2.4, label="motor control (500M)"),
        Line2D([0], [0], color=BLUE, lw=2.4, label="macro-actions (500M)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 0.99), fontsize=11.5, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.87, bottom=0.11, wspace=0.28, hspace=0.62)
    fig.savefig(FIGS / "fig_diagnostics.svg", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote fig_diagnostics.svg")


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    fig_diagnostics()

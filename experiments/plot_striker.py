"""Figures of Part A of the slides (docs/site): the single-agent baselines and the striker experiments, from the result
tables in docs/logs/evals (same style as docs/paper/figures.py). "% goals" = share of held-out episodes in which the
striker scores.

python experiments/plot_striker.py   ->  docs/site/figs/a_*.svg
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EVALS, FIGS = Path("docs/logs/evals"), Path("docs/site/figs")
STRIKER = EVALS / "striker"
INK, INK2 = "#191919", "#666666"
BASE, OURS = "#257DE0", "#1E7A2E"  # the baseline in the slides' blue, our fix in their pitch green
# defenders as named in the tables written by experiments/cross_eval.py
DEFENDERS = {"programado": "scripted", "quieto": "standing", "aleatorio": "random"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def percent_axis(ax):
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("% goals")


def seed_dots(ax, x, rates, color, size=22):
    """One dot per seed; seeds with equal rates side by side."""
    jitter = 0.09 * (np.argsort(np.argsort(rates)) - (len(rates) - 1) / 2)
    ax.scatter(x + jitter, rates, s=size, color=color, zorder=3, edgecolor="white", linewidth=0.8)


def base():
    """The first report: keeper task per algorithm (final checkpoints, 500 episodes) and defender task, from scratch
    vs warm-started from the keeper policy (300 episodes)."""
    keeper = pd.concat([pd.read_csv(EVALS / f) for f in
                        ["final_eval_sacppo_final.csv", "final_eval_ddpg_final_012.csv", "final_eval_ddpg_final_34.csv"]])
    sac, ppo = pd.read_csv(EVALS / "defender_eval_final_sac.csv"), pd.read_csv(EVALS / "defender_eval_final_ppo.csv")
    other = pd.read_csv(EVALS / "defender_eval_best_other.csv").set_index("run")
    defender = {"SAC": (100 * other.loc["runs/sac/def_s0", "success_rate"], 100 * sac.success_rate.to_numpy()),
                "PPO": (100 * ppo.set_index("run").loc["runs/ppo/def_s0_cont", "success_rate"],
                        100 * ppo.set_index("run").loc[["runs/ppo/tr_s0"], "success_rate"].to_numpy())}
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.2, 2.0), gridspec_kw={"wspace": 0.35})
    for x, algo in enumerate(["sac", "ppo", "ddpg"]):
        rates = 100 * keeper[keeper.algo == algo].success_rate.to_numpy()
        a.bar(x, rates.mean(), width=0.55, color=OURS, alpha=0.25, edgecolor="none")
        seed_dots(a, x, rates, OURS)
        a.text(x, 104, f"{rates.mean():.0f}%", ha="center", fontsize=7, color=INK)
    a.axhline(49.6, color=INK2, linestyle=":", linewidth=0.8)
    a.text(2.45, 52, "scripted striker", ha="right", fontsize=6, color=INK2)
    a.set_xticks(range(3), ["SAC", "PPO", "DDPG"])
    a.set_title("keeper task", pad=12)
    percent_axis(a)
    a.grid(axis="x", visible=False)
    w = 0.36
    for x, (algo, (scratch, warm)) in enumerate(defender.items()):
        b.bar(x - w / 2 - 0.02, scratch, w, color=BASE, label="from scratch" if x == 0 else None)
        b.bar(x + w / 2 + 0.02, warm.mean(), w, color=OURS, label="warm start" if x == 0 else None)
        seed_dots(b, x + w / 2 + 0.02, warm, "white", size=9)
        b.text(x + w / 2 + 0.02, warm.max() + 3, f"{warm.mean():.0f}", ha="center", fontsize=7, color=INK)
        b.text(x - w / 2 - 0.02, scratch + 3, f"{scratch:.0f}", ha="center", fontsize=7, color=INK)
    b.axhline(28.3, color=INK2, linestyle=":", linewidth=0.8)
    b.text(1.45, 33, "scripted striker", ha="right", fontsize=6, color=INK2)
    b.set_xticks(range(2), list(defender))
    b.set_title("defender task", pad=12)
    percent_axis(b)
    b.grid(axis="x", visible=False)
    b.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1)
    fig.savefig(FIGS / "a_base.svg")


def seeds():
    """Each seed as a dot, the mean as a bar: steps on keeper first, then on defender."""
    groups = [("0 + 1.5M\n(scratch)", "defender_seeds_eval", "eq_scratch"), ("0.5M + 1M", "eq_stage_eval", "eq_stage"),
              ("1M + 1M", "eq_stage1m_eval", "eq_stage1m"), ("3M + 1.5M\n(warm start)", "defender_seeds_eval", "eq_warm")]
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    for x, (label, table, prefix) in enumerate(groups):
        df = pd.read_csv(STRIKER / f"{table}.csv")
        rates = 100 * df[df.run.str.contains(f"/{prefix}_s")].success_rate.to_numpy()
        ax.bar(x, rates.mean(), width=0.55, color=OURS, alpha=0.25, edgecolor="none")
        seed_dots(ax, x, rates, OURS)
        ax.text(x, rates.max() + 5, f"{rates.mean():.0f} ± {rates.std():.0f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlabel("steps on keeper task first + steps on defender task", labelpad=4)
    percent_axis(ax)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGS / "a_seeds.svg")


def speed():
    """Scoring rate vs the scripted defender's speed: trained at the normal speed vs at random speeds."""
    df = pd.read_csv(STRIKER / "speed_sweep.csv")
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    for label, color in [("warm start", BASE), ("random speeds", OURS)]:
        d = df[df.striker == label]
        ax.plot(d.speed, 100 * d.success_rate, color=color, marker="o", markersize=4, markeredgecolor="white")
        ax.text(0.5, 99 if label == "random speeds" else 70, label, color=INK, fontsize=7, ha="center")
    ax.axvline(0.85, color=INK2, linestyle=":", linewidth=0.8)
    ax.text(0.84, 4, "normal\nspeed", ha="right", fontsize=6, color=INK2)
    ax.set_xlabel("scripted defender's speed (0 = does not move)")
    ax.set_xticks([0, 0.25, 0.5, 0.85])
    percent_axis(ax)
    ax.set_ylim(0, 107)  # room for the label above the top line
    fig.savefig(FIGS / "a_speed.svg")


def selfplay():
    """Self-play matrix: % goals of each striker (rows) against each defender (columns)."""
    df = pd.read_csv(STRIKER / "spm5_eval.csv").set_index("striker")
    cols = {**DEFENDERS, "D1": "D1", "D2": "D2", "D3": "D3"}
    m = 100 * df[list(cols)].to_numpy()
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.imshow(m, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#FFFFFF", OURS]),
              vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if m[i, j] > 55 else INK)
    ax.set_xticks(range(len(cols)), cols.values(), fontsize=6.5)
    ax.set_yticks(range(len(df)), list(df.index))
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(2.5, color="white", linewidth=3)  # scripted / learned defenders
    ax.set_xlabel("defender (D1–D3: learned in self-play rounds 1–3)", labelpad=4)
    ax.set_ylabel("striker")
    fig.savefig(FIGS / "a_selfplay.svg")


def noise():
    """Same recipe (from S2, scripted defender only), with and without noise on what the striker sees of the
    defender. Never trained against a learned defender. Noise: 3 seeds (dots), no noise: 1 seed."""
    df = pd.read_csv(STRIKER / "noiseonly_eval.csv").set_index("striker")
    cols = {"programado": "scripted", "quieto": "standing", "D1": "D1", "D2": "D2", "D3": "D3"}
    without = 100 * df.loc["nonoise", list(cols)].to_numpy()
    seeds = 100 * df.loc[["noiseonly", "noiseonly_s1", "noiseonly_s2"], list(cols)].to_numpy()
    x, w = np.arange(len(cols)), 0.36
    fig, ax = plt.subplots(figsize=(3.6, 2.0))
    ax.bar(x - w / 2 - 0.02, without, w, color=BASE, label="without noise (1 seed)")
    ax.bar(x + w / 2 + 0.02, seeds.mean(0), w, color=OURS, label="with noise (3 seeds)")
    for k in range(seeds.shape[0]):
        ax.scatter(x + w / 2 + 0.02, seeds[k], s=9, color="white", edgecolor=INK, linewidth=0.6, zorder=3)
    for j in [list(cols).index("D1"), list(cols).index("D2")]:
        ax.text(j - w / 2 - 0.02, without[j] + 3, f"{without[j]:.0f}", ha="center", fontsize=7, color=INK)
    j = list(cols).index("D2")
    ax.text(j + w / 2 + 0.02, seeds[:, j].max() + 3, f"{seeds[:, j].mean():.0f}", ha="center", fontsize=7,
            color=INK, fontweight="bold")
    ax.set_xticks(x, cols.values())
    ax.axvline(1.5, color=INK2, linewidth=0.5, linestyle=":")
    percent_axis(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, handlelength=1, columnspacing=1.2)
    fig.savefig(FIGS / "a_noise.svg")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    for make in (base, seeds, speed, selfplay, noise):
        make()

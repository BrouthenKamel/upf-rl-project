"""Figures of Part A of the slides (docs/site): the single-agent baselines and the striker experiments, from the result
tables in docs/logs/evals, in the slides' style (docs/site/style.py: width in inches = width on the slide in px / 100).
"% goals" = share of held-out episodes in which the striker scores.

python experiments/plot_striker.py   ->  docs/site/figs/a_*.svg
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "site"))
import style  # noqa: E402

EVALS, FIGS = Path("docs/logs/evals"), Path("docs/site/figs")
STRIKER = EVALS / "striker"
INK, INK2 = style.INK, style.INK2
BASE, OURS = style.BLUE, style.GREEN  # the baseline in blue, our fix in the slides' accent green
# defenders as named in the tables written by experiments/cross_eval.py
DEFENDERS = {"programado": "scripted", "quieto": "standing", "aleatorio": "random"}
style.mpl()
plt.rcParams.update({"axes.axisbelow": True})


def percent_axis(ax):
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("% goals")


def seed_dots(ax, x, rates, color, size=46, edge="white"):
    """One dot per seed; seeds with equal rates side by side."""
    jitter = 0.09 * (np.argsort(np.argsort(rates)) - (len(rates) - 1) / 2)
    ax.scatter(x + jitter, rates, s=size, color=color, zorder=3, edgecolor=edge, linewidth=1)


def scripted_line(ax, y, x_text, label="scripted striker"):
    ax.axhline(y, color=INK2, linestyle=":", linewidth=1.2)
    ax.text(x_text, y + 2.5, label, ha="right", fontsize=11, color=INK2)


def base():
    """The first report: keeper task per algorithm (final checkpoints, 500 episodes) and defender task, from scratch
    vs warm-started from the keeper policy (300 episodes)."""
    keeper = pd.concat([pd.read_csv(EVALS / f) for f in
                        ["final_eval_sacppo_final.csv", "final_eval_ddpg_final_012.csv", "final_eval_ddpg_final_34.csv"]])
    sac, ppo = pd.read_csv(EVALS / "defender_eval_final_sac.csv"), pd.read_csv(EVALS / "defender_eval_final_ppo.csv")
    other = pd.read_csv(EVALS / "defender_eval_best_other.csv").set_index("run")
    ppo = ppo.set_index("run")
    defender = {"SAC": (100 * other.loc["runs/sac/def_s0", "success_rate"], 100 * sac.success_rate.to_numpy()),
                "PPO": (100 * ppo.loc["runs/ppo/def_s0_cont", "success_rate"],
                        100 * ppo.loc[["runs/ppo/tr_s0"], "success_rate"].to_numpy())}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"wspace": 0.3})
    for x, algo in enumerate(["sac", "ppo", "ddpg"]):
        rates = 100 * keeper[keeper.algo == algo].success_rate.to_numpy()
        a.bar(x, rates.mean(), width=0.55, color=OURS, alpha=0.22)
        seed_dots(a, x, rates, OURS)
        a.text(x, 104, f"{rates.mean():.0f}%", ha="center", fontsize=13, fontweight="semibold", color=INK)
    scripted_line(a, 49.6, 2.45)
    a.set_xticks(range(3), ["SAC", "PPO", "DDPG"])
    a.set_title("keeper task: keeper only", pad=30)
    percent_axis(a)
    a.grid(axis="x", visible=False)
    w = 0.36
    for x, (algo, (scratch, warm)) in enumerate(defender.items()):
        b.bar(x - w / 2 - 0.02, scratch, w, color=BASE, label="from scratch" if x == 0 else None)
        b.bar(x + w / 2 + 0.02, warm.mean(), w, color=OURS, label="warm start" if x == 0 else None)
        seed_dots(b, x + w / 2 + 0.02, warm, "white", size=22, edge=OURS)
        b.text(x + w / 2 + 0.02, warm.max() + 3, f"{warm.mean():.0f}", ha="center", fontsize=13,
               fontweight="semibold", color=INK)
        b.text(x - w / 2 - 0.02, scratch + 3, f"{scratch:.0f}", ha="center", fontsize=13, color=INK)
    scripted_line(b, 28.3, 2.15)
    b.set_xlim(-0.6, 2.2)  # room for the label right of the bars
    b.set_xticks(range(2), list(defender))
    b.set_title("defender task: keeper + defender", pad=30)
    percent_axis(b)
    b.grid(axis="x", visible=False)
    b.legend(loc="upper right", handlelength=1)
    fig.savefig(FIGS / "a_base.svg")


def seeds():
    """Each seed as a dot, the mean as a bar: steps on keeper first, then on defender."""
    groups = [("0 + 1.5M\n(scratch)", "defender_seeds_eval", "eq_scratch"), ("0.5M + 1M", "eq_stage_eval", "eq_stage"),
              ("1M + 1M", "eq_stage1m_eval", "eq_stage1m"), ("3M + 1.5M\n(warm start)", "defender_seeds_eval", "eq_warm")]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for x, (label, table, prefix) in enumerate(groups):
        df = pd.read_csv(STRIKER / f"{table}.csv")
        rates = 100 * df[df.run.str.contains(f"/{prefix}_s")].success_rate.to_numpy()
        color = OURS if prefix == "eq_warm" else BASE
        ax.bar(x, rates.mean(), width=0.55, color=color, alpha=0.22)
        seed_dots(ax, x, rates, color)
        ax.text(x, rates.max() + 5, f"{rates.mean():.0f} ± {rates.std():.0f}", ha="center", fontsize=13, color=INK)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlabel("steps on the keeper task first + steps on the defender task", labelpad=8)
    percent_axis(ax)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGS / "a_seeds.svg")


def speed():
    """Scoring rate vs the scripted defender's speed: trained at the normal speed vs at random speeds."""
    df = pd.read_csv(STRIKER / "speed_sweep.csv")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for label, color, y in [("warm start", BASE, 68), ("random speeds", OURS, 100)]:
        d = df[df.striker == label]
        ax.plot(d.speed, 100 * d.success_rate, color=color, marker="o", markersize=7, markeredgecolor="white",
                linewidth=2.5)
        ax.text(0.5, y, label, color=color, fontsize=13, fontweight="semibold", ha="center")
    ax.axvline(0.85, color=INK2, linestyle=":", linewidth=1.2)
    ax.text(0.83, 4, "normal\nspeed", ha="right", fontsize=11, color=INK2)
    ax.set_xlabel("scripted defender's speed (0 = does not move)")
    ax.set_xticks([0, 0.25, 0.5, 0.85])
    percent_axis(ax)
    ax.set_ylim(0, 108)  # room for the label above the top line
    fig.savefig(FIGS / "a_speed.svg")


def selfplay():
    """Self-play matrix: % goals of each striker (rows) against each defender (columns)."""
    df = pd.read_csv(STRIKER / "spm5_eval.csv").set_index("striker")
    cols = {**DEFENDERS, "D1": "D1", "D2": "D2", "D3": "D3"}
    m = 100 * df[list(cols)].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.imshow(m, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#FFFFFF", OURS]),
              vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=14,
                    color="white" if m[i, j] > 55 else INK, fontweight="semibold" if j == 4 else "normal")
    ax.add_patch(plt.Rectangle((3.5, -0.5), 1, m.shape[0], fill=False, edgecolor=style.RED, linewidth=2.5))
    ax.set_xticks(range(len(cols)), cols.values())
    ax.set_yticks(range(len(df)), list(df.index))
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(2.5, color="white", linewidth=4)  # scripted | learned defenders
    ax.set_xlabel("defender (D1–D3: learned in self-play rounds 1–3)", labelpad=8)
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
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(x - w / 2 - 0.02, without, w, color=BASE, label="without noise (1 seed)")
    ax.bar(x + w / 2 + 0.02, seeds.mean(0), w, color=OURS, label="with noise (3 seeds)")
    for k in range(seeds.shape[0]):
        ax.scatter(x + w / 2 + 0.02, seeds[k], s=20, color="white", edgecolor=INK, linewidth=0.8, zorder=3)
    for j in [list(cols).index("D1"), list(cols).index("D2")]:
        ax.text(j - w / 2 - 0.02, without[j] + 3, f"{without[j]:.0f}", ha="center", fontsize=13, color=INK)
    j = list(cols).index("D2")
    ax.text(j + w / 2 + 0.02, seeds[:, j].max() + 3, f"{seeds[:, j].mean():.0f}", ha="center", fontsize=13,
            color=INK, fontweight="semibold")
    ax.set_xticks(x, cols.values())
    ax.axvline(1.5, color=INK2, linewidth=0.8, linestyle=":")
    ax.text(1.6, 96, "learned in self-play →", fontsize=11, color=INK2)
    percent_axis(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, handlelength=1, columnspacing=1.6)
    fig.savefig(FIGS / "a_noise.svg")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    for make in (base, seeds, speed, selfplay, noise):
        make()

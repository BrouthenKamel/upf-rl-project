"""Figures and tables of the paper, from the data in docs/paper/data.

    python docs/paper/figures.py      # writes docs/paper/figs/*.pdf and docs/paper/tables/*.tex
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).parent
DATA, FIGS, TABLES = HERE / "data", HERE / "figs", HERE / "tables"
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"
RUNS = {"macro_500m": ("macro-actions", BLUE), "motor_500m": ("motor control", ORANGE)}
LABEL = {"motor_500m": "Motor, 500M", "macro_100m": "Macro, 100M", "macro_500m": "Macro, 500M", "staged": "Staged, 2.15B",
         "possession": "Possession$^*$", "direct": "Direct$^*$", "counter": "Counter$^*$", "press": "Press$^*$",
         "full": "Full recipe", "full_seed2": "Full recipe, 2nd seed", "no_drills": "No drills",
         "motor_actions": "Motor control", "no_geometry": "No geometry features",
         "no_scripted_opponents": "No scripted opponents", "no_mirror": "No mirror symmetry",
         "goals_only": "Goals-only reward", "decay_to_quarter": "Decay to $\\frac14$ (used)",
         "decay_to_quarter_rerun": "Decay to $\\frac14$, rerun", "decay_to_zero": "Decay to 0", "constant": "Constant"}
PLAIN = {k: v.replace("$^*$", "").replace("$\\frac14$", "1/4") for k, v in LABEL.items()}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def rows(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


def smooth(y, k=9):
    pad = np.pad(np.asarray(y, float), (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def fig_learning():
    """(a) Score against the scripted teams at each saved checkpoint; (b, c) how each team plays during training."""
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.75), gridspec_kw={"wspace": 0.45})
    curve = defaultdict(lambda: defaultdict(list))
    for r in rows("learning_curves_500m.csv"):
        curve[r["run"]][int(r["step"]) / 1e6].append(float(r["score"]))
    ax = axes[0]
    for run, (label, color) in RUNS.items():
        steps = sorted(curve[run])
        ax.plot(steps, [np.mean(curve[run][s]) for s in steps], color=color, marker="o", ms=3, label=label)
        ax.fill_between(steps, [min(curve[run][s]) for s in steps], [max(curve[run][s]) for s in steps],
                        color=color, alpha=0.15, lw=0)
    ax.axhline(0.5, color=INK2, lw=0.5, ls=":")
    ax.set(xlabel="environment steps (M)", ylabel="score vs scripted teams", ylim=(0.25, 0.9), xlim=(0, 520))
    ax.legend(loc="upper left", handlelength=1.2)
    ax.set_title("(a) strength", loc="left")
    diag = defaultdict(lambda: ([], []))
    for r in rows("training_diagnostics_500m.csv"):
        diag[(r["run"], r["metric"])][0].append(int(r["step"]) / 1e6)
        diag[(r["run"], r["metric"])][1].append(float(r["value"]))
    for ax, metric, title, ylabel in ((axes[1], "carries_vs_possession", "(b) carrying the ball", "carries per game"),
                                      (axes[2], "passes_vs_possession", "(c) passing", "passes per game")):
        for run, (_, color) in RUNS.items():
            x, y = diag[(run, metric)]
            ax.plot(x, smooth(y), color=color)
        ax.set(xlabel="environment steps (M)", ylabel=ylabel, xlim=(0, 520), ylim=(0, None))
        ax.set_title(title, loc="left")
    fig.savefig(FIGS / "fig_learning.pdf")


def fig_head_to_head():
    """Score of each row team against each column team in the final league, ordered by league position."""
    order = [r["team"] for r in rows("final_league_table.csv")]
    idx = {t: i for i, t in enumerate(order)}
    m = np.full((len(order), len(order)), np.nan)
    for r in rows("final_league_matches.csv"):
        i, j, s = idx[r["team_a"]], idx[r["team_b"]], float(r["score"])
        m[i, j], m[j, i] = s, 1 - s
    cmap = LinearSegmentedColormap.from_list("diverging", [ORANGE, "#f4f4f4", BLUE])
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(2.5, 2.3))
    ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    for i in range(len(order)):
        for j in range(len(order)):
            if i != j:
                ax.text(j, i, f"{m[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=5.5,
                        color="white" if abs(m[i, j] - 0.5) > 0.3 else INK)
    names = [PLAIN[t] for t in order]
    ax.set_xticks(range(len(order)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(order)), names, fontsize=6)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(FIGS / "fig_head_to_head.pdf")


def fig_evaluation():
    """(a) The same matchup scored at different game lengths; (b) goals after own set pieces before and after a rule fix."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(2.75, 1.55), gridspec_kw={"wspace": 0.6})
    g = defaultdict(dict)
    for r in rows("game_length.csv"):
        g[r["play"]][int(r["minutes"])] = r
    minutes = sorted(g["mode"])
    a.plot(minutes, [float(g["mode"][t]["score"]) for t in minutes], color=BLUE, marker="o", ms=3, label="score")
    a.plot(minutes, [float(g["mode"][t]["draw"]) for t in minutes], color=GRAY, marker="^", ms=3, label="draws")
    a.axhline(0.5, color=INK2, lw=0.5, ls=":")
    a.set(xlabel="game length (min)", xticks=minutes, ylim=(0, 0.9))
    a.legend(loc="upper right", handlelength=1.2)
    a.set_title("(a) game length", loc="left")
    s = rows("set_piece_goals.csv")
    x = np.arange(len(s))
    b.bar(x - 0.18, [float(r["goal_share_pct"]) for r in s], width=0.34, color=BLUE, label="goals")
    b.bar(x + 0.18, [float(r["time_share_pct"]) for r in s], width=0.34, color=GRAY, label="time")
    b.set_xticks(x, ["instant\nrestart", "1.5 s\nwait"])
    b.set(ylabel="% after own set piece", ylim=(0, 40))
    b.legend(loc="upper right", handlelength=1.0)
    b.set_title("(b) a loophole", loc="left")
    b.grid(axis="x", visible=False)
    fig.savefig(FIGS / "fig_evaluation.pdf")


def league_tex(name, bold=1):
    """A football league table in LaTeX: position, team, played, won, drawn, lost, goals, goal difference, points."""
    lines = [r"\begin{tabular}{rlrrrrrrrr}", r"\toprule",
             r" & Team & P & W & D & L & GF & GA & GD & Pts \\", r"\midrule"]
    for r in rows(f"{name}_table.csv"):
        cells = [r["pos"], LABEL[r["team"]], r["P"], r["W"], r["D"], r["L"], r["GF"], r["GA"], f"{int(r['GD']):+d}", r["Pts"]]
        if int(r["pos"]) <= bold:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    fig_learning()
    fig_head_to_head()
    fig_evaluation()
    for league in ("final_league", "ablation_league", "annealing_league"):
        league_tex(league)

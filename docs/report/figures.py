"""Unified figure and table generator for the RL Course Project Report (Part A + Part B).

Reads raw evaluation CSVs from docs/logs/evals/ and docs/report/data/ (stdlib csv + numpy + matplotlib only).

    python docs/report/figures.py           # writes PDF + SVG figures to docs/report/figs/ and .tex tables to docs/report/tables/
    python docs/report/figures.py --slides  # regenerates Part B slide SVGs into docs/site/figs/
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
EVALS = HERE.parent / "logs" / "evals"
STRIKER = EVALS / "striker"
TEAMS = HERE.parent / "logs" / "teams"
FIGS, TABLES = HERE / "figs", HERE / "tables"

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#1a1a1a", "#52565c"
RED, GREEN = "#d7263d", "#1d6b3a"
LIGHT_BLUE, MID = "#9cc5f0", "#f4f4f4"

FS, SLIDES = 1.0, False
OUT = FIGS
FORMATS = ("pdf", "svg")

RUNS = {"macro_500m": ("macro-actions", BLUE), "motor_500m": ("motor control", ORANGE)}
SCRIPTED = ["possession", "direct", "counter", "press"]
DEF_NAMES = {"programado": "scripted", "quieto": "standing", "aleatorio": "random"}

LABEL = {
    "motor_500m": "Motor, 500M", "macro_100m": "Macro, 100M", "macro_500m": "Macro, 500M", "staged": "Staged, 2.15B",
    "possession": "Possession$^*$", "direct": "Direct$^*$", "counter": "Counter$^*$", "press": "Press$^*$",
    "full": "Full recipe", "full_seed2": "Full recipe, 2nd seed", "no_drills": "No drills",
    "motor_actions": "Motor control", "no_geometry": "No geometry features",
    "no_scripted_opponents": "No scripted opponents", "no_mirror": "No mirror symmetry",
    "goals_only": "Goals-only reward", "decay_to_quarter": "Decay to $\\frac14$ (used)",
    "decay_to_quarter_rerun": "Decay to $\\frac14$, rerun", "decay_to_zero": "Decay to 0", "constant": "Constant",
}
PLAIN = {k: v.replace("$^*$", "*").replace("$\\frac14$", "1/4") for k, v in LABEL.items()}

ABLATION_NAME = {
    "full": "Full recipe", "full_seed2": "Full recipe (seed 2)", "no_drills": "$-$ drills",
    "motor_actions": "Motor control", "no_geometry": "$-$ geometry features",
    "no_scripted_opponents": "$-$ scripted partners", "no_mirror": "$-$ mirror symmetry",
    "goals_only": "$-$ shaping (goals only)", "possession": "Possession*", "direct": "Direct*",
    "counter": "Counter*", "press": "Press*",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "STIXGeneral", "STIX", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.4,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "lines.linewidth": 1.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def save(fig, name):
    for ext in FORMATS:
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def rows(name):
    return read_csv(DATA / name)


def matrix(path):
    return {r["striker"]: {DEF_NAMES.get(k, k): 100.0 * float(v) for k, v in r.items() if k != "striker"}
            for r in read_csv(path)}


def rates(path, prefix):
    rs = [r for r in read_csv(path) if r["run"].split("/")[-1].startswith(prefix + "_s")]
    return 100.0 * np.array([float(r["success_rate"]) for r in sorted(rs, key=lambda r: r["run"])])


def smooth(y, k=9):
    y = np.asarray(y, float)
    if k <= 1 or len(y) <= k:
        return y
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def percent_axis(ax, top=100):
    ax.set_ylim(0, top)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("% goals")


# ==============================================================================
# PART A FIGURES (Single-Agent Striker)
# ==============================================================================

def fig_a_baselines():
    """(a) Keeper task per algorithm (500 eps); (b) Defender task from scratch vs warm start (300 eps)."""
    keeper_rows = (read_csv(EVALS / "final_eval_sacppo_final.csv")
                   + read_csv(EVALS / "final_eval_ddpg_final_012.csv")
                   + read_csv(EVALS / "final_eval_ddpg_final_34.csv"))
    sac_warm = np.array([100.0 * float(r["success_rate"]) for r in read_csv(EVALS / "defender_eval_final_sac.csv")])
    ppo_rows = {r["run"]: 100.0 * float(r["success_rate"]) for r in read_csv(EVALS / "defender_eval_final_ppo.csv")}
    other_rows = {r["run"]: 100.0 * float(r["success_rate"]) for r in read_csv(EVALS / "defender_eval_best_other.csv")}

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.05), gridspec_kw={"wspace": 0.28})
    for x, algo in enumerate(["sac", "ppo", "ddpg"]):
        vals = np.array([100.0 * float(r["success_rate"]) for r in keeper_rows if r["algo"] == algo])
        a.bar(x, vals.mean(), width=0.52, color=GREEN, alpha=0.22)
        jitter = 0.085 * (np.argsort(np.argsort(vals)) - (len(vals) - 1) / 2)
        a.scatter(x + jitter, vals, s=16, color=GREEN, edgecolor="white", linewidth=0.6, zorder=3)
        a.text(x, 103.5, f"{vals.mean():.0f}%", ha="center", fontsize=7.6, fontweight="bold", color=INK)
    a.axhline(49.6, color=INK2, linestyle=":", linewidth=1.0)
    a.text(2.42, 52.5, "scripted striker (50%)", ha="right", fontsize=6.6, color=INK2)
    a.set_xticks(range(3), ["SAC (3 seeds)", "PPO (3 seeds)", "DDPG (5 seeds)"])
    a.set_title("(a) Keeper task (1v1)", loc="left", pad=12)
    percent_axis(a, top=112)
    a.grid(axis="x", visible=False)

    defender = {
        "SAC": (other_rows["runs/sac/def_s0"], sac_warm),
        "PPO": (ppo_rows["runs/ppo/def_s0_cont"], np.array([ppo_rows["runs/ppo/tr_s0"]])),
        "DDPG": (other_rows["runs/ddpg/def_s0"], np.array([0.0])),
    }
    w = 0.34
    for x, (algo, (scratch, warm)) in enumerate(defender.items()):
        b.bar(x - w / 2 - 0.02, scratch, w, color=BLUE, label="from scratch" if x == 0 else None)
        b.bar(x + w / 2 + 0.02, warm.mean(), w, color=GREEN, label="warm start" if x == 0 else None)
        if len(warm) > 1:
            b.scatter(np.full_like(warm, x + w / 2 + 0.02), warm, s=13, color="white", edgecolor=GREEN, lw=0.8, zorder=3)
        b.text(x - w / 2 - 0.02, scratch + 3.5, f"{scratch:.0f}%", ha="center", fontsize=7.2, color=INK)
        b.text(x + w / 2 + 0.02, warm.max() + 5.2, f"{warm.mean():.0f}%", ha="center", fontsize=7.4,
               fontweight="bold" if algo == "SAC" else "normal", color=INK)
    b.axhline(28.3, color=INK2, linestyle=":", linewidth=1.0)
    b.text(2.55, 31.5, "scripted striker (28%)", ha="right", fontsize=6.6, color=INK2)
    b.set_xlim(-0.55, 2.65)
    b.set_xticks(range(3), list(defender))
    b.set_title("(b) Defender task (1v2)", loc="left", pad=12)
    percent_axis(b, top=112)
    b.grid(axis="x", visible=False)
    b.legend(loc="upper right", handlelength=1.1)
    save(fig, "fig_a_baselines")


def fig_a_seeds_speed():
    """(a) 3-seed initialization reliability on defender; (b) % goals vs scripted defender speed."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.05), gridspec_kw={"width_ratios": [1.08, 1], "wspace": 0.30})
    groups = [
        ("0 + 1.5M\n(scratch)", "defender_seeds_eval", "eq_scratch", BLUE),
        ("0.5M + 1M", "eq_stage_eval", "eq_stage", BLUE),
        ("1M + 1M", "eq_stage1m_eval", "eq_stage1m", BLUE),
        ("3M + 1.5M\n(warm start)", "defender_seeds_eval", "eq_warm", GREEN),
    ]
    for x, (name, tab, prefix, color) in enumerate(groups):
        r = rates(STRIKER / f"{tab}.csv", prefix)
        a.bar(x, r.mean(), width=0.58, color=color, alpha=0.22)
        jitter = 0.095 * (np.argsort(np.argsort(r)) - 1)
        a.scatter(x + jitter, r, s=15, color=color, zorder=3, edgecolor="white", linewidth=0.6)
        a.text(x, r.max() + 4.5, f"{r.mean():.0f}$\\pm${r.std(ddof=1):.0f}", ha="center", fontsize=6.9, color=INK)
    a.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=6.8)
    a.set_xlabel("steps on keeper first + steps on defender")
    a.set_title("(a) Start reliability (3 seeds)", loc="left")
    a.grid(axis="x", visible=False)
    percent_axis(a, top=108)

    sweep = read_csv(STRIKER / "speed_sweep.csv")
    for name, color, x_txt, y_txt, lbl in [
        ("warm start", BLUE, 0.56, 62, "trained at speed 0.85"),
        ("random speeds", GREEN, 0.44, 98, "trained at random speeds"),
    ]:
        pts = [(float(r["speed"]), 100.0 * float(r["success_rate"])) for r in sweep if r["striker"] == name]
        b.plot(*zip(*pts), color=color, marker="o", markersize=3.4)
        b.text(x_txt, y_txt, lbl, color=color, fontsize=7.0, fontweight="semibold", ha="center")
    b.axvline(0.85, color=INK2, linestyle=":", linewidth=0.9)
    b.text(0.83, 6, "normal\nspeed", ha="right", fontsize=6.4, color=INK2)
    b.set_xticks([0, 0.25, 0.5, 0.85])
    b.set_xlabel("scripted defender speed (0 = stationary)")
    b.set_title("(b) Robustness across defender speeds", loc="left")
    percent_axis(b, top=108)
    save(fig, "fig_a_seeds_speed")


def fig_a_selfplay_noise():
    """(a) Self-play cross-evaluation matrix; (b) Observation noise fine-tuning (scripted only)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.05), gridspec_kw={"width_ratios": [1.18, 1], "wspace": 0.30})
    m = matrix(STRIKER / "spm5_eval.csv")
    cols = ["scripted", "standing", "random", "D1", "D2", "D3"]
    vals = np.array([[m[s][c] for c in cols] for s in m])
    a.imshow(vals, cmap=LinearSegmentedColormap.from_list("g", ["#ffffff", GREEN]), vmin=0, vmax=100, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            a.text(j, i, f"{vals[i, j]:.0f}", ha="center", va="center", fontsize=7.2,
                   fontweight="bold" if j == 4 else "normal",
                   color="white" if vals[i, j] > 55 else INK)
    a.add_patch(plt.Rectangle((3.5, -0.5), 1, vals.shape[0], fill=False, edgecolor=RED, linewidth=1.6))
    a.axvline(2.5, color="white", linewidth=2.6)
    a.set_xticks(range(len(cols)), cols, fontsize=6.6)
    a.set_yticks(range(len(m)), list(m), fontsize=7.2)
    a.xaxis.tick_top()
    a.tick_params(length=0)
    a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xlabel("defender (D$_k$: learned in round $k$)")
    a.set_ylabel("striker (S$_k$)")
    a.set_title("(a) Self-play cross-evaluation (% goals)", loc="left", pad=16)

    m = matrix(STRIKER / "noiseonly_eval.csv")
    cols = ["scripted", "standing", "D1", "D2", "D3"]
    without = np.array([m["nonoise"][c] for c in cols])
    seeds = np.array([[m[s][c] for c in cols] for s in ["noiseonly", "noiseonly_s1", "noiseonly_s2"]])
    x, w = np.arange(len(cols)), 0.38
    b.bar(x - w / 2 - 0.02, without, w, color=BLUE, label="no noise (1 seed)")
    b.bar(x + w / 2 + 0.02, seeds.mean(0), w, color=GREEN, label="obs. noise (3 seeds)")
    for k in range(3):
        b.scatter(x + w / 2 + 0.02, seeds[k], s=9, color="white", edgecolor=INK, linewidth=0.55, zorder=3)
    for j in (cols.index("D1"), cols.index("D2")):
        b.text(j - w / 2 - 0.02, without[j] + 3, f"{without[j]:.0f}", ha="center", fontsize=6.8, color=INK)
    j = cols.index("D2")
    b.text(j + w / 2 + 0.02, seeds[:, j].max() + 3.5, f"{seeds[:, j].mean():.0f}", ha="center",
           fontsize=7.0, fontweight="bold", color=INK)
    b.axvline(1.5, color=INK2, linewidth=0.7, linestyle=":")
    b.text(1.58, 92, "unseen learned\ndefenders", fontsize=6.0, color=INK2, va="top")
    b.set_xticks(x, cols, fontsize=6.6)
    b.grid(axis="x", visible=False)
    percent_axis(b, top=118)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, handlelength=1.0, columnspacing=0.9, fontsize=6.3)
    b.set_title("(b) Scripted-only fine-tuning + noise", loc="left", pad=12)
    save(fig, "fig_a_selfplay_noise")


# ==============================================================================
# PART B FIGURES (Multi-Agent 4v4 League Self-Play)
# ==============================================================================

def curves():
    out = defaultdict(lambda: ([], []))
    for r in rows("learning_curves_500m.csv"):
        x, y = out[(r["run"], r["opponent"], r["metric"])]
        x.append(int(r["step"]) / 1e6)
        y.append(float(r["value"]))
    return out


def fig_learning(name="fig_b_learning"):
    c = curves()
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0) if SLIDES else (6.3, 1.95),
                             gridspec_kw={"wspace": 0.44 if SLIDES else 0.38})
    ax = axes[0]
    for run, (label, color) in RUNS.items():
        per = [c[(run, o, "score")] for o in SCRIPTED]
        if not per[0][0]:
            continue
        steps, ys = per[0][0], np.array([y for _, y in per])
        ax.plot(steps, ys.mean(0), color=color, marker="o", ms=2.4, label=label)
        ax.fill_between(steps, ys.min(0), ys.max(0), color=color, alpha=0.15, lw=0)
    ax.axhline(0.5, color=INK2, lw=0.6, ls=":")
    ax.axvline(260, color=INK2, lw=0.7, ls="--", alpha=0.55)
    xlab = "training steps (M)"
    ax.set(xlabel=xlab, ylabel="score vs. scripted teams", ylim=(0, 1.03), xlim=(0, 520))
    ax.set_title("(a) strength", loc="left")
    for ax, metric, title, ylabel in (
        (axes[1], "carries", "(b) dribbling", "dribbles per game"),
        (axes[2], "passes", "(c) passing", "passes per game"),
    ):
        for run, (label, color) in RUNS.items():
            x, y = c[(run, "possession", metric)]
            if x:
                ax.plot(x, y, color=color, marker="o", ms=2.4, label=label)
        ax.set(xlabel=xlab, ylabel=ylabel, xlim=(0, 520), ylim=(0, None))
        ax.set_title(title, loc="left")
    axes[2].legend(loc="center right", handlelength=1.2)
    save(fig, name)


def fig_head_to_head(name="fig_b_h2h"):
    order = [r["team"] for r in rows("final_league_table.csv")]
    idx = {t: i for i, t in enumerate(order)}
    m = np.full((len(order), len(order)), np.nan)
    for r in rows("final_league_matches.csv"):
        i, j, s = idx[r["team_a"]], idx[r["team_b"]], float(r["score"])
        m[i, j], m[j, i] = s, 1.0 - s
    cmap = LinearSegmentedColormap.from_list("diverging", [RED, MID, GREEN])
    cmap.set_bad("none")
    fig, ax = plt.subplots(figsize=(2.6, 2.45) if SLIDES else (2.75, 2.55))
    ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    for i in range(len(order)):
        for j in range(len(order)):
            if i != j:
                ax.text(j, i, f"{m[i, j]:.2f}".lstrip("0"), ha="center", va="center",
                        fontsize=5.8 * FS if SLIDES else 6.6,
                        color="white" if abs(m[i, j] - 0.5) > 0.3 else INK)
    names = [PLAIN[t] for t in order]
    ax.set_xticks(range(len(order)), names, rotation=90, fontsize=6 * FS if SLIDES else 6.8)
    ax.set_yticks(range(len(order)), names, fontsize=6 * FS if SLIDES else 6.8)
    ax.set_title("row score vs. column (* scripted)", loc="left", fontsize=5.8 * FS if SLIDES else 7.0, color=INK2, pad=7)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, name)


def fig_ablations(name="fig_b_ablations"):
    score, goals = defaultdict(list), defaultdict(lambda: np.zeros(3))
    for r in rows("ablation_league_matches.csv"):
        a, b, s, n = r["team_a"], r["team_b"], float(r["score"]), int(r["games"])
        gf, ga = float(r["goals_for"]), float(r["goals_against"])
        score[a].append(s)
        score[b].append(1.0 - s)
        goals[a] += (gf * n, ga * n, n)
        goals[b] += (ga * n, gf * n, n)
    teams = sorted(ABLATION_NAME, key=lambda t: np.mean(score[t]))
    mean = [np.mean(score[t]) for t in teams]
    y = np.arange(len(teams))
    color = [GRAY if t in SCRIPTED else INK2 if t.startswith("full") else (GREEN if t == "no_drills" else BLUE)
             for t in teams]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.3) if SLIDES else (6.3, 2.45), sharey=True,
                               gridspec_kw={"wspace": 0.08, "width_ratios": [1.3, 1]})
    lo, hi = sorted(np.mean(score[t]) for t in ("full", "full_seed2"))
    for ax in (a, b):
        ax.grid(axis="y", visible=False)
    a.axvspan(lo, hi, color=INK2, alpha=0.12, lw=0)
    a.barh(y, mean, color=color, height=0.64)
    for yi, m in zip(y, mean):
        a.text(m + 0.008, yi, f"{m:.2f}", va="center", fontsize=6 * FS if SLIDES else 6.8, color=INK)
    a.axvline(0.5, color=INK2, lw=0.6, ls=":")
    a.set_yticks(y, [ABLATION_NAME[t] for t in teams])
    for tick, t in zip(a.get_yticklabels(), teams):
        tick.set_color(INK2 if t in SCRIPTED else INK)
    a.set(xlim=(0.2, 0.85), xlabel="mean score against the 13-team league")
    a.set_title("(a) strength (grey band = 2 baseline seeds)", loc="left")
    g = np.array([goals[t][:2] / goals[t][2] for t in teams])
    b.hlines(y, g[:, 1], g[:, 0], color=GRAY, lw=1.1)
    b.scatter(g[:, 0], y, color=BLUE, s=16, zorder=3, label="scored")
    b.scatter(g[:, 1], y, color=ORANGE, s=16, zorder=3, label="conceded")
    b.set(xlim=(0, 2.35), xlabel="goals per 5-min game")
    b.legend(loc="center right", handletextpad=0.2)
    b.set_title("(b) goals for & against", loc="left")
    b.tick_params(axis="y", length=0)
    save(fig, name)


def fig_long_training(name="fig_b_long_training"):
    d = defaultdict(dict)
    for r in rows("long_training_diagnosis.csv"):
        d[(r["metric"], int(r["game_seconds"]))][int(r["step_m"])] = float(r["value"])
    fig, (a, b, e) = plt.subplots(1, 3, figsize=(6.6, 2.0) if SLIDES else (6.3, 1.95),
                                  gridspec_kw={"wspace": (0.44 if SLIDES else 0.36) * FS})
    xlab = "training steps (M)"
    for secs, color, label in ((60, GRAY, "original (1-min eval)"), (300, BLUE, "original (5-min eval)")):
        x = sorted(d[("score_mean", secs)])
        a.plot(x, [d[("score_mean", secs)][s] for s in x], color=color, marker="o", ms=2.8, label=label)
    fixed = curves()
    per = [fixed[("macro_500m", o, "score")] for o in SCRIPTED]
    if per[0][0]:
        a.plot(per[0][0], np.mean([y for _, y in per], 0), color=GREEN, lw=1.4, label="fixed recipe (5-min)")
    a.axhline(0.5, color=INK2, lw=0.6, ls=":")
    a.set(xlabel=xlab, ylabel="score vs. scripted teams", ylim=(0.3, 0.7), xlim=(0, 520))
    a.legend(loc="lower left", handlelength=1.1, fontsize=5.8 if SLIDES else 6.1)
    a.set_title("(a) horizon mismatch", loc="left")

    steps = sorted(d[("choice_get_ball", 60)])
    choices = {"move": ["choice_move"], "get ball": ["choice_get_ball"], "dribble": ["choice_dribble"],
               "pass": ["choice_pass_1", "choice_pass_2", "choice_pass_3"], "shoot": ["choice_shoot"]}
    shades = [GRAY, BLUE, ORANGE, LIGHT_BLUE, INK2]
    bottom = np.zeros(len(steps))
    for (label, keys), color in zip(choices.items(), shades):
        v = np.array([sum(d[(k, 60)][s] for k in keys) for s in steps])
        b.bar(range(len(steps)), v, bottom=bottom, color=color, width=0.68, label=label)
        bottom += v
    b.set_xticks(range(len(steps)), [str(s) for s in steps], fontsize=5.6 * FS if SLIDES else 6.4)
    b.set(xlabel=xlab, ylabel="share of choices", ylim=(0, 1))
    b.legend(loc="upper center", ncol=3, fontsize=5.5 * FS if SLIDES else 6.0, handlelength=0.8,
             columnspacing=0.7, bbox_to_anchor=(0.5, -0.30))
    b.grid(axis="x", visible=False)
    b.set_title("(b) action collapse (orig.)", loc="left")

    x = sorted(d[("choice_entropy", 60)])
    e.plot(x, [d[("choice_entropy", 60)][s] for s in x], color=GRAY, marker="o", ms=2.8, label="original (no bonus)")
    xs, ys = fixed[("macro_500m", "", "choice_entropy")]
    if xs:
        e.plot(xs, smooth(ys, 15), color=GREEN, lw=1.4, label=r"fixed ($\beta=10^{-3}$)")
    e.set(xlabel=xlab, ylabel="choice entropy (nats)", ylim=(0, 2.0), xlim=(0, 520))
    e.legend(loc="upper right", handlelength=1.1, fontsize=5.4 * FS if SLIDES else 6.1)
    e.set_title("(c) policy diversity", loc="left")
    save(fig, name)


def fig_b_evaluation():
    """Appendix D: (a) Draw rate & score across game lengths (mode vs sampled); (b) Set-piece wait loophole."""
    gl = rows("game_length.csv")
    sp = rows("set_piece_goals.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.0), gridspec_kw={"wspace": 0.34})
    for play, color, ls in [("mode", BLUE, "-"), ("sampled", ORANGE, "--")]:
        pts = [(int(r["minutes"]), 100.0 * float(r["draw"])) for r in gl if r["play"] == play]
        a.plot(*zip(*pts), color=color, ls=ls, marker="o", ms=3.5, label=f"{play} play")
    a.set_xticks([1, 3, 5, 10])
    a.set(xlabel="match duration (minutes)", ylabel="draw rate (%)", ylim=(0, 100))
    a.legend(loc="upper right", handlelength=1.4)
    a.set_title("(a) Short games inflate draw rates", loc="left")

    labels = [r["rules"] for r in sp]
    goals_pct = [float(r["goal_share_pct"]) for r in sp]
    time_pct = [float(r["time_share_pct"]) for r in sp]
    x, w = np.arange(len(labels)), 0.34
    b.bar(x - w / 2 - 0.02, goals_pct, w, color=RED, alpha=0.82, label="% of goals within 10 s")
    b.bar(x + w / 2 + 0.02, time_pct, w, color=GRAY, label="% of game time (base rate)")
    for xi, (gp, tp) in enumerate(zip(goals_pct, time_pct)):
        b.text(xi - w / 2 - 0.02, gp + 1.2, f"{gp:.0f}%", ha="center", fontsize=7.0, fontweight="bold", color=INK)
        b.text(xi + w / 2 + 0.02, tp + 1.2, f"{tp:.0f}%", ha="center", fontsize=7.0, color=INK2)
    b.set_xticks(x, labels)
    b.set(ylabel="share (%)", ylim=(0, 38))
    b.grid(axis="x", visible=False)
    b.legend(loc="upper right", handlelength=1.0, fontsize=6.5)
    b.set_title("(b) Closing the set-piece loophole", loc="left")
    save(fig, "fig_b_evaluation")


def fig_b_diagnostics():
    """Appendix D: 2x3 500M training diagnostics (RL optimization + football progress)."""
    cache = {}

    def series(run, tag, k=31):
        if run not in cache:
            by_tag = defaultdict(list)
            with open(TEAMS / f"{run}/progress.csv") as f:
                for r in csv.DictReader(f):
                    by_tag[r["tag"]].append((int(r["step"]), float(r["value"])))
            for vals in by_tag.values():
                vals.sort()
            cache[run] = by_tag
        pts = cache[run].get(tag, [])
        if not pts:
            return np.array([]), np.array([])
        x = np.array([s for s, _ in pts], float) / 1e6
        y = smooth([v for _, v in pts], k)
        return x, y

    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.3))

    def finish(ax, title, insight, color=INK):
        ax.set_title(title, loc="left", fontsize=7.8, fontweight="bold", color=INK, pad=5)
        ax.set_xticks([0, 250, 500])
        ax.set_xticklabels(["0", "250M", "500M"])
        ax.set_xlim(-10, 515)
        ax.text(0.0, -0.34, insight, transform=ax.transAxes, fontsize=6.4, color=color)

    ax = axes[0, 0]
    for run, (_, color) in RUNS.items():
        x, y = series(run, "main/policy", k=41)
        ax.plot(x, y, color=color, lw=1.3)
    ax.axhline(0, color=INK2, lw=0.6, ls=":")
    finish(ax, "PPO policy loss", "Bounded surrogate updates")

    ax = axes[0, 1]
    for run, (_, color) in RUNS.items():
        x, y = series(run, "main/value", k=21)
        ax.plot(x, y, color=color, lw=1.3)
    ax.set_ylim(0, 0.25)
    finish(ax, "Critic value loss", "Tracks shifting league")

    ax = axes[0, 2]
    for run, (_, color) in RUNS.items():
        x, y = series(run, "main/approx_kl", k=31)
        ax.plot(x, y, color=color, lw=1.3)
    ax.axhline(0.01, color=GREEN, lw=0.8, ls="--", alpha=0.8)
    ax.set_ylim(0.002, 0.0115)
    finish(ax, "Approx. KL per update", "Under 0.01 trust bound", GREEN)

    ax = axes[1, 0]
    for run, (_, color) in RUNS.items():
        x, y = series(run, "main/score_vs_scripted", k=15)
        ax.plot(x, y, color=color, lw=1.3)
    ax.axhline(0.5, color=INK2, lw=0.6, ls="--")
    ax.axvline(260, color=INK2, lw=0.6, ls=":", alpha=0.7)
    ax.set_ylim(0, 1.02)
    finish(ax, "Score vs. scripted", "Motor overtakes ~260M")

    ax = axes[1, 1]
    for run, (_, color) in RUNS.items():
        xf, yf = series(run, "eval/possession_goals_for", k=1)
        xa, ya = series(run, "eval/possession_goals_against", k=1)
        ax.plot(xf, yf, color=color, lw=1.4, ls="-", marker="o", ms=2.0)
        ax.plot(xa, ya, color=color, lw=1.0, ls="--", alpha=0.75)
    ax.set_ylim(0, 5.4)
    ax.legend(handles=[
        Line2D([0], [0], color=INK, lw=1.3, ls="-", label="scored"),
        Line2D([0], [0], color=INK, lw=1.0, ls="--", alpha=0.75, label="conceded"),
    ], loc="upper right", ncol=2, fontsize=5.8, handlelength=1.1, columnspacing=0.6)
    finish(ax, "Goals/5-min (vs. poss.)", "Defense first, then attack")

    ax = axes[1, 2]
    for run, (_, color) in RUNS.items():
        x, y = series(run, "main/score_vs_snapshot", k=21)
        ax.plot(x, y, color=color, lw=1.3)
    ax.axhline(0.5, color=INK2, lw=0.6, ls="--")
    ax.set_ylim(0.47, 0.82)
    finish(ax, "Score vs. past snapshots", "Above 0.5: no forgetting", GREEN)

    fig.text(0.004, 0.72, "RL opt.", rotation=90, va="center", ha="center", fontsize=7.4, fontweight="bold", color=INK2)
    fig.text(0.004, 0.25, "Football", rotation=90, va="center", ha="center", fontsize=7.4, fontweight="bold", color=INK2)
    handles = [
        Line2D([0], [0], color=ORANGE, lw=1.6, label="motor control (500M)"),
        Line2D([0], [0], color=BLUE, lw=1.6, label="macro-actions (500M)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.54, 1.01), fontsize=7.5)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.87, bottom=0.12, wspace=0.28, hspace=0.62)
    save(fig, "fig_b_diagnostics")


# ==============================================================================
# LATEX TABLES
# ==============================================================================

def league_tex(name, bold=1):
    lines = [r"\begin{tabular}{rlrrrrrrrr}", r"\toprule",
             r" & Team & P & W & D & L & GF & GA & GD & Pts \\", r"\midrule"]
    data = rows(f"{name}_table.csv")
    for idx, r in enumerate(data):
        cells = [r["pos"], LABEL[r["team"]], r["P"], r["W"], r["D"], r["L"],
                 r["GF"], r["GA"], f"{int(r['GD']):+d}", r["Pts"]]
        if int(r["pos"]) <= bold:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
        if idx < len(data) - 1:
            lines.append(r"\rowrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def part_a_tables():
    # cross_eval.tex
    d2, noise = matrix(STRIKER / "d2_eval.csv"), matrix(STRIKER / "noiseonly_eval.csv")
    d2n, pool = matrix(STRIKER / "d2noise_eval.csv"), matrix(STRIKER / "pool_eval.csv")
    cols = ["scripted", "standing", "random", "D1", "D2", "D3", "spm4_D2", "spm4_D3"]

    def row(name, vals):
        return name + " & " + " & ".join(vals) + r" \\"

    def one(m, s):
        return [f"{m[s][c]:.0f}" if c in m[s] else "--" for c in cols]

    def three(m, runs):
        v = np.array([[m[s][c] for c in cols] for s in runs])
        return [f"{a:.0f}$\\pm${b:.0f}" for a, b in zip(v.mean(0), v.std(0, ddof=1))]

    pool_cols = {"spm5 D1": "D1", "spm5 D2": "D2", "spm5 D3": "D3", "spm4 D2": "spm4_D2", "spm4 D3": "spm4_D3"}
    pool6 = {pool_cols.get(k, k): v for k, v in pool["pool6"].items()}
    lines = [
        r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
        r"Learned opponents in training & scripted & standing & random & D$_1$ & D$_2$ & D$_3$ & D$_2'$ & D$_3'$ \\",
        r"\midrule",
        row("S$_2$, before fine-tuning", one(d2, "S2")),
        r"\rowrule",
        row("D$_2$", one(d2, "d2only")),
        r"\rowrule",
        row("D$_2$, target entropy 0", one(d2, "d2ent")),
        r"\rowrule",
        row("6 learned defenders", [f"{pool6[c]:.0f}" if c in pool6 else "--" for c in cols]),
        r"\rowrule",
        row("D$_2$, with noise (3 seeds)", three(d2n, ["d2noise", "d2noise_s1", "d2noise_s2"])),
        r"\midrule",
        row("none (scripted only)", one(noise, "nonoise")),
        r"\rowrule",
        row("none, with noise (3 seeds)", three(noise, ["noiseonly", "noiseonly_s1", "noiseonly_s2"])),
        r"\bottomrule", r"\end{tabular}",
    ]
    (TABLES / "cross_eval.tex").write_text("\n".join(lines) + "\n")

    # selfplay_variants.tex
    variants = [
        ("sp", "learned defender only; 0.3M steps per side"),
        ("spm", "+ scripted defender in half the episodes"),
        ("spm2", "+ striker 1M steps, defender 0.15M"),
        ("spm3", "S$_0$ = descending-curriculum striker"),
        ("spm4", "S$_0$ = random-speed striker"),
        ("spm5", "+ striker 2M steps (main text)"),
    ]
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Run & Change & S$_0$, scripted & S$_3$, scripted & S$_3$, D$_1$ / D$_2$ / D$_3$ \\",
             r"\midrule"]
    for idx, (name, change) in enumerate(variants):
        m = matrix(STRIKER / f"{name}_eval.csv")
        s3 = m["S3"]
        learned = " / ".join(f"{s3[c]:.0f}" for c in ["D1", "D2", "D3"])
        lines.append(f"\\emph{{{name}}} & {change} & {m['S0']['scripted']:.0f} & {s3['scripted']:.0f} & {learned} \\\\")
        if idx < len(variants) - 1:
            lines.append(r"\rowrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "selfplay_variants.tex").write_text("\n".join(lines) + "\n")

    # defender_start.tex
    starts = [
        ("From scratch", "--", "1.5M", "defender_seeds_eval", "eq_scratch"),
        ("Curriculum: defender speed 0 $\\to$ 0.85", "--", "1.5M", "eq_curr_eval", "eq_curr"),
        ("Curriculum: defender presence 0 $\\to$ 1", "--", "1.5M", "eq_pres_eval", "eq_pres"),
        ("\\emph{keeper} 0.5M, then \\emph{defender} 1M", "36--48", "1.5M", "eq_stage_eval", "eq_stage"),
        ("\\emph{keeper} 1M, then \\emph{defender} 1M", "80--92", "2M", "eq_stage1m_eval", "eq_stage1m"),
        ("Warm start: 3M \\emph{keeper} policy, then 1.5M", "93--99", "4.5M", "defender_seeds_eval", "eq_warm"),
    ]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Start strategy & \emph{keeper} (\%) & steps & per seed (\%) & mean$\pm$std \\", r"\midrule"]
    for idx, (name, keeper, steps, tab, prefix) in enumerate(starts):
        r = rates(STRIKER / f"{tab}.csv", prefix)
        best = r"\textbf{%.0f$\pm$%.0f}" if prefix == "eq_warm" else r"%.0f$\pm$%.0f"
        lines.append(f"{name} & {keeper} & {steps} & {' / '.join(f'{v:.0f}' for v in r)} & "
                     + best % (r.mean(), r.std(ddof=1)) + r" \\")
        if idx < len(starts) - 1:
            lines.append(r"\rowrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "defender_start.tex").write_text("\n".join(lines) + "\n")

    # shaping_ablation.tex (Part A keeper task: difference vs gamma-discounted vs sparse)
    abl = read_csv(EVALS / "final_eval_ablation.csv")
    groups = [
        (r"Difference shaping $\Phi(s') - \Phi(s)$", "abl_diff"),
        (r"Discounted shaping $\gamma\Phi(s') - \Phi(s)$", "abl_gamma"),
        (r"Goals-only (sparse reward)", "abl_sparse"),
    ]
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Reward formulation (PPO on \emph{keeper}, 2 seeds) & per seed (\%) & mean return & mean length \\",
             r"\midrule"]
    for idx, (label, prefix) in enumerate(groups):
        rs = [r for r in abl if prefix in r["run"]]
        sr = " / ".join(f"{100.0 * float(r['success_rate']):.0f}" for r in rs)
        ret = np.mean([float(r["return"]) for r in rs])
        length = np.mean([float(r["length"]) for r in rs])
        lines.append(f"{label} & {sr} & {ret:.2f} & {length:.0f} \\\\")
        if idx < len(groups) - 1:
            lines.append(r"\rowrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "shaping_ablation.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if "--slides" in sys.argv:
        sys.path.insert(0, str(HERE.parent / "site"))
        import style
        style.mpl(sizes=False)
        plt.rcParams.update({
            "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
            "savefig.pad_inches": 0.08,
        })
        FS, SLIDES = 1.15, True
        OUT, FORMATS = HERE.parent / "site" / "figs", ("svg",)
        fig_learning("fig_learning")
        fig_long_training("fig_long_training")
        fig_head_to_head("fig_head_to_head")
        fig_ablations("fig_ablations")
        sys.exit(0)

    FIGS.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    fig_a_baselines()
    fig_a_seeds_speed()
    fig_a_selfplay_noise()
    fig_learning("fig_b_learning")
    fig_head_to_head("fig_b_h2h")
    fig_ablations("fig_b_ablations")
    fig_long_training("fig_b_long_training")
    fig_b_evaluation()
    fig_b_diagnostics()
    for league in ("final_league", "ablation_league", "annealing_league"):
        league_tex(league)
    part_a_tables()
    print("Generated all unified report figures (PDF + SVG) and LaTeX tables cleanly.")

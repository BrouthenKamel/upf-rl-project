"""Figures and tables of the paper, from the data in docs/paper/data.

    python docs/paper/figures.py           # writes docs/paper/figs/ (plots, goal frames) and docs/paper/tables/*.tex
    python docs/paper/figures.py --slides  # the same plots in the slides' fonts, as SVG in docs/site/figs/
"""
import csv
import subprocess
import sys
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
RED, GREEN = "#d7263d", "#1d6b3a"
LIGHT_BLUE, MID = "#9cc5f0", "#f4f4f4"  # stacked-bar shade, matrix midpoint
FS, SLIDES = 1, False  # explicit font scale (1.15 for slides) and slide-mode switch
RUNS = {"macro_500m": ("macro-actions", BLUE), "motor_500m": ("motor control", ORANGE)}
SCRIPTED = ["possession", "direct", "counter", "press"]
LABEL = {"motor_500m": "Motor, 500M", "macro_100m": "Macro, 100M", "macro_500m": "Macro, 500M", "staged": "Staged, 2.15B",
         "possession": "Possession$^*$", "direct": "Direct$^*$", "counter": "Counter$^*$", "press": "Press$^*$",
         "full": "Full recipe", "full_seed2": "Full recipe, 2nd seed", "no_drills": "No drills",
         "motor_actions": "Motor control", "no_geometry": "No geometry features",
         "no_scripted_opponents": "No scripted opponents", "no_mirror": "No mirror symmetry",
         "goals_only": "Goals-only reward", "decay_to_quarter": "Decay to $\\frac14$ (used)",
         "decay_to_quarter_rerun": "Decay to $\\frac14$, rerun", "decay_to_zero": "Decay to 0", "constant": "Constant"}
PLAIN = {k: v.replace("$^*$", "").replace("$\\frac14$", "1/4") for k, v in LABEL.items()}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "STIX", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


OUT, EXT = FIGS, "pdf"


def save(fig, name):
    fig.savefig(OUT / f"{name}.{EXT}")


def rows(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


def smooth(y, k=9):
    pad = np.pad(np.asarray(y, float), (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def curves():
    """{(run, opponent, metric): (steps in M, values)} of the fixed-recipe 500M runs (in-training evaluation)."""
    out = defaultdict(lambda: ([], []))
    for r in rows("learning_curves_500m.csv"):
        x, y = out[(r["run"], r["opponent"], r["metric"])]
        x.append(int(r["step"]) / 1e6)
        y.append(float(r["value"]))
    return out


def fig_learning():
    """(a) Score against the scripted teams in full-length games; (b, c) how each team plays against possession."""
    c = curves()
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0) if SLIDES else (5.5, 1.75),
                             gridspec_kw={"wspace": 0.46 if SLIDES else 0.45})
    ax = axes[0]
    for run, (label, color) in RUNS.items():
        per = [c[(run, o, "score")] for o in SCRIPTED]
        if not per[0][0]:
            continue
        steps, ys = per[0][0], np.array([y for _, y in per])
        ax.plot(steps, ys.mean(0), color=color, marker="o", ms=2.5, label=label)
        ax.fill_between(steps, ys.min(0), ys.max(0), color=color, alpha=0.15, lw=0)
    ax.axhline(0.5, color=INK2, lw=0.5, ls=":")
    if SLIDES:
        ax.axvline(260, color=INK2, lw=0.7, ls="--", alpha=0.55)
    xlab = "training steps (M)" if SLIDES else "environment steps (M)"
    ax.set(xlabel=xlab, ylabel="score vs scripted teams", ylim=(0, 1.02), xlim=(0, 520))
    ax.set_title("(a) strength", loc="left")
    b_title = "(b) dribbling" if SLIDES else "(b) carrying the ball"
    b_ylabel = "dribbles per game" if SLIDES else "carries per game"
    for ax, metric, title, ylabel in ((axes[1], "carries", b_title, b_ylabel),
                                      (axes[2], "passes", "(c) passing", "passes per game")):
        for run, (label, color) in RUNS.items():
            x, y = c[(run, "possession", metric)]
            if x:
                ax.plot(x, y, color=color, marker="o", ms=2.5, label=label)
        ax.set(xlabel=xlab, ylabel=ylabel, xlim=(0, 520), ylim=(0, None))
        ax.set_title(title, loc="left")
    axes[2].legend(loc="center right", handlelength=1.2)
    save(fig, "fig_learning")


def fig_long_training():
    """The original macro-action recipe in long training: (a) score by game length, (b) the choice distribution."""
    d = defaultdict(dict)
    for r in rows("long_training_diagnosis.csv"):
        d[(r["metric"], int(r["game_seconds"]))][int(r["step_m"])] = float(r["value"])
    fig, (a, b, e) = plt.subplots(1, 3, figsize=(6.6, 2.0) if SLIDES else (5.5, 1.7),
                                  gridspec_kw={"wspace": (0.44 if SLIDES else 0.5) * FS})
    fixed_color = GREEN if SLIDES else ORANGE
    lbl_1m = "Original (1-min eval)" if SLIDES else "1-min games (as trained)"
    lbl_5m = "Original (5-min: drops)" if SLIDES else "5-min games"
    lbl_fix = "Fixed recipe (5-min)" if SLIDES else "5-min, final recipe"
    xlab = "training steps (M)" if SLIDES else "environment steps (M)"
    for secs, color, label in ((60, GRAY, lbl_1m), (300, BLUE, lbl_5m)):
        x = sorted(d[("score_mean", secs)])
        a.plot(x, [d[("score_mean", secs)][s] for s in x], color=color, marker="o", ms=3, label=label)
    fixed = curves()
    per = [fixed[("macro_500m", o, "score")] for o in SCRIPTED]
    if per[0][0]:
        a.plot(per[0][0], np.mean([y for _, y in per], 0), color=fixed_color, lw=1.2 if SLIDES else 1.0, label=lbl_fix)
    a.axhline(0.5, color=INK2, lw=0.5, ls=":")
    a.set(xlabel=xlab, ylabel="score vs scripted teams", ylim=(0.3, 0.7), xlim=(0, 520))
    a.legend(loc="lower left", handlelength=1.1, fontsize=5.6 if SLIDES else 5.5)
    a.set_title("(a) Score in 5-min games" if SLIDES else "(a) game length", loc="left")
    steps = sorted(d[("choice_get_ball", 60)])
    choices = {"move": ["choice_move"], "get ball": ["choice_get_ball"], "dribble": ["choice_dribble"],
               "pass": ["choice_pass_1", "choice_pass_2", "choice_pass_3"], "shoot": ["choice_shoot"]}
    shades = [GRAY, BLUE, ORANGE, LIGHT_BLUE, INK2]
    bottom = np.zeros(len(steps))
    for (label, keys), color in zip(choices.items(), shades):
        v = np.array([sum(d[(k, 60)][s] for k in keys) for s in steps])
        b.bar(range(len(steps)), v, bottom=bottom, color=color, width=0.68, label=label)
        bottom += v
    b.set_xticks(range(len(steps)), [str(s) for s in steps], fontsize=5.5 * FS if SLIDES else 6)
    b.set(xlabel=xlab, ylabel="share of choices", ylim=(0, 1))
    b.legend(loc="upper center", ncol=3, fontsize=5.5 * FS, handlelength=0.8, columnspacing=0.8, bbox_to_anchor=(0.5, -0.3))
    b.grid(axis="x", visible=False)
    b.set_title("(b) Action collapse (original)" if SLIDES else "(b) choices (original)", loc="left")
    x = sorted(d[("choice_entropy", 60)])
    e.plot(x, [d[("choice_entropy", 60)][s] for s in x], color=GRAY, marker="o", ms=3,
           label="Original (collapses)" if SLIDES else "original")
    xs, ys = fixed[("macro_500m", "", "choice_entropy")]
    if xs:
        e.plot(xs, smooth(ys, 15), color=fixed_color, lw=1.2 if SLIDES else 1.0,
               label="Fixed (+ entropy bonus)" if SLIDES else "final recipe")
    e.set(xlabel=xlab, ylabel="choice entropy (nats)", ylim=(0, 2), xlim=(0, 520))
    e.legend(loc="upper right", handlelength=1.1, fontsize=5.3 * FS if SLIDES else 5.5)
    e.set_title("(c) Policy diversity (entropy)" if SLIDES else "(c) entropy", loc="left")
    save(fig, "fig_long_training")


def fig_head_to_head():
    """Score of each row team against each column team in the final league, ordered by league position."""
    order = [r["team"] for r in rows("final_league_table.csv")]
    idx = {t: i for i, t in enumerate(order)}
    m = np.full((len(order), len(order)), np.nan)
    for r in rows("final_league_matches.csv"):
        i, j, s = idx[r["team_a"]], idx[r["team_b"]], float(r["score"])
        m[i, j], m[j, i] = s, 1 - s
    cmap = LinearSegmentedColormap.from_list("diverging", [RED, MID, GREEN] if SLIDES else [ORANGE, MID, BLUE])
    cmap.set_bad("none")
    fig, ax = plt.subplots(figsize=(2.6, 2.45) if SLIDES else (2.5, 2.3))
    ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    for i in range(len(order)):
        for j in range(len(order)):
            if i != j:
                ax.text(j, i, f"{m[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=5.5 * FS,
                        color="white" if abs(m[i, j] - 0.5) > 0.3 else INK)
    names = [LABEL[t].replace("$^*$", "*") if SLIDES else PLAIN[t] for t in order]
    ax.set_xticks(range(len(order)), names, rotation=90, fontsize=6 * FS)
    ax.set_yticks(range(len(order)), names, fontsize=6 * FS)
    if SLIDES:
        ax.set_title("row score vs column (* scripted)", loc="left", fontsize=5.8 * FS, color=INK2, pad=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig_head_to_head")


def goal_frames():
    """Frames of a motor-control goal, cut from the game-renderer video in docs/media (no plotting)."""
    video = HERE.parent / "media" / "league" / "motor_500m_vs_possession_goals.mp4"
    (FIGS / "goals").mkdir(exist_ok=True)
    for i, t in enumerate((10, 14, 16.5, 17.4), 1):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(video), "-frames:v", "1",
                        "-vf", "crop=560:330:500:275", str(FIGS / "goals" / f"motor_{i}.png")], check=True)


ABLATION_NAME = {"full": "Full recipe", "full_seed2": "Full recipe (seed 2)", "no_drills": "$-$ drills",
                 "motor_actions": "Motor control", "no_geometry": "$-$ geometry features",
                 "no_scripted_opponents": "$-$ scripted partners", "no_mirror": "$-$ mirror symmetry",
                 "goals_only": "$-$ shaping (goals only)", "possession": "Possession", "direct": "Direct",
                 "counter": "Counter", "press": "Press"}


def fig_ablations():
    """Each 100M-step variant's mean score and goals per game against the rest of the ablation league."""
    score, goals = defaultdict(list), defaultdict(lambda: np.zeros(3))
    for r in rows("ablation_league_matches.csv"):
        a, b, s, n = r["team_a"], r["team_b"], float(r["score"]), int(r["games"])
        gf, ga = float(r["goals_for"]), float(r["goals_against"])
        score[a].append(s)
        score[b].append(1 - s)
        goals[a] += (gf * n, ga * n, n)
        goals[b] += (ga * n, gf * n, n)
    teams = sorted(ABLATION_NAME, key=lambda t: np.mean(score[t]))
    mean = [np.mean(score[t]) for t in teams]
    y = np.arange(len(teams))
    color = [GRAY if t in SCRIPTED else INK2 if t.startswith("full") else BLUE for t in teams]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.3), sharey=True, gridspec_kw={"wspace": 0.08, "width_ratios": [1.25, 1]})
    lo, hi = sorted(np.mean(score[t]) for t in ("full", "full_seed2"))
    for ax in (a, b):
        ax.grid(axis="y", visible=False)
    a.axvspan(lo, hi, color=INK2, alpha=0.12, lw=0)
    a.barh(y, mean, color=color, height=0.62)
    for yi, m in zip(y, mean):
        a.text(m + 0.008, yi, f"{m:.2f}", va="center", fontsize=6 * FS, color=INK)
    a.axvline(0.5, color=INK2, lw=0.5, ls=":")
    a.set_yticks(y, [ABLATION_NAME[t] for t in teams])
    for tick, t in zip(a.get_yticklabels(), teams):
        tick.set_color(INK2 if t in SCRIPTED else INK)
    a.set(xlim=(0.2, 0.85), xlabel="mean score against the league")
    a.set_title("(a) strength", loc="left")
    g = np.array([goals[t][:2] / goals[t][2] for t in teams])
    b.hlines(y, g[:, 1], g[:, 0], color=GRAY, lw=1.0)
    b.scatter(g[:, 0], y, color=BLUE, s=14, zorder=3, label="scored")
    b.scatter(g[:, 1], y, color=ORANGE, s=14, zorder=3, label="conceded")
    b.set(xlim=(0, 2.3), xlabel="goals per five-minute game")
    b.legend(loc="center right", handletextpad=0.2)
    b.set_title("(b) goals", loc="left")
    b.tick_params(axis="y", length=0)
    save(fig, "fig_ablations")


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
    if "--slides" in sys.argv:
        sys.path.insert(0, str(HERE.parent / "site"))
        import style
        style.mpl(sizes=False)
        plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                             "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "savefig.pad_inches": 0.08})
        FS, SLIDES = 1.15, True
        OUT, EXT = HERE.parent / "site/figs", "svg"
        for f in (fig_learning, fig_long_training, fig_head_to_head, fig_ablations):
            f()
        sys.exit()
    FIGS.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    fig_learning()
    fig_long_training()
    fig_head_to_head()
    fig_ablations()
    goal_frames()
    for league in ("final_league", "ablation_league"):
        league_tex(league)

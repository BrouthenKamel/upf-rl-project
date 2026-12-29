"""Figures and tables of the single-agent paper, from the result tables in docs/logs/evals (same style as
docs/paper/figures.py). "% goals" = share of held-out episodes in which the striker scores.
"mean +- std" over seeds uses the sample std (n - 1), as in the first report.

    python docs/paper_single_agent/figures.py   # writes docs/paper_single_agent/figs/*.pdf and tables/*.tex
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).parent
EVALS = HERE.parent / "logs" / "evals"
STRIKER = EVALS / "striker"
FIGS, TABLES = HERE / "figs", HERE / "tables"
BLUE, GREEN, RED, INK, INK2 = "#257de0", "#1d6b3a", "#d7263d", "#191919", "#666666"
# defender columns as written by experiments/cross_eval.py and selfplay_eval.py
NAMES = {"programado": "scripted", "quieto": "standing", "aleatorio": "random"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "STIX", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.4,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def table(path):
    """Rows of a CSV as dicts; numbers stay strings."""
    with open(path) as f:
        return list(csv.DictReader(f))


def matrix(path):
    """Cross-evaluation table -> {striker: {defender: % goals}}."""
    return {r["striker"]: {NAMES.get(k, k): 100 * float(v) for k, v in r.items() if k != "striker"} for r in table(path)}


def rates(path, prefix):
    """% goals of the runs runs/sac/<prefix>_s<seed> in a final_eval table, in seed order."""
    rows = [r for r in table(path) if r["run"].split("/")[-1].startswith(prefix + "_s")]
    return 100 * np.array([float(r["success_rate"]) for r in sorted(rows, key=lambda r: r["run"])])


def percent_axis(ax, top=100):
    ax.set_ylim(0, top)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("% goals")


def label(ax, letter):
    ax.text(-0.13, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)


def seeds_speed():
    """(a) Steps on keeper first + steps on defender, 3 seeds each. (b) % goals vs the scripted defender's speed."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.75), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.32})
    groups = [("0 + 1.5M\n(scratch)", "defender_seeds_eval", "eq_scratch", BLUE),
              ("0.5M + 1M", "eq_stage_eval", "eq_stage", BLUE), ("1M + 1M", "eq_stage1m_eval", "eq_stage1m", BLUE),
              ("3M + 1.5M\n(warm start)", "defender_seeds_eval", "eq_warm", GREEN)]
    for x, (name, tab, prefix, color) in enumerate(groups):
        r = rates(STRIKER / f"{tab}.csv", prefix)
        a.bar(x, r.mean(), width=0.6, color=color, alpha=0.22)
        jitter = 0.1 * (np.argsort(np.argsort(r)) - 1)
        a.scatter(x + jitter, r, s=11, color=color, zorder=3, edgecolor="white", linewidth=0.5)
        a.text(x, r.max() + 4, f"{r.mean():.0f}$\\pm${r.std(ddof=1):.0f}", ha="center", fontsize=6.5, color=INK)
    a.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=6.5)
    a.set_xlabel("steps on keeper first + steps on defender")
    a.grid(axis="x", visible=False)
    percent_axis(a)
    label(a, "a")

    sweep = table(STRIKER / "speed_sweep.csv")
    for name, color, x, y in [("warm start", BLUE, 0.62, 66), ("random speeds", GREEN, 0.45, 99)]:
        pts = [(float(r["speed"]), 100 * float(r["success_rate"])) for r in sweep if r["striker"] == name]
        b.plot(*zip(*pts), color=color, marker="o", markersize=3)
        b.text(x, y, "trained at random speeds" if name == "random speeds" else "trained at speed 0.85",
               color=color, fontsize=7, ha="center")
    b.axvline(0.85, color=INK2, linestyle=":", linewidth=0.8)
    b.set_xticks([0, 0.25, 0.5, 0.85])
    b.set_xlabel("scripted defender's speed (0: does not move)")
    percent_axis(b, top=108)
    label(b, "b")
    fig.savefig(FIGS / "fig_seeds_speed.pdf")


def selfplay_noise():
    """(a) Self-play cross-evaluation. (b) The same fine-tuning with and without observation noise."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.8), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.28})
    m = matrix(STRIKER / "spm5_eval.csv")
    cols = ["scripted", "standing", "random", "D1", "D2", "D3"]
    vals = np.array([[m[s][c] for c in cols] for s in m])
    a.imshow(vals, cmap=LinearSegmentedColormap.from_list("g", ["#ffffff", GREEN]), vmin=0, vmax=100, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            a.text(j, i, f"{vals[i, j]:.0f}", ha="center", va="center", fontsize=7,
                   color="white" if vals[i, j] > 55 else INK)
    a.add_patch(plt.Rectangle((3.5, -0.5), 1, vals.shape[0], fill=False, edgecolor=RED, linewidth=1.2))
    a.axvline(2.5, color="white", linewidth=2.5)
    a.set_xticks(range(len(cols)), cols, fontsize=6)
    a.set_yticks(range(len(m)), list(m), fontsize=7)
    a.xaxis.tick_top()
    a.tick_params(length=0)
    a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xlabel("defender (D$_k$: learned in round $k$)")
    a.set_ylabel("striker (S$_k$: after round $k$)")
    a.text(-0.2, 1.13, "a", transform=a.transAxes, fontsize=9, fontweight="bold", color=INK)

    m = matrix(STRIKER / "noiseonly_eval.csv")
    cols = ["scripted", "standing", "D1", "D2", "D3"]
    without = np.array([m["nonoise"][c] for c in cols])
    seeds = np.array([[m[s][c] for c in cols] for s in ["noiseonly", "noiseonly_s1", "noiseonly_s2"]])
    x, w = np.arange(len(cols)), 0.38
    b.bar(x - w / 2 - 0.02, without, w, color=BLUE, label="without noise (1 seed)")
    b.bar(x + w / 2 + 0.02, seeds.mean(0), w, color=GREEN, label="with noise (3 seeds)")
    for k in range(3):
        b.scatter(x + w / 2 + 0.02, seeds[k], s=5, color="white", edgecolor=INK, linewidth=0.5, zorder=3)
    j = cols.index("D2")
    b.text(j + w / 2 + 0.02, seeds[:, j].max() + 3, f"{seeds[:, j].mean():.0f}", ha="center", fontsize=7, color=INK)
    b.text(j - w / 2 - 0.02, without[j] + 3, f"{without[j]:.0f}", ha="center", fontsize=7, color=INK)
    b.axvline(1.5, color=INK2, linewidth=0.6, linestyle=":")
    b.set_xticks(x, cols, fontsize=6)
    b.grid(axis="x", visible=False)
    percent_axis(b)
    b.legend(loc="upper right", handlelength=1)
    label(b, "b")
    fig.savefig(FIGS / "fig_selfplay_noise.pdf")


def cross_eval_table():
    """Appendix table: every fine-tuned striker against every defender (100 held-out episodes per cell)."""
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
        r"Learned opponents in training & scripted & standing & random & D$_1$ & D$_2$ & D$_3$ & D$_2'$ & D$_3'$ \\", r"\midrule",
        row("S$_2$, before fine-tuning", one(d2, "S2")),
        row("D$_2$", one(d2, "d2only")),
        row("D$_2$, target entropy 0", one(d2, "d2ent")),
        row("6 learned defenders", [f"{pool6[c]:.0f}" if c in pool6 else "--" for c in cols]),
        row("D$_2$, with noise (3 seeds)", three(d2n, ["d2noise", "d2noise_s1", "d2noise_s2"])),
        r"\midrule",
        row("none", one(noise, "nonoise")),
        row("none, with noise (3 seeds)", three(noise, ["noiseonly", "noiseonly_s1", "noiseonly_s2"])),
        r"\bottomrule", r"\end{tabular}"]
    (TABLES / "cross_eval.tex").write_text("\n".join(lines) + "\n")


def selfplay_table():
    """Self-play variants: % goals of the final striker against the scripted defender and the best learned one."""
    variants = [("sp", "learned defender only; 0.3M steps per side"),
                ("spm", "+ scripted defender in half the episodes"),
                ("spm2", "+ striker 1M steps, defender 0.15M"),
                ("spm3", "S$_0$ = descending-curriculum striker"),
                ("spm4", "S$_0$ = random-speed striker"),
                ("spm5", "+ striker 2M steps")]
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Run & Change & S$_0$, scripted & S$_3$, scripted & S$_3$, D$_1$ / D$_2$ / D$_3$ \\",
             r"\midrule"]
    for name, change in variants:
        m = matrix(STRIKER / f"{name}_eval.csv")
        s3 = m["S3"]
        learned = " / ".join(f"{s3[c]:.0f}" for c in ["D1", "D2", "D3"])
        lines.append(f"\\emph{{{name}}} & {change} & {m['S0']['scripted']:.0f} & {s3['scripted']:.0f} & {learned} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "selfplay_variants.tex").write_text("\n".join(lines) + "\n")


def start_table():
    """How the striker starts on defender: % goals of the final checkpoint, 3 seeds, 300 held-out episodes."""
    rows = [("From scratch", "--", "1.5M", "defender_seeds_eval", "eq_scratch"),
            ("Curriculum: defender speed 0 $\\to$ 0.85", "--", "1.5M", "eq_curr_eval", "eq_curr"),
            ("Curriculum: defender presence 0 $\\to$ 1", "--", "1.5M", "eq_pres_eval", "eq_pres"),
            ("\\emph{keeper} 0.5M, then \\emph{defender} 1M", "36--48", "1.5M", "eq_stage_eval", "eq_stage"),
            ("\\emph{keeper} 1M, then \\emph{defender} 1M", "80--92", "2M", "eq_stage1m_eval", "eq_stage1m"),
            ("Warm start: first-report policy, then 1.5M", "93--99", "4.5M", "defender_seeds_eval",
             "eq_warm")]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Start & \emph{keeper} success & steps & per seed & mean$\pm$std \\", r"\midrule"]
    for name, keeper, steps, tab, prefix in rows:
        r = rates(STRIKER / f"{tab}.csv", prefix)
        best = r"\textbf{%.0f$\pm$%.0f}" if prefix == "eq_warm" else r"%.0f$\pm$%.0f"
        lines.append(f"{name} & {keeper} & {steps} & {' / '.join(f'{v:.0f}' for v in r)} & "
                     + best % (r.mean(), r.std(ddof=1)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "defender_start.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    seeds_speed()
    selfplay_noise()
    cross_eval_table()
    selfplay_table()
    start_table()

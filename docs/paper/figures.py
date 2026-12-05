"""Regenerate the paper figures from runs/ (or docs/logs if absent). Usage (from the repo root): python docs/paper/figures.py [main ablation traj defender]"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from rl.analysis.curves import load  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
RUNS = os.environ.get("RUNS") or ("runs" if os.path.isdir("runs") else "docs/logs")  # local runs, else the published logs
TAG = "eval/success_rate"
C = {"PPO": "#2c6fbb", "SAC": "#c0392b", "DDPG": "#27ae60"}
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False})


MILLIONS = matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:g}")


def smooth(y, k=3):
    if len(y) < k:
        return y
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def group(pattern, grid, k=3):
    ys = []
    for run in sorted(glob.glob(pattern)):
        s, v = load(run, TAG)
        if len(s):
            ys.append(np.interp(grid, s, smooth(v, k), left=np.nan, right=np.nan))
    ys = np.array(ys)
    return np.nanmean(ys, 0), np.nanstd(ys, 0), len(ys)


def band(ax, x, mean, std, color, label, ls="-"):
    ax.plot(x, mean, color=color, lw=1.2, label=label, ls=ls)
    ax.fill_between(x, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1), color=color, alpha=0.18, lw=0)


def main_curves():
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.55), gridspec_kw={"wspace": 0.35})
    for algo, pattern, max_step in (("PPO", f"{RUNS}/ppo/final_s*", 30e6), ("SAC", f"{RUNS}/sac/final_s*", 3e6),
                                    ("DDPG", f"{RUNS}/ddpg/final_s*", 3e6)):
        grid = np.geomspace(5e4, max_step, 300)
        mean, std, n = group(pattern, grid, k=5 if algo != "PPO" else 3)
        for ax in axes:
            band(ax, grid, mean, std, C[algo], f"{algo}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("environment steps (log)")
    axes[1].set_xlim(0, 3e6)
    axes[1].set_xlabel("environment steps (M)")
    axes[1].xaxis.set_major_formatter(MILLIONS)
    axes[0].set_ylabel("eval success rate")
    for ax in axes:
        ax.set_ylim(0, 1.02)
        ax.axhline(0.496, color="0.4", lw=0.7, ls=":")
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].legend(frameon=False, loc="upper left")
    fig.savefig(f"{OUT}/fig_main.pdf", bbox_inches="tight")


def ablations():
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.55), gridspec_kw={"wspace": 0.35})
    ax = axes[0]
    grid = np.linspace(5e5, 10e6, 100)
    for label, pattern, color, ls in (("$\\Phi(s')-\\Phi(s)$ (ours)", f"{RUNS}/ppo/abl_diff_s*", "#2c6fbb", "-"),
                                      ("$\\gamma\\Phi(s')-\\Phi(s)$", f"{RUNS}/ppo/abl_gamma_s*", "#8e44ad", "--"),
                                      ("sparse goal only", f"{RUNS}/ppo/abl_sparse_s*", "#7f8c8d", ":")):
        mean, std, n = group(pattern, grid, k=1)
        band(ax, grid, mean, std, color, f"{label} (n={n})", ls)
    ax.set_title("(a) PPO: reward shaping", fontsize=7)
    ax.set_xlabel("environment steps (M)")
    ax.set_ylabel("eval success rate")
    ax.xaxis.set_major_formatter(MILLIONS)

    ax = axes[1]
    grid = np.linspace(5e4, 1.5e6, 150)
    variants = (("vanilla", f"{RUNS}/ddpg/p3_base", "#7f8c8d", ":"),
                ("+3-step, LN critic", f"{RUNS}/ddpg/p3_n3_ln", "#e67e22", "--"),
                ("+inverting grads", f"{RUNS}/ddpg/p4_ig_n3_ln", "#8e44ad", "-."),
                ("+OU noise (final)", f"{RUNS}/ddpg/final_s*", "#27ae60", "-"))
    for label, pattern, color, ls in variants:
        mean, std, n = group(pattern, grid, k=5)
        band(ax, grid, mean, std if n > 1 else 0 * std, color, label, ls)
    ax.set_title("(b) DDPG: stabilisers (cumulative)", fontsize=7)
    ax.set_xlabel("environment steps (M)")
    ax.xaxis.set_major_formatter(MILLIONS)
    for ax in axes:
        ax.set_ylim(0, 1.32)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.grid(alpha=0.25, lw=0.4)
        ax.legend(frameon=False, loc="upper left", fontsize=5.2, handlelength=1.8)
    fig.savefig(f"{OUT}/fig_ablation.pdf", bbox_inches="tight")


def trajectories():
    import json
    from rl.analysis.trajectories import draw_pitch, rollout
    from rl.common.policy import load_policy
    from env.tasks import make
    runs = (("PPO", f"{RUNS}/ppo/final_s0"), ("SAC", f"{RUNS}/sac/final_s2"), ("DDPG", f"{RUNS}/ddpg/final_s1"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.6), gridspec_kw={"wspace": 0.04})
    for ax, (algo, run) in zip(axes, runs):
        act = load_policy(run, "model.pt" if os.path.exists(f"{run}/model.pt") else "model_best.pt")
        env = make(act.config["env_id"], **json.loads(act.config["env_kwargs"]))
        draw_pitch(ax, env.unwrapped.env)
        for k, seed in enumerate((901, 902, 903)):
            track, info = rollout(env, act, seed)
            alpha = 1.0 if k == 0 else 0.55
            ax.plot(*track["striker"].T, color="#c0392b", lw=0.9, alpha=alpha)
            ax.plot(*track["ball"].T, color="#e6a700", lw=0.8, ls="--", alpha=alpha)
            ax.plot(*track["keeper"].T, color="#2c6fbb", lw=0.9, alpha=alpha)
            ax.scatter(*track["striker"][0], color="#c0392b", s=6, zorder=3)
            if len(track["kicks"]):
                ax.scatter(*np.array(track["kicks"]).T, marker="x", color="k", s=8, lw=0.6, zorder=4)
        ax.set_title(algo, fontsize=7, pad=1)
    axes[0].plot([], [], color="#c0392b", label="striker")
    axes[0].plot([], [], color="#e6a700", ls="--", label="ball")
    axes[0].plot([], [], color="#2c6fbb", label="keeper")
    axes[0].scatter([], [], marker="x", color="k", s=8, label="kick")
    axes[0].legend(fontsize=5.5, loc="lower left", frameon=False, ncol=4, bbox_to_anchor=(0.0, -0.2))
    fig.savefig(f"{OUT}/fig_traj.pdf", bbox_inches="tight")


def defender():
    """Striker vs keeper + defender: learning from scratch vs warm-started from the keeper-task policy."""
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.6), gridspec_kw={"wspace": 0.3})
    panels = ((axes[0], "(a) SAC / DDPG", 1e6 * 2, (
                  ("SAC scratch", [f"{RUNS}/sac/def_s0"], C["SAC"], ":", 0),
                  ("SAC transfer", [f"{RUNS}/sac/tr_s0", f"{RUNS}/sac/tr_s1"], C["SAC"], "-", 0),
                  ("DDPG scratch", [f"{RUNS}/ddpg/def_s0"], C["DDPG"], ":", 0),
                  ("DDPG transfer", [f"{RUNS}/ddpg/tr_s0", f"{RUNS}/ddpg/tr_s1"], C["DDPG"], "-", 0))),
              (axes[1], "(b) PPO", 25e6, (
                  ("PPO scratch", [f"{RUNS}/ppo/def_s0", f"{RUNS}/ppo/def_s0_cont"], C["PPO"], ":", 15e6),
                  ("PPO transfer", [f"{RUNS}/ppo/tr_s0"], C["PPO"], "-", 0))))
    for ax, title, max_step, curves in panels:
        for label, runs, color, ls, offset in curves:
            xs, ys = [], []
            for k, run in enumerate(runs):
                if not os.path.exists(f"{run}/progress.csv"):
                    continue
                st, v = load(run, TAG)
                xs.append(st + (offset if k else 0))  # second run of "scratch" PPO continues the first
                ys.append(smooth(v, 3))
            if not xs:
                continue
            if offset:  # concatenated continuation
                ax.plot(np.concatenate(xs), np.concatenate(ys), color=color, ls=ls, lw=1.1, label=label)
            else:
                grid = np.linspace(5e4, max_step, 200)
                mean, std, _ = group_runs(runs, grid)
                band(ax, grid, mean, std, color, f"{label} (n={len(xs)})", ls)
        ax.axhline(0.283, color="0.4", lw=0.7, ls="--")
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("environment steps (M)")
        ax.xaxis.set_major_formatter(MILLIONS)
        ax.set_ylim(0, 1.0)
        ax.grid(alpha=0.25, lw=0.4)
        ax.legend(frameon=False, loc="upper left", fontsize=4.8, handlelength=1.8)
    axes[0].set_ylabel("eval success rate")
    fig.savefig(f"{OUT}/fig_defender.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/fig_defender.png", bbox_inches="tight", dpi=200)


def marl():
    """Self-play: score vs the held-out scripted team over training (3v3, 5v5) and tournament Elo of snapshots."""
    import csv
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.8), gridspec_kw={"wspace": 0.25})
    styles = {"sp3_space_s0": ("pool + spacing", "#c0392b", "-"), "sp3_s0": ("pool", "#e67e22", "-"),
              "sp3_naive_s0": ("latest-only", "#7f8c8d", "--"), "pilot_noid_sp3_s0": ("pool, no IDs", "#7f8c8d", ":"),
              "sp5_curr_s0": ("from 3v3, pool + spacing", "#2c6fbb", "-"),
              "sp5_curr_nospace_s0": ("from 3v3, pool", "#16a085", "-"), "sp5_space_s0": ("scratch, pool + spacing", "#7f8c8d", "--"),
              "pilot_nospace_sp5_s0": ("scratch, pool", "#7f8c8d", ":")}
    for ax, size in zip(axes, (3, 5)):
        for run, (label, color, ls) in styles.items():
            path = f"{RUNS}/marl/{run}/curve.csv"
            if f"sp{size}_" in run and os.path.exists(path):
                rows = list(csv.DictReader(open(path)))
                x = np.array([float(r["step"]) for r in rows])
                y = smooth(np.array([float(r["scripted_score"]) for r in rows]), 3)
                ax.plot(x, y, color=color, ls=ls, lw=1.1, label=label)
        ax.axhline(0.5, color="0.5", lw=0.6, ls=":")
        ax.set_title(f"({'ab'[size == 5]}) {size}v{size}: score vs scripted team", fontsize=7)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=5.2, loc="lower right")
    ax = axes[2]
    for size, marker in ((3, "o"), (5, "s")):
        path = f"{RUNS}/marl/elo{size}.csv"
        if not os.path.exists(path):
            continue
        rows = list(csv.DictReader(open(path)))
        for run, (label, color, ls) in styles.items():
            pts = [(float(r["player"].split("@")[1][:-1]) * 1e6, float(r["elo"])) for r in rows if r["player"].startswith(run + "@")]
            if pts:
                x, y = np.array(sorted(pts)).T
                ax.plot(x, y, color=color, ls=ls, marker=marker, ms=2.2, lw=1.0)
        for r in rows:
            if r["player"] == "scripted":
                ax.axhline(float(r["elo"]), color=color_ref(size), lw=0.7, ls="--")
                ax.text(0, float(r["elo"]) + (10 if size == 3 else -38), f"scripted ({size}v{size})", fontsize=5, color=color_ref(size))
    ax.set_title("(c) tournament Elo (random team = 0)", fontsize=7)
    for ax in axes:
        ax.set_xlabel("environment steps (M)")
        ax.xaxis.set_major_formatter(MILLIONS)
        ax.grid(alpha=0.25, lw=0.4)
    fig.savefig(f"{OUT}/fig_marl.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/fig_marl.png", bbox_inches="tight", dpi=200)


def league():
    """GPU self-play: score vs the held-out scripted team (256 games per point), mean ± std over seeds."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.8), gridspec_kw={"wspace": 0.25})
    grid = np.linspace(0, 130e6, 53)
    panels = [("(a) 3v3: opponent selection", {"g3_recent": ("uniform pool", "#7f8c8d", "--"), "g3_pfsp": ("PFSP", "#c0392b", "-"),
                                                 "g3_xp": ("PFSP + exploiters", "#e67e22", "-"), "g3_bots": ("pool + bots", "#2c6fbb", ":"),
                                                 "g3_league": ("PFSP + exploiters + bots", "#16a085", "-"),
                                                 "g3_pfsp_fg": ("PFSP, first-goal episodes", "#8e44ad", "-."),
                                                 "g3_pfsp_anneal": ("PFSP, shaping annealed", "#d4ac0d", "-."),
                                                 "g3_pfsp_fix": ("PFSP, shaping fix", "#000000", "-")}),
              ("(b) 5v5", {"g5_pfsp": ("scratch", "#7f8c8d", "--"), "g5_pfsp_grow": ("grown from 3v3", "#c0392b", "-"),
                           "g5_ent_pfsp": ("entity net, from 3v3", "#2c6fbb", "-")}),
              ("(c) 3v3: architecture", {"g3_pfsp": ("MLP + player IDs", "#c0392b", "-"), "g3_ent_pfsp": ("entity attention", "#2c6fbb", "-")})]
    for ax, (title, styles) in zip(axes, panels):
        for name, (label, color, ls) in styles.items():
            runs = sorted(glob.glob(f"{RUNS}/marl/{name}_s[0-9]"))
            ys = []
            for run in runs:
                s, v = load(run, "eval/scripted_score")
                if len(s):
                    ys.append(np.interp(grid, s, smooth(v, 3), left=np.nan, right=np.nan))
            if ys:
                ys = np.array(ys)
                band(ax, grid, ys.mean(0), ys.std(0), color, f"{label} (n={len(ys)})", ls)  # only where every seed has data
                last = [np.flatnonzero(~np.isnan(y))[-1] for y in ys]
                if len(ys) > 1 and max(last) - min(last) > 3:  # unequal budgets: show each seed beyond the common range
                    for y in ys:
                        ax.plot(grid, y, color=color, lw=0.5, alpha=0.5, ls=ls)
        ax.axhline(0.5, color="0.5", lw=0.6, ls=":")
        ax.set_title(title, fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 130e6)
        ax.set_xlabel("environment steps (M)")
        ax.xaxis.set_major_formatter(MILLIONS)
        ax.grid(alpha=0.25, lw=0.4)
        ax.legend(frameon=False, fontsize=5.2, loc="upper left", bbox_to_anchor=(-0.02, -0.3), ncol=1)
    axes[0].set_ylabel("score vs scripted team")
    fig.savefig(f"{OUT}/fig_league.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/fig_league.png", bbox_inches="tight", dpi=200)


def color_ref(size):
    return "#8b0000" if size == 3 else "#1a3d6e"


def group_runs(runs, grid, k=3):
    ys = []
    for run in runs:
        if os.path.exists(f"{run}/progress.csv"):
            s, v = load(run, TAG)
            ys.append(np.interp(grid, s, smooth(v, k), left=np.nan, right=np.nan))
    ys = np.array(ys)
    return np.nanmean(ys, 0), np.nanstd(ys, 0), len(ys)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["main", "ablation", "traj", "defender", "marl", "league"]
    if "main" in which:
        main_curves()
    if "ablation" in which:
        ablations()
    if "traj" in which:
        trajectories()
    if "defender" in which:
        defender()
    if "marl" in which:
        marl()
    if "league" in which:
        league()
    print("figures written to", OUT)

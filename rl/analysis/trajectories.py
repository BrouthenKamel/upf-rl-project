"""Plot striker/keeper/ball trajectories of a trained policy on a few fixed episodes.

python -m rl.analysis.trajectories --run runs/sac/final_s0 --episodes 4 --out docs/paper/figs/fig_traj.pdf
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from env.tasks import make
from rl.common.policy import load_policy


def draw_pitch(ax, env):
    w, d = env.world, env.dimensions
    ax.add_patch(Rectangle((0, 0), w.L, w.W, fill=False, lw=1, color="0.3"))
    ax.plot([w.L / 2] * 2, [0, w.W], color="0.6", lw=0.6)
    ax.add_patch(Circle((w.L / 2, w.W / 2), d.center_circle_radius, fill=False, color="0.6", lw=0.6))
    for x0, sign in ((0, 1), (w.L, -1)):
        ax.add_patch(Rectangle((x0 if sign > 0 else x0 - d.penalty_area_length, (w.W - d.penalty_area_width) / 2),
                               d.penalty_area_length, d.penalty_area_width, fill=False, color="0.6", lw=0.6))
        ax.add_patch(Rectangle((x0 - d.goal_depth if sign > 0 else x0, w.goal_min_y), d.goal_depth, d.goal_width,
                               fill=False, color="0.2", lw=1.2))
    ax.set_xlim(-d.goal_depth - 0.5, w.L + d.goal_depth + 0.5)
    ax.set_ylim(-0.5, w.W + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")


def rollout(env, act, seed):
    obs, _ = env.reset(seed=seed)
    w = env.env.world
    track = {"striker": [w.pos[0].copy()], "ball": [w.ball_pos.copy()], "keeper": [w.pos[1:2].copy()],
             "defender": [w.pos[2:3].copy()], "kicks": []}
    done, info = False, {}
    while not done:
        obs, _, term, trunc, info = env.step(act(obs[None])[0])
        done = term or trunc
        track["striker"].append(w.pos[0].copy())
        track["keeper"].append(w.pos[1:2].copy())
        track["defender"].append(w.pos[2:3].copy())
        track["ball"].append(w.ball_pos.copy())
        if info["kicked"]:
            track["kicks"].append(w.pos[0].copy())
    track = {k: np.array(v) for k, v in track.items()}
    for k in ("keeper", "defender"):  # (T, 1, 2) if present, else (T, 0, 2)
        track[k] = track[k][:, 0] if track[k].shape[1] else None
    return track, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--out", default="traj.pdf")
    args = p.parse_args()
    act = load_policy(args.run)
    env = make(act.config["env_id"], **json.loads(act.config["env_kwargs"]))
    fig, axes = plt.subplots(1, args.episodes, figsize=(3.2 * args.episodes, 2.4))
    for k, ax in enumerate(np.atleast_1d(axes)):
        track, info = rollout(env, act, args.seed + k)
        draw_pitch(ax, env.env)
        ax.plot(*track["striker"].T, color="#c0392b", lw=1.2, label="striker")
        for k, color in (("keeper", "#2c6fbb"), ("defender", "#8e44ad")):
            if track[k] is not None:
                ax.plot(*track[k].T, color=color, lw=1.2, label=k)
        ax.plot(*track["ball"].T, color="#e6a700", lw=1.0, ls="--", label="ball")
        ax.scatter(*track["striker"][0], color="#c0392b", s=12, zorder=3)
        ax.scatter(*track["ball"][0], color="#e6a700", s=12, zorder=3)
        if len(track["kicks"]):
            ax.scatter(*np.array(track["kicks"]).T, marker="x", color="k", s=14, lw=0.8, zorder=4, label="kick")
        ax.set_title(f"{'goal' if info['is_success'] else 'no goal'} at {info['game_time']:.1f}s", fontsize=8)
    np.atleast_1d(axes)[0].legend(fontsize=6, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()

"""VIPER-style distillation of a self-play team policy into one decision tree shared by the team's players.

DAgger: roll out games, label every visited state with the teacher's deterministic action, aggregate, fit a
depth-limited regression tree on interpretable features. Later iterations act with the current tree.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.tree import DecisionTreeRegressor, export_text

from env.batched import BatchedMatch
from env.environment import PLAYER_FEATURES as PF
from env.utils import get_dimensions
from gameai.batched_bots import BOTS
from marl.gpu_eval import play_games, torch_team

NAMES = ["ball_cos", "ball_sin", "ball_dist", "ball_rel_vx", "ball_rel_vy", "opp_goal_cos", "opp_goal_sin",
         "opp_goal_dist", "own_goal_cos", "own_goal_sin", "own_goal_dist", "can_kick", "mate_dist", "mate_cos",
         "mate_sin", "opp_dist", "opp_cos", "opp_sin", "closest_to_ball", "own_x", "player_index"]


def features(obs: torch.Tensor, diag: float) -> torch.Tensor:
    """(N, n, D) team observations -> (N, n, len(NAMES)); distances in fractions of the pitch diagonal."""
    n = obs.shape[-2]
    players = obs[..., : 2 * n * PF].reshape(*obs.shape[:-1], 2 * n, PF)
    extras = obs[..., 2 * n * PF + 4:]
    scale = obs.new_tensor(get_dimensions(2 * n).stadium_length / 2), obs.new_tensor(get_dimensions(2 * n).stadium_width / 2)
    pos = players[..., :2] * torch.stack(scale)
    cos, sin = players[..., :1, 4], players[..., :1, 5]
    d = pos - pos[..., :1, :]
    body = torch.stack([cos * d[..., 0] + sin * d[..., 1], -sin * d[..., 0] + cos * d[..., 1]], -1)  # (N, n, 2n, 2)
    dist = body.norm(dim=-1)
    bearing = body / dist.clamp(min=1e-6)[..., None]

    def nearest(lo, hi):
        i = dist[..., lo:hi].argmin(-1, keepdim=True)
        return [dist[..., lo:hi].gather(-1, i) / diag, *(bearing[..., lo:hi, k].gather(-1, i) for k in range(2))]

    mate = nearest(1, n) if n > 1 else [torch.ones_like(dist[..., :1]), torch.zeros_like(dist[..., :1]), torch.zeros_like(dist[..., :1])]
    ball_d = extras[..., 2]
    mates_ball = (pos[..., 1:n, :] - (obs[..., 2 * n * PF: 2 * n * PF + 2] * torch.stack(scale))[..., None, :]).norm(dim=-1)
    closest = (mates_ball > (ball_d * diag)[..., None]).all(-1) if n > 1 else torch.ones_like(ball_d, dtype=torch.bool)
    cols = [*extras[..., :11].unbind(-1), extras[..., 11], *mate, *nearest(n, 2 * n), closest.float(), players[..., 0, 0],
            torch.arange(n, device=obs.device, dtype=obs.dtype).expand(obs.shape[:-1])]
    return torch.stack([c.reshape(obs.shape[:-1]) for c in cols], -1)


def encode(a: np.ndarray) -> np.ndarray:
    """Actions (move x, move y, turn, kick power, kick angle) -> targets with the kick split into on/off and power
    when on: a leaf then kicks iff most of its states kick (an averaged power would almost never exceed 0)."""
    on = (a[:, 3] > 0).astype(a.dtype)
    return np.stack([a[:, 0], a[:, 1], a[:, 2], a[:, 4], on, on * a[:, 3]], 1)


def decode(y: np.ndarray) -> np.ndarray:
    on = y[:, 4] > 0.5
    power = np.where(on, (y[:, 5] / np.maximum(y[:, 4], 1e-6)).clip(0, 1), -1.0)
    return np.stack([y[:, 0], y[:, 1], y[:, 2], power, y[:, 3]], 1).clip(-1, 1)


def tree_team(tree: DecisionTreeRegressor, diag: float, noise: float = 0.0):
    def act(obs):
        f = features(obs, diag).reshape(-1, len(NAMES)).cpu().numpy()
        out = torch.as_tensor(decode(tree.predict(f)), dtype=torch.float32, device=obs.device).reshape(*obs.shape[:-1], 5)
        return (out + noise * torch.randn_like(out)).clamp(-1, 1)
    return act


@torch.no_grad()
def rollout(bm, acting, opponent, teacher, every: int = 3):
    """One game per env, team 0 acts; returns (features, teacher labels) of team 0's visited states."""
    n, diag = bm.n, bm.diag
    obs, xs, ys = bm.reset(), [], []
    for t in range(round(bm.max_time / bm.dt)):
        mine = obs[:, :n]
        if t % every == 0:
            xs.append(features(mine, diag).reshape(-1, len(NAMES)))
            ys.append(teacher(mine).reshape(-1, 5))
        obs = bm.step(torch.cat([acting(mine), opponent(obs[:, n:])], 1))[0]
    return torch.cat(xs).numpy(), torch.cat(ys).numpy()


def distill(teacher, n, depth, iters, games, game_time, noise=0.2, seed=0, every=3):
    torch.manual_seed(seed)
    bm = BatchedMatch(n, games, "cpu", max_game_time=game_time, terminate_on_goal=False, p_random=0.5)
    scripted = BOTS["scripted"](bm)
    half = games // 2
    jitter = lambda a: (a + noise * torch.randn_like(a)).clamp(-1, 1)
    opponent = lambda o: torch.cat([jitter(teacher(o[:half])), scripted(o[half:])])
    X, Y, acting, tree = [], [], lambda o: jitter(teacher(o)), None
    for it in range(iters):
        x, y = rollout(bm, acting, opponent, teacher, every)
        X.append(x), Y.append(y)
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20, random_state=seed).fit(np.concatenate(X), encode(np.concatenate(Y)))
        acting = tree_team(tree, bm.diag, noise)
        print(f"depth {depth} iter {it}: {sum(map(len, X))} samples, fit R2 {tree.score(x, encode(y)):.3f}", flush=True)
    return tree


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/marl/g3_league_s0/model.pt")
    p.add_argument("--depths", type=int, nargs="+", default=[4, 6, 8, 12])
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--games", type=int, default=128)
    p.add_argument("--eval-games", type=int, default=128)
    p.add_argument("--game-time", type=float, default=60.0)
    p.add_argument("--out", default="runs/eval/distill.csv")
    a = p.parse_args()
    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    n, teacher = ckpt["team_size"], torch_team(ckpt, "cpu", deterministic=True)
    noisy_teacher, noise = torch_team(ckpt, "cpu"), ckpt["log_std"].exp().item() if ckpt["log_std"].numel() == 1 else ckpt["log_std"].exp().mean().item()
    probe = BatchedMatch(n, 1, "cpu")
    diag, scripted = probe.diag, BOTS["scripted"](BatchedMatch(n, a.eval_games, "cpu", max_game_time=a.game_time, terminate_on_goal=False, p_random=0.0))
    ev = lambda f, g: play_games(f, g, n, a.eval_games, a.game_time, "cpu", seed=1)
    base = ev(noisy_teacher, scripted)
    print("teacher vs scripted", base, flush=True)
    rows, best = [], (-1, None, None)
    for depth in a.depths:
        tree = distill(teacher, n, depth, a.iters, a.games, a.game_time, noise)
        fn = tree_team(tree, diag, noise)
        vs_s, vs_t = ev(fn, scripted), ev(fn, noisy_teacher)
        rows.append({"depth": depth, "leaves": tree.get_n_leaves(), "tree_vs_scripted": vs_s["score"], "tree_vs_scripted_se": vs_s["score_se"],
                     "tree_vs_teacher": vs_t["score"], "tree_vs_teacher_se": vs_t["score_se"], "teacher_vs_scripted": base["score"],
                     "goals_for_vs_scripted": vs_s["goals_for"], "goals_against_vs_scripted": vs_s["goals_against"]})
        print(rows[-1], flush=True)
        if vs_s["score"] > best[0]:
            best = (vs_s["score"], depth, tree)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    _, depth, tree = best
    (out.parent / "distill_tree.txt").write_text(export_text(tree, feature_names=NAMES, decimals=2))
    with open(out.parent / "distill_tree.pkl", "wb") as f:
        pickle.dump({"tree": tree, "features": NAMES, "depth": depth, "team_size": n}, f)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

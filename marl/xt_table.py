"""Possession-aware threat table for --xt-shaping: the empirical discounted goal difference (reward units) from each
(state, x bin, |y| bin) cell of env.batched._xt, averaged over games between the given teams.
python -m marl.xt_table --rules real --out runs/marl/xt_real4.npy --teams pro_possession,pro_direct,R6=path.pt,..."""
import argparse

import numpy as np
import torch

from env.batched import PRESETS, REWARDS, BatchedMatch
from marl.gpu_eval import random_team, torch_team
from marl.suite import bot

SHAPE = (7, 12, 3)


def team(spec):
    if "=" in spec:
        return torch_team(torch.load(spec.split("=")[1], weights_only=False), "cuda")
    return random_team if spec == "random" else bot(spec)


@torch.no_grad()
def collect(a, b, n, games, seconds, rules, gamma, seed=0):
    """Sums and counts per cell of the discounted goal difference, a as team 0 and b as team 1."""
    torch.manual_seed(seed)
    cells = int(np.prod(SHAPE))
    bm = BatchedMatch(n, games, "cuda", max_game_time=seconds, terminate_on_goal=False, p_random=0.0, rules=rules,
                      reward_weights={"xt": 1.0}, xt_table=np.arange(cells, dtype=np.float32).reshape(SHAPE))
    a, b = (t(bm) if getattr(t, "needs_bm", False) else t for t in (a, b))
    obs = bm.reset()
    act = torch.zeros(games, 2 * n, 5, device=bm.dev)
    cell, goal = [], []
    for _ in range(round(seconds / bm.dt)):
        cell.append(bm._xt()[:, [0, n]].long())  # (B, 2): team 0 and team 1 views
        act[:, :n], act[:, n:] = a(obs[:, :n]), b(obs[:, n:])
        obs, _, _, _, info = bm.step(act)
        goal.append(info["goal"].float())  # +1: team 0 scored
    cell, goal = torch.stack(cell), torch.stack(goal)  # (T, B, 2), (T, B)
    ret, g = torch.zeros_like(goal), torch.zeros(games, device=bm.dev)
    for t in reversed(range(len(goal))):
        g = REWARDS["goal"] * goal[t] + gamma * g
        ret[t] = g
    s, c = torch.zeros(cells, device=bm.dev), torch.zeros(cells, device=bm.dev)
    for side, sign in ((0, 1.0), (1, -1.0)):
        s.index_add_(0, cell[..., side].flatten(), sign * ret.flatten())
        c.index_add_(0, cell[..., side].flatten(), torch.ones_like(ret).flatten())
    return s.cpu().numpy(), c.cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teams", required=True, help="comma-separated bots, 'random' or LABEL=checkpoint.pt; all pairs play")
    p.add_argument("--rules", default="real")
    p.add_argument("--out", required=True)
    p.add_argument("--games", type=int, default=2048)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--team-size", type=int, default=4)
    args = p.parse_args()
    specs = args.teams.split(",")
    S, C = 0, 0
    for i, x in enumerate(specs):
        for y in specs[i:]:
            s, c = collect(team(x), team(y), args.team_size, args.games, args.seconds, PRESETS[args.rules], args.gamma, seed=i)
            S, C = S + s, C + c
            print(f"{x.split('=')[0]} vs {y.split('=')[0]}: {c.sum() / 2:.0f} steps", flush=True)
    v = (S / np.maximum(C, 1)).reshape(SHAPE)
    v = np.where(C.reshape(SHAPE) >= 200, v, 0.0)  # rare cells: no signal
    v[4] = 0.0  # neutral (kickoff) states
    np.save(args.out, v.astype(np.float32))
    np.set_printoptions(precision=2, suppress=True, linewidth=150)
    print(v[..., 0])


if __name__ == "__main__":
    main()

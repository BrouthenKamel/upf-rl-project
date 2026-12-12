"""Do goals come from set pieces? For each goal: did the scoring team score within `window` s of its own set piece
(kickoff, throw-in, corner, goal kick) before the other team held the ball, and which kind? Compared with the share of
game time each team spends in such windows (the base rate a goal would have by chance).
    python -m marl.eval.setpieces --a runs/marl/r7/model.pt --b pro_possession --rules real5
"""
import argparse
from collections import Counter

import torch

from env.batched import PRESETS, BatchedMatch
from gameai.batched_bots import BOTS
from marl.gpu_eval import torch_team

KINDS = ("kickoff", "throw-in", "corner", "goal kick")


def _team(spec, bm, device):
    if spec in BOTS:
        return BOTS[spec](bm)
    return torch_team(torch.load(spec, weights_only=False), device, True, bm=bm)


def _kind(bm, ball):
    x, y = ball[:, 0], ball[:, 1]
    centre = ((x - bm.L / 2).abs() < 1.0) & ((y - bm.W / 2).abs() < 1.0)
    corner = ((x < 3.5) | (x > bm.L - 3.5)) & ((y < 3.5) | (y > bm.W - 3.5))
    goal_kick = ((x - 0.1 * bm.L).abs() < 0.5) | ((x - 0.9 * bm.L).abs() < 0.5)
    return torch.where(centre, 0, torch.where(corner, 2, torch.where(goal_kick, 3, 1)))


def measure(a, b, rules, games=128, seconds=300.0, window=10.0, device="cuda"):
    bm = BatchedMatch(4, games, device, max_game_time=seconds + 1, terminate_on_goal=False, p_random=0.0, rules=rules)
    n, fa, fb = bm.n, _team(a, bm, device), _team(b, bm, device)
    obs = bm.reset()
    last_t = torch.full((games, 2), -1e9, device=device)  # start time of each team's last set piece
    last_k = torch.zeros(games, 2, dtype=torch.long, device=device)
    prev_rst = torch.full((games,), -1, dtype=torch.long, device=device)
    goals, in_window, time_in = Counter(), Counter(), torch.zeros(2, device=device)
    rows = torch.arange(games, device=device)
    with torch.no_grad():
        for _ in range(round(seconds / bm.dt)):
            new = (bm.restart >= 0) & ((bm.restart != prev_rst) | (bm.restart_t == bm.time))
            if new.any():
                t = bm.restart.clamp(min=0)
                last_t[rows[new], t[new]] = bm.time[new].float()
                last_k[rows[new], t[new]] = _kind(bm, bm.ball)[new]
            prev_rst = bm.restart.clone()
            obs, _, _, _, info = bm.step(torch.cat([fa(obs[:, :n]), fb(obs[:, n:])], 1))
            owner_team = torch.where(bm.owner >= 0, (bm.owner >= n).long(), -1)
            for s in (0, 1):  # the other team held the ball: the set piece's attack is over
                last_t[:, s] = torch.where(owner_team == 1 - s, -1e9, last_t[:, s])
            live = bm.time[:, None].float() - last_t < window
            time_in += live.float().sum(0) * bm.dt
            g = info["goal"]
            for s, sign in ((0, 1), (1, -1)):
                for i in torch.nonzero(g == sign).flatten().tolist():
                    goals[s] += 1
                    if live[i, s]:
                        in_window[(s, KINDS[last_k[i, s]])] += 1
    total = games * seconds
    return goals, in_window, (time_in / total).tolist(), games


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--rules", default="real6")
    p.add_argument("--games", type=int, default=128)
    p.add_argument("--seconds", type=float, default=300.0)
    p.add_argument("--window", type=float, default=10.0)
    p.add_argument("--device", default="cuda")
    x = p.parse_args()
    goals, win, share, g = measure(x.a, x.b, PRESETS[x.rules], x.games, x.seconds, x.window, x.device)
    for s, name in ((0, x.a), (1, x.b)):
        k = {kind: win[(s, kind)] for kind in KINDS if win[(s, kind)]}
        tot = sum(k.values())
        print(f"{name.split('/')[-2] if '/' in name else name}: {goals[s] / g:.2f} goals/game; "
              f"{tot / max(goals[s], 1):.0%} within {x.window:.0f} s of an own set piece {k} "
              f"(base rate: {share[s]:.0%} of game time)")


if __name__ == "__main__":
    main()

"""Held-out evaluation suite: checkpoints vs fixed scripted opponents (+ random, + optional frozen champions), on the GPU.

python -m marl.suite --ckpt runs/marl/X/pool/snap_*.pt --games 512 --out suite.csv [--champions old.pt ...]

Behaviour metrics (ours, averaged over games): possession = share of steps whose last toucher is ours, spread = mean pairwise
distance between our field players / pitch length, shots = kicks per game whose resulting ball velocity, extrapolated
in a straight line, crosses the opponent goal line inside the goal mouth, ball_dist = our closest player to the ball / pitch length.
HELD_OUT is the fixed benchmark; training code must never sample opponents from it.
"""
import argparse
import csv
from functools import partial

import torch

from env.batched import BatchedMatch
from gameai.batched_bots import BOTS
from marl.gpu_eval import random_team, torch_team

HELD_OUT = {  # name -> (bot, knobs); version the suite by changing names, never by editing a level
    "scripted_l1": ("scripted", {"speed": 0.8}),
    "scripted_l2": ("scripted", {}),
    "scripted_l3": ("scripted", {"speed": 1.0, "shoot_range": 0.6, "dribble_power": 0.5}),
    "random": None,
}


def _shots(bm, kicked, ours):
    """Per game: number of our kicks (kicked (B, P) bool) whose ball velocity heads into the opponent goal mouth."""
    vx, vy = bm.bvel[:, 0], bm.bvel[:, 1]
    dx = torch.where(ours == 0, bm.L - bm.ball[:, 0], -bm.ball[:, 0])
    y = bm.ball[:, 1] + vy * dx / torch.where(vx == 0, 1e-6, vx)
    on_target = (dx * vx > 0) & (y > bm.goal_lo) & (y < bm.goal_hi)
    mine = kicked & (bm.team[None] == ours[:, None])
    return (mine.any(1) & on_target).float()


@torch.no_grad()
def play_suite(team, opponent, team_size, games=512, game_time=60.0, device="cuda", seed=0) -> dict:
    """`team` vs `opponent` (opponent: fn(bm) -> team fn, or a team fn): play_games metrics plus behaviour metrics."""
    torch.manual_seed(seed)
    bm = BatchedMatch(team_size, games, device, max_game_time=game_time, terminate_on_goal=False, p_random=0.0)
    if bm.dev.type == "cuda":
        bm.capture()
    n, dev = team_size, bm.dev
    other = opponent(bm) if getattr(opponent, "needs_bm", False) else opponent
    obs = bm.reset()
    flip = torch.arange(games, device=dev) % 2 == 1
    ours = flip.long()
    ev, od = torch.nonzero(~flip).squeeze(-1), torch.nonzero(flip).squeeze(-1)
    act = torch.zeros(games, 2 * n, 5, device=dev)
    mine_idx = ours[:, None] * n + torch.arange(n, device=dev)  # (B, n) our players
    field = mine_idx[:, int(n > 1):]
    gather = lambda x: torch.gather(x, 1, mine_idx[..., None].expand(-1, -1, 2))
    steps = round(game_time / bm.dt)
    poss = spread = dist = shots = torch.zeros(games, device=dev)
    for _ in range(steps):
        a = team(torch.cat([obs[ev, :n], obs[od, n:]]))
        b = other(torch.cat([obs[ev, n:], obs[od, :n]]))
        act[ev, :n], act[od, n:] = a[: len(ev)], a[len(ev):]
        act[ev, n:], act[od, :n] = b[: len(ev)], b[len(ev):]
        prev_kick = bm.last_kick.clone()
        obs, _, _, _, info = bm.step(act)
        shots = shots + _shots(bm, bm.last_kick != prev_kick, ours)
        t = bm.toucher
        poss = poss + ((t >= 0) & (bm.team[t.clamp(min=0)] == ours)).float()
        dist = dist + (gather(bm.pos) - bm.ball[:, None]).norm(dim=-1).min(1).values
        if field.shape[1] > 1:
            fp = torch.gather(bm.pos, 1, field[..., None].expand(-1, -1, 2))
            d = torch.cdist(fp, fp)
            k = field.shape[1]
            spread = spread + d.sum((1, 2)) / (k * (k - 1))
    assert bool(info["done"].all())
    score, passes = info["episode"]["score"], info["episode"]["team_passes"]
    mine = torch.where(flip, score[:, 1], score[:, 0]).float()
    theirs = torch.where(flip, score[:, 0], score[:, 1]).float()
    my_passes = torch.where(flip, passes[:, 1], passes[:, 0]).float()
    result = (mine > theirs).float() + 0.5 * (mine == theirs).float()
    return {"win": (mine > theirs).float().mean().item(), "draw": (mine == theirs).float().mean().item(),
            "loss": (mine < theirs).float().mean().item(), "goals_for": mine.mean().item(),
            "goals_against": theirs.mean().item(), "passes": my_passes.mean().item(), "score": result.mean().item(),
            "score_se": (result.std() / games ** 0.5).item(),
            "possession": (poss / steps).mean().item(), "spread": (spread / steps / bm.L).mean().item(),
            "shots": shots.mean().item(), "ball_dist": (dist / steps / bm.L).mean().item()}


def bot(name, **knobs):
    f = partial(BOTS[name], **knobs)
    f.needs_bm = True
    return f


def opponents(champions=(), device="cuda"):
    """name -> opponent for play_suite."""
    out = {k: (random_team if v is None else bot(v[0], **v[1])) for k, v in HELD_OUT.items()}
    for path in champions:
        out[f"champion:{path}"] = torch_team(torch.load(path, weights_only=False), device)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--champions", nargs="*", default=[])
    p.add_argument("--team-size", type=int, help="override the checkpoint's team size (entity networks play any size)")
    p.add_argument("--games", type=int, default=512)
    p.add_argument("--game-time", type=float, default=60.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    opps = opponents(args.champions, args.device)
    rows = []
    for path in args.ckpt:
        ck = torch.load(path, weights_only=False)
        team = torch_team(ck, args.device)
        for name, opp in opps.items():
            n = args.team_size or ck["team_size"]
            r = play_suite(team, opp, n, args.games, args.game_time, args.device)
            rows.append({"ckpt": path, "team_size": n, "opponent": name, **r})
            print(f"{path} vs {name}: " + " ".join(f"{k} {v:.3f}" for k, v in r.items()))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

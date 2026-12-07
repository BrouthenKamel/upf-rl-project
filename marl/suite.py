"""Held-out evaluation suite: checkpoints vs fixed scripted opponents (+ random, + optional frozen champions), on the GPU.

python -m marl.suite --ckpt runs/marl/X/pool/snap_*.pt --games 512 --out suite.csv [--champions old.pt ...]

Behaviour metrics: marl.metrics. Rules: the checkpoint's training rules unless rule flags are given.
HELD_OUT is the fixed benchmark; training code must never sample opponents from it.
"""
import argparse
import csv
from functools import partial

import torch

from gameai.batched_bots import BOTS
from marl.gpu_eval import add_rule_args, play_games, random_team, rules_from, torch_team

HELD_OUT = {  # name -> (bot, knobs); version the suite by changing names, never by editing a level
    "scripted_l1": ("scripted", {"speed": 0.8}),
    "scripted_l2": ("scripted", {}),
    "scripted_l3": ("scripted", {"speed": 1.0, "shoot_range": 0.6, "dribble_power": 0.5}),
    "tactical": ("tactical", {}),
    "random": None,
}


def play_suite(team, opponent, team_size, games=512, game_time=60.0, device="cuda", seed=0, rules=None) -> dict:
    """`team` vs `opponent` (a team fn, or a bot factory fn(bm) with `needs_bm`): results plus football metrics."""
    return play_games(team, opponent, team_size, games, game_time, device, seed, rules, metrics=True)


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
    add_rule_args(p)
    args = p.parse_args()

    opps = opponents(args.champions, args.device)
    rows = []
    for path in args.ckpt:
        ck = torch.load(path, weights_only=False)
        team = torch_team(ck, args.device)
        for name, opp in opps.items():
            n = args.team_size or ck["team_size"]
            rules = rules_from(args) or ck.get("rules", {})
            r = play_suite(team, opp, n, args.games, args.game_time, args.device, rules=rules)
            rows.append({"ckpt": path, "team_size": n, "rules": rules, "opponent": name, **r})
            print(f"{path} vs {name}: " + " ".join(f"{k} {v:.3f}" for k, v in r.items()))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

"""Each checkpoint against the four pro teams, an optional frozen reference and itself, with behaviour metrics.

    python -m marl.eval.bots --rules real6 --game-time 600 --deterministic --out runs/ablate/x.csv x=runs/marl/x/model.pt [--ref ATK=path]
"""
import argparse
import csv
from pathlib import Path

import torch

from env.batched import PRESETS
from gameai.batched_bots import TRAIN_BOTS
from marl.gpu_eval import _match, fit, play_games, torch_team
from marl.eval.suite import bot

KEYS = ["score", "win", "draw", "loss", "goals_for", "goals_against", "control", "full_power", "pass_ok", "pass_att", "touch_balance",
        "touchers", "shots", "box_shot_share", "shot_dist", "goal_dist"]


def carried(me, opp, rules, n=4, games=256, game_time=180.0):
    """Share of `me`'s goals scored while one of its players still held the ball (walked in, not shot)."""
    bm = _match(n, games, game_time, "cuda", rules)
    me, opp = (t(bm) if getattr(t, "needs_bm", False) else t for t in (me, opp))
    torch.manual_seed(0)
    obs, act = bm.reset(), None
    car = tot = 0
    with torch.no_grad():
        for _ in range(int(game_time / bm.dt)):
            a, b = me(obs[:, :n]), opp(obs[:, n:])
            act = torch.cat([fit(a, bm.act_dim), fit(b, bm.act_dim)], 1)
            held = bm.owner.clone()
            obs, _, _, _, info = bm.step(act)
            g = info["goal"] == 1
            car += int((g & (held >= 0)).sum())
            tot += int(g.sum())
    return car / max(1, tot)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="label=checkpoint")
    p.add_argument("--rules", default="real6")
    p.add_argument("--ref", default=None, help="label=checkpoint of a frozen reference opponent")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--game-time", type=float, default=180.0)
    p.add_argument("--deterministic", action="store_true", help="checkpoints play their mode")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    cks = {s.split("=")[0]: torch.load(s.split("=")[1], weights_only=False) for s in a.runs}
    rules = {**PRESETS[a.rules], "pass_assist": max(c["rules"].get("pass_assist", 0.0) for c in cks.values())}  # others pad -1
    load = lambda path: torch_team(torch.load(path, weights_only=False), "cuda", a.deterministic)
    ref = {a.ref.split("=")[0]: load(a.ref.split("=")[1])} if a.ref else {}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["team", "opp"] + KEYS + ["carried"])
        for lab, ck in cks.items():
            me = torch_team(ck, "cuda", a.deterministic)
            opps = {**{o: bot(o) for o in TRAIN_BOTS}, **ref, "self": me}
            for o, opp in opps.items():
                r = play_games(me, opp, 4, games=a.games, game_time=a.game_time, device="cuda", seed=9, rules=rules, metrics=True)
                c = carried(me, opp, rules, game_time=a.game_time) if o in ("pro_direct", "self") else float("nan")
                row = [lab, o] + [f"{r[k]:.3f}" for k in KEYS] + [f"{c:.3f}"]
                w.writerow(row)
                f.flush()
                print(",".join(row), flush=True)


if __name__ == "__main__":
    main()

"""Head-to-head round robin between checkpoints in long games, with a Bradley-Terry Elo.

    python -m marl.eval.crossplay --out runs/ablate/cross.csv a=path b=path c=path
"""
import argparse
import csv
import itertools

import torch

from env.batched import PRESETS
from marl.gpu_eval import play_games, torch_team
from marl.eval.tournament import elo


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("teams", nargs="+", help="label=checkpoint")
    p.add_argument("--rules", default="real6")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--game-time", type=float, default=180.0)
    p.add_argument("--deterministic", action="store_true", help="checkpoints play their mode")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    cks = {s.split("=")[0]: torch.load(s.split("=")[1], weights_only=False) for s in a.teams}
    teams = {k: torch_team(c, "cuda", a.deterministic) for k, c in cks.items()}
    rules = {**PRESETS[a.rules], "pass_assist": max(c["rules"].get("pass_assist", 0.0) for c in cks.values())}  # others pad -1
    names, results = list(teams), []
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "score", "goals_a", "goals_b"])
        for x, y in itertools.combinations(names, 2):
            r = play_games(teams[x], teams[y], 4, games=a.games, game_time=a.game_time, device="cuda", seed=5,
                           rules=rules)
            results.append((x, y, r["score"], a.games))
            w.writerow([x, y, f"{r['score']:.3f}", f"{r['goals_for']:.3f}", f"{r['goals_against']:.3f}"])
            print(x, y, f"{r['score']:.3f}", flush=True)
        for n, e in sorted(elo(names, results).items(), key=lambda t: -t[1]):
            w.writerow(["elo", n, f"{e:.0f}", "", ""])
            print("elo", n, f"{e:.0f}")


if __name__ == "__main__":
    main()

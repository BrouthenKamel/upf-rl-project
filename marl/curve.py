"""Learning curves of a self-play run against fixed references, computed offline from its snapshots.

python -m marl.curve --run runs/marl/sp3_s0 --every 4 --games 20 --out runs/marl/sp3_s0/curve.csv
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import torch

from gameai.scripted_team import make_scripted_team
from marl.match import head_to_head, make_match_env, neural_team, random_team


def _eval(job):
    path, games = job
    ck = torch.load(path, weights_only=False)
    n = ck["team_size"]
    me = neural_team(ck, deterministic=False)
    vs_s = head_to_head(me, make_scripted_team(make_match_env(n)), n, games=games, seed=80_000)
    vs_r = head_to_head(me, random_team(2), n, games=games // 2, seed=90_000)
    return int(Path(path).stem.split("_")[1]), vs_s, vs_r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--every", type=int, default=4, help="evaluate every k-th snapshot")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    snaps = sorted(Path(args.run, "pool").glob("snap_*.pt"))
    picks = snaps[:: args.every] + ([snaps[-1]] if (len(snaps) - 1) % args.every else [])
    with Pool(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = pool.map(_eval, [(str(s), args.games) for s in picks])
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "scripted_score", "scripted_win", "scripted_draw", "scripted_gf", "scripted_ga", "passes",
                    "random_score", "random_gf", "random_ga"])
        for step, s, r in sorted(rows):
            w.writerow([step, s["score"], s["win"], s["draw"], s["goals_for"], s["goals_against"], s["passes"],
                        r["score"], r["goals_for"], r["goals_against"]])
    print(f"wrote {args.out} ({len(rows)} snapshots)")


if __name__ == "__main__":
    main()

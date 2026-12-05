"""Final policy of each self-play run against the scripted and random teams (60 s games, sides alternate).

python -m marl.final_eval --runs runs/marl/sp3_s0 runs/marl/sp5_curr_s0 --games 60 --out runs/marl/final_eval.csv
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from gameai.scripted_team import make_scripted_team
from marl.match import head_to_head, make_match_env, neural_team, random_team

CHUNK = 10  # games per job; jobs use distinct seeds


def _eval(job):
    path, opponent, seed = job
    ck = torch.load(path, weights_only=False)
    n = ck["team_size"]
    other = make_scripted_team(make_match_env(n)) if opponent == "scripted" else random_team(seed)
    return path, opponent, head_to_head(neural_team(ck, deterministic=False), other, n, games=CHUNK, seed=seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--games", type=int, default=60)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    finals = {run: str(sorted(Path(run, "pool").glob("snap_*.pt"))[-1]) for run in args.runs}
    jobs = [(path, opp, 200_000 + 1000 * k) for path in finals.values() for opp in ("scripted", "random")
            for k in range(args.games // CHUNK)]
    with Pool(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        results = pool.map(_eval, jobs)
    keys = ("score", "win", "draw", "loss", "goals_for", "goals_against", "passes")
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "opponent", "games", *keys, "score_se"])
        for run, path in finals.items():
            for opp in ("scripted", "random"):
                rs = [r for p_, o, r in results if p_ == path and o == opp]
                scores = np.array([r["score"] for r in rs])
                row = [np.mean([r[k] for r in rs]) for k in keys]
                w.writerow([Path(run).name, int(Path(path).stem.split("_")[1]), opp, CHUNK * len(rs),
                            *np.round(row, 3), round(scores.std(ddof=1) / np.sqrt(len(rs)), 3)])
    print(open(args.out).read())


if __name__ == "__main__":
    main()

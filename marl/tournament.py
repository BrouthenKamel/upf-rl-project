"""Round-robin tournament between self-play snapshots (from one or more runs) and fixed references, with
Bradley-Terry Elo ratings anchored at the random team = 0.

python -m marl.tournament --runs runs/marl/sp3_s0 runs/marl/sp3_naive_s0 --per-run 8 --out runs/marl/elo3.csv
"""
import argparse
import csv
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from gameai.scripted_team import make_scripted_team
from marl.match import head_to_head, make_match_env, neural_team, random_team


def snapshots(run: Path, k: int):
    files = sorted((run / "pool").glob("snap_*.pt"))
    picks = [files[i] for i in np.unique(np.linspace(0, len(files) - 1, k).round().astype(int))]
    return [(f"{run.name}@{int(f.stem.split('_')[1]) / 1e6:.1f}M", f) for f in picks]


def build(entry, team_size):
    name, src = entry
    if src == "random":
        return random_team(1)
    if src == "scripted":
        return make_scripted_team(make_match_env(team_size))
    return neural_team(torch.load(src, weights_only=False), deterministic=False)  # deterministic play makes kickoff games repeat


def _match(job):
    (a, b), team_size, games = job
    return a[0], b[0], head_to_head(build(a, team_size), build(b, team_size), team_size, games=games, seed=70_000)


def elo(names, results, iters=2000):
    """Bradley-Terry fit on (a, b, score of a in [0,1], games); returns Elo with names[0] fixed at 0."""
    idx = {n: i for i, n in enumerate(names)}
    r = np.zeros(len(names))
    for _ in range(iters):  # gradient ascent on the log-likelihood, in Elo units
        g = np.zeros_like(r)
        for a, b, s, n in results:
            p = 1 / (1 + 10 ** ((r[idx[b]] - r[idx[a]]) / 400))
            g[idx[a]] += n * (s - p)
            g[idx[b]] -= n * (s - p)
        r += 4.0 * g / max(1, len(results))
        r -= r[0]
    return dict(zip(names, r))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--per-run", type=int, default=8)
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    team_size = torch.load(next(Path(args.runs[0]).glob("pool/snap_*.pt")), weights_only=False)["team_size"]
    entries = [("random", "random"), ("scripted", "scripted")]
    for run in args.runs:
        entries += snapshots(Path(run), args.per_run)
    jobs = [(pair, team_size, args.games) for pair in itertools.combinations(entries, 2)]
    with Pool(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        played = pool.map(_match, jobs)
    results = [(a, b, h["score"], args.games) for a, b, h in played]
    ratings = elo([e[0] for e in entries], results)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player", "elo", "score_vs_scripted", "goal_diff_vs_scripted"])
        vs_scripted = {(b if a == "scripted" else a): (h, a == "scripted") for a, b, h in played if "scripted" in (a, b)}
        for name, _ in entries:
            h, flipped = vs_scripted.get(name, (None, False))
            sc = "" if h is None else (1 - h["score"] if flipped else h["score"])
            gd = "" if h is None else (h["goals_against"] - h["goals_for"] if flipped else h["goals_for"] - h["goals_against"])
            w.writerow([name, f"{ratings[name]:.0f}", sc, gd])
            print(f"{name:28s} elo {ratings[name]:6.0f}  vs scripted {sc}")
    with open(args.out.replace(".csv", "_matches.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "score_a", "goals_a", "goals_b", "passes_a"])
        for a, b, h in played:
            w.writerow([a, b, h["score"], h["goals_for"], h["goals_against"], h["passes"]])


if __name__ == "__main__":
    main()

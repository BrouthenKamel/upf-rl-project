"""Seed-aggregated training scores of GPU self-play runs: the mean of the last --last evaluations (vs the scripted
team, 256 games each) up to --cap steps, per run, then mean ± std over the seeds of each configuration (run name
without the _s<seed> suffix).

python -m marl.eval.summarize --runs runs/marl/g3_*_s* --cap 130e6
"""
import argparse
import re
from collections import defaultdict

import numpy as np

from rl.analysis.curves import load


def run_score(run, cap, last, tag="eval/scripted_score"):
    s, v = load(run, tag)
    keep = s <= cap
    return (float(np.mean(v[keep][-last:])), float(s[keep][-1])) if keep.any() else (np.nan, 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--cap", type=float, default=130e6)
    p.add_argument("--last", type=int, default=5)
    args = p.parse_args()
    groups = defaultdict(list)
    for run in sorted(args.runs):
        score, step = run_score(run, args.cap, args.last)
        print(f"{run:40s} {score:.3f} (to {step / 1e6:.0f}M)")
        groups[re.sub(r"_s\d+$", "", run.rstrip("/").split("/")[-1])].append(score)
    print()
    for name, xs in groups.items():
        xs = np.array(xs)
        print(f"{name:30s} {xs.mean():.3f} ± {xs.std():.3f}  (n={len(xs)}: {', '.join(f'{x:.2f}' for x in xs)})")


if __name__ == "__main__":
    main()

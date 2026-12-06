"""How often each striker scores against each defender: the scripted one, one that stands still, one that acts at
random, and any trained defenders. Same held-out episodes for every pair (like selfplay_eval.py, any runs).

python experiments/cross_eval.py --strikers S2=runs/sac/spm5_str_r2 d2ent=runs/sac/d2ent \
    --defenders D2=runs/sac/spm5_def_r2 D3=runs/sac/spm5_def_r3 --out runs/d2_eval.csv
"""
import argparse
import csv

import numpy as np

from rl.common.policy import load_policy
from selfplay_eval import scoring_rate  # experiments/ is on the path when this file is run as a script

p = argparse.ArgumentParser()
p.add_argument("--strikers", nargs="+", required=True, help="LABEL=run_dir")
p.add_argument("--defenders", nargs="*", default=[], help="LABEL=run_dir of trained defenders")
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--seed", type=int, default=123_456, help="held-out seeds, disjoint from training-time eval")
p.add_argument("--out", default="runs/cross_eval.csv")
args = p.parse_args()

rng = np.random.default_rng(0)
defenders = {"programado": "scripted",
             "quieto": lambda obs: np.zeros((len(obs), 5)),
             "aleatorio": lambda obs: rng.uniform(-1, 1, (len(obs), 5))}
defenders.update({label: load_policy(run, "model.pt") for label, run in (d.split("=") for d in args.defenders)})

rows = []
print("% of episodes in which the striker scores")
print(f"{'':>10} " + " ".join(f"{d:>10}" for d in defenders))
for label, run in (s.split("=") for s in args.strikers):
    row = {"striker": label, **{d: scoring_rate(run, fn, args.episodes, args.seed) for d, fn in defenders.items()}}
    rows.append(row)
    print(f"{label:>10} " + " ".join(f"{row[d]:>10.0%}" for d in defenders), flush=True)

with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

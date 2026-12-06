"""Cross-evaluation for experiments/defender_selfplay.sh: how often each striker scores against each defender.

Strikers: S_0 (sac/tr_s0) and S_1..S_n from self-play. Defenders: the scripted one, one that stands still,
one that acts at random, and D_1..D_n from self-play. All on the same held-out episodes.

python experiments/selfplay_eval.py --prefix sp --rounds 3 --episodes 100 --out runs/sp_eval.csv
"""
import argparse
import csv

import numpy as np

from rl.common.evaluate import evaluate
from rl.common.policy import load_policy


def scoring_rate(striker_run, defender, episodes, seed):
    """Fraction of episodes in which the striker scores. `defender` is "scripted" or an act_fn for the defender."""
    if defender == "scripted":
        return evaluate(load_policy(striker_run, "model.pt"), "defender", episodes, seed)["success_rate"]
    # `defend` counts a success for the defender when it does not concede
    return 1.0 - evaluate(defender, "defend", episodes, seed, striker_run=striker_run)["success_rate"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="sp")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=123_456, help="held-out seeds, disjoint from training-time eval")
    p.add_argument("--out", default="runs/sp_eval.csv")
    p.add_argument("--start-striker", default="docs/logs/sac/tr_s0", help="S0, as START_STRIKER in the script")
    args = p.parse_args()

    strikers = {"S0": args.start_striker}
    strikers.update({f"S{k}": f"runs/sac/{args.prefix}_str_r{k}" for k in range(1, args.rounds + 1)})
    rng = np.random.default_rng(0)
    defenders = {"programado": "scripted",
                 "quieto": lambda obs: np.zeros((len(obs), 5)),
                 "aleatorio": lambda obs: rng.uniform(-1, 1, (len(obs), 5))}
    defenders.update({f"D{k}": load_policy(f"runs/sac/{args.prefix}_def_r{k}", "model.pt")
                      for k in range(1, args.rounds + 1)})

    rows = []
    print("% of episodes in which the striker scores")
    print(f"{'':>4} " + " ".join(f"{d:>10}" for d in defenders))
    for s_name, s_run in strikers.items():
        row = {"striker": s_name}
        for d_name, d in defenders.items():
            row[d_name] = scoring_rate(s_run, d, args.episodes, args.seed)
        rows.append(row)
        print(f"{s_name:>4} " + " ".join(f"{row[d]:>10.0%}" for d in defenders), flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

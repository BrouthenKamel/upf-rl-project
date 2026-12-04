"""Evaluate saved policies on a fixed held-out set of episodes. Writes runs/final_eval.csv.

python -m rl.analysis.final_eval --runs runs/sac/final_* runs/ppo/final_* --episodes 500
"""
import argparse
import csv
import json

from rl.common.evaluate import evaluate
from rl.common.policy import load_policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--checkpoint", default="model_best.pt")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=123_456, help="held-out seeds, disjoint from training-time eval")
    p.add_argument("--out", default="runs/final_eval.csv")
    args = p.parse_args()

    rows = []
    for run in args.runs:
        act = load_policy(run, args.checkpoint)
        env_id, env_kwargs = act.config["env_id"], json.loads(act.config.get("eval_env_kwargs") or act.config["env_kwargs"])
        ev = evaluate(act, env_id, args.episodes, args.seed, **env_kwargs)
        algo = run.rstrip("/").split("/")[-2]
        rows.append({"run": run, "algo": algo, "env_id": env_id, "seed": act.config["seed"], **ev})
        print(f"{run}: success {ev['success_rate']:.3f} length {ev['length']:.1f} return {ev['return']:.3f}", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

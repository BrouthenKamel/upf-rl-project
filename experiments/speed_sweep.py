"""Scoring rate of two strikers against the scripted defender at fixed speeds (held-out episodes):
eq_warm_s1 (warm start, trained at the normal speed 0.85) and rob2_s1 (speed drawn at random, range widened down to 0).

python experiments/speed_sweep.py   ->  docs/logs/evals/striker/speed_sweep.csv
"""
import csv

from rl.common.evaluate import evaluate
from rl.common.policy import load_policy

SPEEDS = [0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85]
STRIKERS = {"warm start": "runs/sac/eq_warm_s1", "random speeds": "runs/sac/rob2_s1"}

rows = []
for label, run in STRIKERS.items():
    act = load_policy(run, "model.pt")
    for speed in SPEEDS:
        rate = evaluate(act, "defender", 100, 123_456, defender_speed_range=(speed, speed))["success_rate"]
        rows.append({"striker": label, "speed": speed, "success_rate": rate})
        print(f"{label:>14}  speed {speed:.2f}  {rate:.0%}", flush=True)

with open("docs/logs/evals/striker/speed_sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

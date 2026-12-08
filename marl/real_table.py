"""Final table under the `real` rules: checkpoints vs random, the held-out scripted/tactical bots, the four pro bots and
themselves, 512 games each. python -m marl.real_table [--rules=real2] LABEL=path.pt [...] > table.csv"""
import sys

import torch

from env.batched import PRESETS
from marl.gpu_eval import play_games, random_team, torch_team
from marl.suite import bot

OPP = ["random", "scripted", "tactical", "pro_possession", "pro_direct", "pro_counter", "pro_press"]
K = ["score", "win", "draw", "loss", "goals_for", "goals_against", "box_in", "shots", "near_shots", "shot_dist", "pass_ok", "fwd_pass", "control", "guard", "spread"]
print("team,opponent," + ",".join(K))
args = sys.argv[1:]
rules = PRESETS[args.pop(0).split("=")[1]] if args and args[0].startswith("--rules=") else PRESETS["real"]
for spec in args:
    label, path = spec.split("=")
    me = torch_team(torch.load(path, weights_only=False), "cuda")
    for o in OPP + ["self"]:
        opp = random_team if o == "random" else me if o == "self" else bot(o)
        r = play_games(me, opp, 4, games=512, device="cuda", seed=21, rules=rules, metrics=True)
        print(f"{label},{o}," + ",".join(f"{r.get(k, float('nan')):.3f}" for k in K), flush=True)

"""GPU round-robin between checkpoints, batched bots and the random team: a league table (win 3, draw 1, ties broken
by goal difference, then goals scored) and Bradley-Terry Elo (random = 0).

python -m marl.eval.tournament --ckpts a.pt b.pt --bots pro_possession pro_direct --team-size 4 --games 256 --out elo.csv
python -m marl.eval.tournament --runs runs/marl/sp3_s0 --every 10 --bots pro_possession --out elo.csv
Writes <out> (player, elo, score_vs_ref, goal_diff_vs_ref; ref = the first bot, else random), <out>_table.csv and
<out>_matches.csv.
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch

from marl.gpu_eval import add_rule_args, play_games, random_team, rules_from, torch_team
from marl.eval.suite import bot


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


def league_table(played, games):
    """Rows (team, P, W, D, L, GF, GA, GD, Pts) from round-robin results (a, b, play_games result of a), sorted like a
    football league table: points, then goal difference, then goals scored."""
    rows = {}
    for a, b, h in played:
        w, d, l = (round(h[k] * games) for k in ("win", "draw", "loss"))
        gf, ga = round(h["goals_for"] * games), round(h["goals_against"] * games)
        for team, res in ((a, (w, d, l, gf, ga)), (b, (l, d, w, ga, gf))):
            rows[team] = [x + y for x, y in zip(rows.get(team, [0] * 5), res)]
    table = [(t, w + d + l, w, d, l, gf, ga, gf - ga, 3 * w + d) for t, (w, d, l, gf, ga) in rows.items()]
    return sorted(table, key=lambda r: (-r[8], -r[7], -r[5]))


def write_table(path, table):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pos", "team", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"])
        for i, r in enumerate(table, 1):
            w.writerow([i, *r])


def run_snapshots(run: Path, every: int):
    files = sorted((run / "pool").glob("snap_*.pt"))[::every]
    return [(f"{run.name}@{int(f.stem.split('_')[1]) / 1e6:.1f}M", f) for f in files]


def _name(path: Path) -> str:
    return path.parent.name if path.stem in ("model", "model_best") else path.stem


def entrants(ckpts, runs, every, bots, team_size, device):
    """[(name, loader)] with random first; loader(bm) -> team fn for bots is resolved per match, so entries hold factories."""
    entries = [("random", random_team)]
    entries += [(b, bot(b)) for b in bots]
    named = [(_name(Path(c)), Path(c)) for c in ckpts] + [e for r in runs for e in run_snapshots(Path(r), every)]
    for name, path in named:
        ck = torch.load(path, weights_only=False)
        if ck["team_size"] != team_size:
            assert ck.get("arch") == "entity", f"{path}: team_size {ck['team_size']} != {team_size}"
            name += f"@{ck['team_size']}v{ck['team_size']}"
        entries.append((name, torch_team(ck, device)))
    return entries


def tournament(entries, team_size, games, game_time, device, seed=70_000, rules=None):
    played = []
    for (na, a), (nb, b) in itertools.combinations(entries, 2):
        h = play_games(a, b, team_size, games, game_time, device, seed, rules)
        played.append((na, nb, h))
        print(f"{na} vs {nb}: score {h['score']:.3f}")
    return played


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="*", default=[])
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--bots", nargs="*", default=[])
    p.add_argument("--team-size", type=int)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--game-time", type=float, default=60.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    add_rule_args(p)
    args = p.parse_args()

    first = args.ckpts[0] if args.ckpts else next(Path(args.runs[0]).glob("pool/snap_*.pt"), None) if args.runs else None
    team_size = args.team_size or torch.load(first, weights_only=False)["team_size"]
    entries = entrants(args.ckpts, args.runs, args.every, args.bots, team_size, args.device)
    played = tournament(entries, team_size, args.games, args.game_time, args.device, rules=rules_from(args))
    names = [n for n, _ in entries]
    ratings = elo(names, [(a, b, h["score"], args.games) for a, b, h in played])
    ref = args.bots[0] if args.bots else "random"
    vs_ref = {(b if a == ref else a): (h, a == ref) for a, b, h in played if ref in (a, b)}
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player", "elo", "score_vs_ref", "goal_diff_vs_ref"])
        for name in names:
            h, flipped = vs_ref.get(name, (None, False))
            sc = "" if h is None else (1 - h["score"] if flipped else h["score"])
            gd = "" if h is None else (h["goals_against"] - h["goals_for"] if flipped else h["goals_for"] - h["goals_against"])
            w.writerow([name, f"{ratings[name]:.0f}", sc, gd])
            print(f"{name:28s} elo {ratings[name]:6.0f}  vs {ref} {sc}")
    write_table(args.out.replace(".csv", "_table.csv"), league_table(played, args.games))
    with open(args.out.replace(".csv", "_matches.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "score_a", "goals_a", "goals_b", "passes_a"])
        for a, b, h in played:
            w.writerow([a, b, h["score"], h["goals_for"], h["goals_against"], h["passes"]])


if __name__ == "__main__":
    main()

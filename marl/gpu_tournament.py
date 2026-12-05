"""GPU round-robin between checkpoints, batched bots and the random team, with Bradley-Terry Elo (random = 0).

python -m marl.gpu_tournament --ckpts a.pt b.pt --bots scripted rusher --team-size 3 --games 256 --out elo.csv
python -m marl.gpu_tournament --runs runs/marl/sp3_s0 --every 10 --bots scripted --out elo.csv
Writes <out> (player, elo, score_vs_scripted, goal_diff_vs_scripted) and <out>_matches.csv.
"""
import argparse
import csv
import itertools
from pathlib import Path

import torch

from marl.gpu_eval import play_games, random_team, torch_team
from marl.suite import bot
from marl.tournament import elo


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


def _resolve(team, team_size, device):
    """Bots need geometry from a BatchedMatch; a small throwaway instance provides it."""
    if getattr(team, "needs_bm", False):
        from env.batched import BatchedMatch
        return team(BatchedMatch(team_size, 1, device))
    return team


def tournament(entries, team_size, games, game_time, device, seed=70_000):
    played = []
    for (na, a), (nb, b) in itertools.combinations(entries, 2):
        h = play_games(_resolve(a, team_size, device), _resolve(b, team_size, device), team_size, games, game_time, device, seed)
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
    args = p.parse_args()

    first = args.ckpts[0] if args.ckpts else next(Path(args.runs[0]).glob("pool/snap_*.pt"), None) if args.runs else None
    team_size = args.team_size or torch.load(first, weights_only=False)["team_size"]
    entries = entrants(args.ckpts, args.runs, args.every, args.bots, team_size, args.device)
    played = tournament(entries, team_size, args.games, args.game_time, args.device)
    names = [n for n, _ in entries]
    ratings = elo(names, [(a, b, h["score"], args.games) for a, b, h in played])
    vs_scripted = {(b if a == "scripted" else a): (h, a == "scripted") for a, b, h in played if "scripted" in (a, b)}
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player", "elo", "score_vs_scripted", "goal_diff_vs_scripted"])
        for name in names:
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

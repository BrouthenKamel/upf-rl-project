"""Round-robin between checkpoints, scripted teams and the random team: a league table (win 3, draw 1, ties broken
by goal difference, then goals scored) and Bradley-Terry Elo (random = 0).

python -m marl.eval.tournament --ckpts a.pt b.pt --scripted possession direct --team-size 4 --games 256 --out elo.csv
python -m marl.eval.tournament --runs runs/marl/my_run --every 10 --scripted possession --out elo.csv
Writes <out> (player, elo, score_vs_ref, goal_diff_vs_ref; ref = the first scripted team, else random), <out>_table.csv
and <out>_matches.csv. Rules: standard unless --rules / rule flags say otherwise.
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch

from gameai.teams import SCRIPTED_TEAMS
from marl.eval.common import add_play_args, evaluation_rules, team_name
from marl.play import play_games
from marl.policy import load_team, random_team, team_from_checkpoint


def elo(names, results, iters=2000):
    """Bradley-Terry fit on (a, b, score of a in [0,1], games); returns Elo with names[0] fixed at 0."""
    index = {name: i for i, name in enumerate(names)}
    rating, played = np.zeros(len(names)), np.zeros(len(names))
    for a, b, _, games in results:
        played[index[a]] += games
        played[index[b]] += games
    for _ in range(iters):  # gradient ascent on the log-likelihood, in Elo units, each player's step scaled by its games
        gradient = np.zeros_like(rating)
        for a, b, score, games in results:
            expected = 1 / (1 + 10 ** ((rating[index[b]] - rating[index[a]]) / 400))
            gradient[index[a]] += games * (score - expected)
            gradient[index[b]] -= games * (score - expected)
        rating += 200.0 * gradient / np.maximum(played, 1)
        rating -= rating[0]
    return dict(zip(names, rating))


def league_table(played, games):
    """Rows (team, P, W, D, L, GF, GA, GD, Pts) from round-robin results (a, b, play_games result of a), sorted like a
    football league table: points, then goal difference, then goals scored."""
    totals = {}
    for a, b, result in played:
        wins, draws, losses = (round(result[k] * games) for k in ("win", "draw", "loss"))
        scored, conceded = round(result["goals_for"] * games), round(result["goals_against"] * games)
        for team, record in ((a, (wins, draws, losses, scored, conceded)), (b, (losses, draws, wins, conceded, scored))):
            totals[team] = [x + y for x, y in zip(totals.get(team, [0] * 5), record)]
    table = [(team, w + d + l, w, d, l, gf, ga, gf - ga, 3 * w + d) for team, (w, d, l, gf, ga) in totals.items()]
    return sorted(table, key=lambda row: (-row[8], -row[7], -row[5]))


def write_table(path, table):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pos", "team", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"])
        for position, row in enumerate(table, 1):
            writer.writerow([position, *row])


def run_snapshots(run: Path, every: int):
    files = sorted((run / "snapshots").glob("snap_*.pt"))[::every]
    return [(f"{run.name}@{int(f.stem.split('_')[1]) / 1e6:.1f}M", f) for f in files]


def entrants(checkpoints, runs, every, scripted, team_size, device, deterministic=False):
    """[(name, team)] with random first, then the scripted teams, checkpoints and run snapshots."""
    entries = [("random", random_team)]
    entries += [(style, load_team(style, device)) for style in scripted]
    named = [(team_name(str(path)), Path(path)) for path in checkpoints]
    named += [entry for run in runs for entry in run_snapshots(Path(run), every)]
    for name, path in named:
        checkpoint = torch.load(path, weights_only=False)
        if checkpoint["team_size"] != team_size:
            assert checkpoint["arch"] == "entity", f"{path}: team_size {checkpoint['team_size']} != {team_size}"
            name += f"@{checkpoint['team_size']}v{checkpoint['team_size']}"
        entries.append((name, team_from_checkpoint(checkpoint, device, deterministic)))
    return entries


def tournament(entries, team_size, games, game_time, device, seed=70_000, rules=None):
    played = []
    for (name_a, team_a), (name_b, team_b) in itertools.combinations(entries, 2):
        result = play_games(team_a, team_b, team_size, games, game_time, device, seed, rules)
        played.append((name_a, name_b, result))
        print(f"{name_a} vs {name_b}: score {result['score']:.3f}")
    return played


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="*", default=[])
    parser.add_argument("--runs", nargs="*", default=[], help="run directories whose snapshots/snap_*.pt snapshots enter")
    parser.add_argument("--every", type=int, default=10, help="every n-th snapshot of a run")
    parser.add_argument("--scripted", nargs="*", default=[], choices=SCRIPTED_TEAMS)
    parser.add_argument("--team-size", type=int)
    parser.add_argument("--out", required=True)
    add_play_args(parser, game_time=60.0)
    args = parser.parse_args(argv)

    first = args.ckpts[0] if args.ckpts else next(Path(args.runs[0]).glob("snapshots/snap_*.pt"), None) if args.runs else None
    team_size = args.team_size or torch.load(first, weights_only=False)["team_size"]
    entries = entrants(args.ckpts, args.runs, args.every, args.scripted, team_size, args.device, args.deterministic)
    played = tournament(entries, team_size, args.games, args.game_time, args.device, rules=evaluation_rules(args))
    names = [name for name, _ in entries]
    ratings = elo(names, [(a, b, result["score"], args.games) for a, b, result in played])
    reference = args.scripted[0] if args.scripted else "random"
    vs_reference = {(b if a == reference else a): (result, a == reference) for a, b, result in played if reference in (a, b)}
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["player", "elo", "score_vs_ref", "goal_diff_vs_ref"])
        for name in names:
            result, flipped = vs_reference.get(name, (None, False))
            score = "" if result is None else (1 - result["score"] if flipped else result["score"])
            goal_diff = "" if result is None else (result["goals_against"] - result["goals_for"] if flipped
                                                   else result["goals_for"] - result["goals_against"])
            writer.writerow([name, f"{ratings[name]:.0f}", score, goal_diff])
            print(f"{name:28s} elo {ratings[name]:6.0f}  vs {reference} {score}")
    write_table(args.out.replace(".csv", "_table.csv"), league_table(played, args.games))
    with open(args.out.replace(".csv", "_matches.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["a", "b", "score_a", "goals_a", "goals_b", "passes_a"])
        for a, b, result in played:
            writer.writerow([a, b, result["score"], result["goals_for"], result["goals_against"], result["passes"]])


if __name__ == "__main__":
    main()

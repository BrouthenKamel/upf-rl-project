"""Head-to-head round robin between teams in long games, with a Bradley-Terry Elo.

    python -m marl.eval.crossplay --out runs/ablate/cross.csv full=docs/logs/ablations/full/model.pt motor=docs/logs/teams/motor_500m/model.pt
A team is label=<checkpoint .pt | scripted style | random>. Rules: standard unless --rules / rule flags say otherwise.
"""
import argparse
import csv
import itertools

from marl.eval.common import add_play_args, evaluation_rules, load_labeled_teams
from marl.eval.tournament import elo
from marl.play import play_games


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("teams", nargs="+", help="label=team")
    parser.add_argument("--team-size", type=int, default=4)
    parser.add_argument("--out", required=True)
    add_play_args(parser)
    args = parser.parse_args(argv)
    teams = load_labeled_teams(args.teams, args.device, args.deterministic)
    rules = evaluation_rules(args)
    results = []
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["a", "b", "score", "goals_a", "goals_b"])
        for label_a, label_b in itertools.combinations(teams, 2):
            result = play_games(teams[label_a], teams[label_b], args.team_size, games=args.games, game_time=args.game_time,
                                device=args.device, seed=5, rules=rules)
            results.append((label_a, label_b, result["score"], args.games))
            writer.writerow([label_a, label_b, f"{result['score']:.3f}", f"{result['goals_for']:.3f}",
                             f"{result['goals_against']:.3f}"])
            print(label_a, label_b, f"{result['score']:.3f}", flush=True)
        for label, rating in sorted(elo(list(teams), results).items(), key=lambda item: -item[1]):
            writer.writerow(["elo", label, f"{rating:.0f}", "", ""])
            print("elo", label, f"{rating:.0f}")


if __name__ == "__main__":
    main()

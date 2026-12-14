"""Each checkpoint against the four scripted teams, an optional frozen reference and itself, with behaviour metrics.

    python -m marl.eval.bots --game-time 600 --deterministic --out x.csv mine=runs/marl/my_team/model.pt [--ref reference=path]
Rules: standard unless --rules / rule flags say otherwise. `carried` is the share of goals scored while a player still
held the ball (walked in instead of shot), measured against the direct scripted team and against itself.
"""
import argparse
import csv
from pathlib import Path

import torch

from gameai.teams import SCRIPTED_TEAMS
from marl.eval.common import add_play_args, evaluation_rules, load_labeled_teams, on_match, parse_labeled
from marl.play import get_match, play_games
from marl.policy import load_team

METRICS = ["score", "win", "draw", "loss", "goals_for", "goals_against", "control", "full_power", "pass_ok", "pass_att",
          "touch_balance", "touchers", "shots", "box_shot_share", "shot_dist", "goal_dist"]
CARRIED_AGAINST = ("direct", "self")


def carried_goal_share(team, opponent, rules, team_size=4, games=256, game_time=180.0, device="cuda"):
    """Share of the team's goals scored while one of its players still held the ball."""
    match = get_match(team_size, games, game_time, device, rules)
    team, opponent = on_match(team, match), on_match(opponent, match)
    torch.manual_seed(0)
    obs = match.reset()
    carried = total = 0
    with torch.no_grad():
        for _ in range(int(game_time / match.dt)):
            actions = torch.cat([team(obs[:, :team_size]), opponent(obs[:, team_size:])], 1)
            held_before = match.owner.clone()
            obs, _, _, _, info = match.step(actions)
            scored = info["goal"] == 1
            carried += int((scored & (held_before >= 0)).sum())
            total += int(scored.sum())
    return carried / max(1, total)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="label=checkpoint")
    parser.add_argument("--ref", default=None, help="label=checkpoint of a frozen reference opponent")
    parser.add_argument("--team-size", type=int, default=4)
    parser.add_argument("--out", required=True)
    add_play_args(parser)
    args = parser.parse_args(argv)
    rules = evaluation_rules(args)
    references = load_labeled_teams([args.ref], args.device, args.deterministic) if args.ref else {}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["team", "opp"] + METRICS + ["carried"])
        for label, path in parse_labeled(args.runs).items():
            team = load_team(path, args.device, args.deterministic)
            opponents = {**{style: load_team(style, args.device) for style in SCRIPTED_TEAMS}, **references, "self": team}
            for opponent_label, opponent in opponents.items():
                result = play_games(team, opponent, args.team_size, games=args.games, game_time=args.game_time, device=args.device,
                                    seed=9, rules=rules, metrics=True)
                carried = (carried_goal_share(team, opponent, rules, args.team_size, game_time=args.game_time, device=args.device)
                           if opponent_label in CARRIED_AGAINST else float("nan"))
                row = [label, opponent_label] + [f"{result[k]:.3f}" for k in METRICS] + [f"{carried:.3f}"]
                writer.writerow(row)
                f.flush()
                print(",".join(row), flush=True)


if __name__ == "__main__":
    main()

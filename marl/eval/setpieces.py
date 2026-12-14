"""Do goals come from set pieces? For each goal: did the scoring team score within `window` s of its own set piece
(kickoff, throw-in, corner, goal kick) before the other team held the ball, and which kind? Compared with the share of
game time each team spends in such windows (the base rate a goal would have by chance).
    python -m marl.eval.setpieces --a docs/logs/teams/staged/model.pt --b possession
A team is a checkpoint .pt or a scripted style. Rules: standard unless --rules / rule flags say otherwise.
"""
import argparse
from collections import Counter

import torch

from env.batched import BatchedMatch
from env.rules import add_rule_args
from marl.eval.common import evaluation_rules, on_match, team_name
from marl.policy import load_team

KINDS = ("kickoff", "throw-in", "corner", "goal kick")


def set_piece_kind(match, ball):
    x, y = ball[:, 0], ball[:, 1]
    centre = ((x - match.L / 2).abs() < 1.0) & ((y - match.W / 2).abs() < 1.0)
    corner = ((x < 3.5) | (x > match.L - 3.5)) & ((y < 3.5) | (y > match.W - 3.5))
    goal_kick = ((x - 0.1 * match.L).abs() < 0.5) | ((x - 0.9 * match.L).abs() < 0.5)
    return torch.where(centre, 0, torch.where(corner, 2, torch.where(goal_kick, 3, 1)))


def measure(team_a, team_b, rules, team_size=4, games=128, seconds=300.0, window=10.0, device="cuda"):
    match = BatchedMatch(team_size, games, device, max_game_time=seconds + 1, terminate_on_goal=False, p_random=0.0, rules=rules)
    n, play_a, play_b = match.n, on_match(team_a, match), on_match(team_b, match)
    obs = match.reset()
    last_t = torch.full((games, 2), -1e9, device=device)  # start time of each team's last set piece
    last_k = torch.zeros(games, 2, dtype=torch.long, device=device)
    prev_rst = torch.full((games,), -1, dtype=torch.long, device=device)
    goals, in_window, time_in = Counter(), Counter(), torch.zeros(2, device=device)
    rows = torch.arange(games, device=device)
    with torch.no_grad():
        for _ in range(round(seconds / match.dt)):
            new = (match.restart >= 0) & ((match.restart != prev_rst) | (match.restart_t == match.time))
            if new.any():
                t = match.restart.clamp(min=0)
                last_t[rows[new], t[new]] = match.time[new].float()
                last_k[rows[new], t[new]] = set_piece_kind(match, match.ball)[new]
            prev_rst = match.restart.clone()
            obs, _, _, _, info = match.step(torch.cat([play_a(obs[:, :n]), play_b(obs[:, n:])], 1))
            owner_team = torch.where(match.owner >= 0, (match.owner >= n).long(), -1)
            for s in (0, 1):  # the other team held the ball: the set piece's attack is over
                last_t[:, s] = torch.where(owner_team == 1 - s, -1e9, last_t[:, s])
            live = match.time[:, None].float() - last_t < window
            time_in += live.float().sum(0) * match.dt
            g = info["goal"]
            for s, sign in ((0, 1), (1, -1)):
                for i in torch.nonzero(g == sign).flatten().tolist():
                    goals[s] += 1
                    if live[i, s]:
                        in_window[(s, KINDS[last_k[i, s]])] += 1
    total = games * seconds
    return goals, in_window, (time_in / total).tolist(), games


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="checkpoint .pt or scripted style")
    parser.add_argument("--b", required=True, help="checkpoint .pt or scripted style")
    parser.add_argument("--team-size", type=int, default=4)
    parser.add_argument("--games", type=int, default=128)
    parser.add_argument("--seconds", type=float, default=300.0)
    parser.add_argument("--window", type=float, default=10.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_rule_args(parser)
    args = parser.parse_args(argv)
    teams = (load_team(args.a, args.device), load_team(args.b, args.device))
    goals, in_window, time_share, games = measure(*teams, evaluation_rules(args), args.team_size, args.games, args.seconds, args.window,
                                                  args.device)
    for side, spec in enumerate((args.a, args.b)):
        kinds = {kind: in_window[(side, kind)] for kind in KINDS if in_window[(side, kind)]}
        print(f"{team_name(spec)}: {goals[side] / games:.2f} goals/game; "
              f"{sum(kinds.values()) / max(goals[side], 1):.0%} within {args.window:.0f} s of an own set piece {kinds} "
              f"(base rate: {time_share[side]:.0%} of game time)")


if __name__ == "__main__":
    main()

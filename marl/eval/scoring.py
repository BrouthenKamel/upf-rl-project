"""Why don't teams score? Two policy-free and one policy diagnostic, under a rule set.

finishing: a lone attacker with the ball at distance d (central or wide) against the keeper of a scripted team whose
           field players are far away; it shoots at once, or carries to 12 m / 8 m first (gameai.controller).
attacks:   how a learned macro-action team's possessions end against a scripted team, and where (tackled while
           carrying, keeper, intercepted pass, after a shot, out of play, goal), plus its shots by zone and outcome.
    python -m marl.eval.scoring --team docs/logs/teams/macro_500m/model.pt --opponent direct
Rules: standard unless --rules / rule flags say otherwise. Learned teams must act through macro-actions.
"""
import argparse
import math
from collections import Counter

import torch

from env.batched import BatchedMatch
from env.rules import add_rule_args
from gameai.controller import controller, controller_for
from gameai.tensor_ops import const, unit, xy
from gameai.teams import Scene, make_team
from marl.eval.common import evaluation_rules, team_name
from marl.nets import MacroDist, build_actor, direction_heads, encoder

def lone_attacker_setup(match, distance, offset, games):
    """Drill bank: our attacker `distance` m from goal (`offset` m off the centre line, side at random) with the ball at
    its feet facing the goal; their keeper on the line; everyone else far away at our end."""
    n, L, W = match.n, match.L, match.W
    pos = torch.zeros(games, match.P, 2, device=match.dev)
    orientation = torch.zeros(games, match.P, device=match.dev)
    for i in range(n):
        pos[:, i] = torch.tensor([4.0 + 2 * i, 4.0 + 3 * i])
        pos[:, n + i] = torch.tensor([6.0 + 2 * i, W - 4.0 - 3 * i])
    y = W / 2 + offset * (torch.rand(games, device=match.dev) * 2 - 1).sign()
    pos[:, 1, 0], pos[:, 1, 1] = L - distance, y
    pos[:, n] = torch.tensor([L - 1.5, W / 2])
    orientation[:, n] = math.pi
    facing = torch.atan2(W / 2 - y, torch.full_like(y, distance))
    orientation[:, 1] = facing
    ball = torch.stack([L - distance + 1.3 * facing.cos(), y + 1.3 * facing.sin()], -1)
    zeros = torch.zeros(games, device=match.dev)
    return pos, orientation, ball, torch.zeros(games, 2, device=match.dev), zeros.long(), zeros + 5.0


def shot_rate(rules, distance, offset, carry_until=99.0, opponent="press", games=1024, device="cuda"):
    """Goal rate of a lone attacker `distance` m out (`offset` m wide) who carries until `carry_until` m out, then shoots."""
    match = BatchedMatch(4, games, device, max_game_time=7.0, terminate_on_goal=False, p_random=0.0, rules=rules)
    match.enable_drills(lone_attacker_setup(match, distance, offset, games), 1)
    match.drill[:] = True
    control, opponent_team, n = controller(match), make_team(match, opponent), match.n
    obs = match.reset()
    scored = torch.zeros(games, dtype=torch.bool, device=device)
    for _ in range(50):
        scene = Scene(match, obs[:, :n])
        too_far = (match.L - scene.pos[..., 0]) > carry_until
        choice = torch.where(scene.flag > 0.7, torch.where(too_far, 2, 3), torch.where(scene.can, 3, 1))
        goal_direction = unit(xy(const(obs, match.L), const(obs, match.W / 2)) - scene.pos)
        ours = control(obs[:, :n], torch.cat([choice[..., None].float(), goal_direction], -1))
        obs, _, _, _, info = match.step(torch.cat([ours, opponent_team(obs[:, n:])], 1))
        scored |= info["goal"] == 1
        match.drill[:] = False  # one attempt per game
    return scored.float().mean().item()


def finishing(rules, opponent="press", games=1024, device="cuda"):
    rates = {}
    for mode, carry_until in (("shoot now", 99.0), ("carry to 12 m", 12.0), ("carry to 8 m", 8.0)):
        for distance in (8, 12, 16, 20, 25, 30):
            for offset in (0.0, 6.0):
                if carry_until < distance or mode == "shoot now":
                    rates[(mode, distance, offset)] = shot_rate(rules, distance, offset, carry_until, opponent, games, device)
    return rates


def shot_distance_band(distance):
    return "<12 m" if distance < 12 else "12-20 m" if distance < 20 else "20-30 m" if distance < 30 else ">30 m"


def attacks(path, opponent, rules, games=512, seconds=180.0, device="cuda"):
    """Counters of how our possessions end, where they end and our shots by distance, over `games` games."""
    checkpoint = torch.load(path, weights_only=False)
    assert checkpoint["actions"] == "macro", f"{path}: attacks needs a macro-action team"
    match = BatchedMatch(4, games, device, max_game_time=seconds + 1, terminate_on_goal=False, p_random=0.0, rules=rules)
    actor, encode, control, n = build_actor(checkpoint).to(device), encoder(checkpoint, device, match), controller_for(match, checkpoint), match.n
    log_std, opponent_team = checkpoint["log_std"].to(device), make_team(match, opponent)
    directed_shot, heads = checkpoint["shot"] != "scripted", direction_heads(checkpoint)
    L = match.L
    obs = match.reset()
    last_choice = torch.full((games,), -1, device=device)  # our last kicker's choice: 3 shot, >= 4 pass, else other
    prev_possession = torch.full((games,), -1, device=device)
    ends, zones, shots = Counter(), Counter(), Counter()
    with torch.no_grad():
        for _ in range(round(seconds / match.dt)):
            macro = MacroDist(actor(encode(obs[:, :n])), log_std, directed_shot, heads).sample()
            actions = control(obs[:, :n], macro)
            kick_before = match.last_kick[:, :n].clone()
            held_before = match.owner.clone()
            obs, _, _, _, info = match.step(torch.cat([actions, opponent_team(obs[:, n:])], 1))
            kicked = (match.last_kick[:, :n] != kick_before) & (match.last_kick[:, :n] >= match.time[:, None] - 1.5 * match.dt)
            if kicked.any():
                kicker = kicked.float().argmax(1)
                choice = macro[torch.arange(games), kicker, 0]
                last_choice = torch.where(kicked.any(1), choice, last_choice)
            owner_team = torch.where(match.owner >= 0, (match.owner >= n).long(), -1)
            toucher_team = torch.where(match.toucher >= 0, (match.toucher >= n).long(), -1)
            restart = match.restart
            possession = torch.where(owner_team >= 0, owner_team, torch.where(restart >= 0, restart, toucher_team))
            goal = info["goal"] == 1
            lost = (prev_possession == 0) & ((possession == 1) | goal | (info["goal"] == -1))
            for b in torch.nonzero(lost).flatten().tolist():
                x = match.ball[b, 0].item()
                zone = "own third" if x < L / 3 else "middle third" if x < 2 * L / 3 else "final third" if x < L - 12 else "box"
                if goal[b]:
                    cause = "GOAL"
                elif restart[b] == 1:
                    cause = "out of play / set piece"
                elif match.owner[b] == n:
                    cause = "keeper" + (" (after a shot)" if last_choice[b] == 3 else "")
                elif 0 <= held_before[b] < n:
                    cause = "tackled / stolen while carrying"
                elif last_choice[b] == 3:
                    cause = "after a shot (blocked or missed)"
                elif last_choice[b] >= 4:
                    cause = "pass intercepted"
                else:
                    cause = "loose ball lost"
                ends[cause] += 1
                zones[zone] += 1
            for b in torch.nonzero(kicked.any(1) & (last_choice == 3)).flatten().tolist():
                shots[shot_distance_band(L - match.ball[b, 0].item())] += 1
            prev_possession = possession
    return ends, zones, shots, games


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--team", default=None, help="macro-action checkpoint whose attacks to analyse")
    parser.add_argument("--opponent", default="direct", help="scripted style the team plays against")
    parser.add_argument("--skip-finishing", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--games", type=int, default=512, help="games of the attacks analysis")
    parser.add_argument("--finishing-games", type=int, default=1024, help="attempts per finishing situation")
    add_rule_args(parser)
    args = parser.parse_args(argv)
    rules = evaluation_rules(args)
    if not args.skip_finishing:
        print("finishing (goal rate per attempt, lone attacker vs keeper):")
        for (mode, distance, offset), rate in finishing(rules, games=args.finishing_games, device=args.device).items():
            print(f"  {mode:14s} from {distance:2d} m, {'central' if offset == 0 else 'wide 6 m'}: {rate:.2f}", flush=True)
    if args.team:
        ends, zones, shots, games = attacks(args.team, args.opponent, rules, args.games, device=args.device)
        total = sum(ends.values())
        print(f"\n{team_name(args.team)} vs {args.opponent}: {total / games:.1f} possessions per 3-min game; how they end:")
        for cause, count in ends.most_common():
            print(f"  {cause:36s} {count / total:.1%}")
        print("  where:", {zone: f"{count / total:.0%}" for zone, count in zones.most_common()})
        print("  shots per game by distance:", {band: round(count / games, 2) for band, count in sorted(shots.items())})


if __name__ == "__main__":
    main()

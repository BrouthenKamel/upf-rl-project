"""Can a motor-control team shoot? A lone attacker with the ball at distance d (central or wide) against a scripted keeper,
everyone else far away (marl.eval.scoring.lone_attacker_setup), one attempt of `seconds` per game.

Shooters: the scripted shot (gameai.controller SHOOT at once), and a motor checkpoint with its action noise as trained
(sampled), without noise (deterministic) and with only the kick commands' noise cut to --kick-std. Reports goal rate,
share of attempts with a kick on target and median time to the first kick.
    python -m marl.eval.shooting --team runs/marl/motor500_l5/model.pt --keeper-hands --keeper-anchor --keeper-claim 1.0
"""
import argparse

import torch

from env.batched import BatchedMatch
from env.rules import add_rule_args, rules_from_args
from gameai.controller import controller
from gameai.tensor_ops import const, unit, xy
from gameai.teams import Scene, make_team
from marl.eval.scoring import lone_attacker_setup
from marl.nets import build_actor, encoder, motor_command


def attempts(rules, distance, offset, shooter, opponent="possession", games=1024, seconds=7.0, device="cuda"):
    """shooter: "scripted" or (checkpoint, noise (5,)) -> (goal rate, on-target kick rate, median s to first kick)."""
    match = BatchedMatch(4, games, device, max_game_time=seconds + 1, terminate_on_goal=False, p_random=0.0, rules=rules)
    match.enable_drills(lone_attacker_setup(match, distance, offset, games), 1)
    match.drill[:] = True
    n, keeper = match.n, make_team(match, opponent)
    if shooter == "scripted":
        control = controller(match)

        def ours(obs):
            S = Scene(match, obs)
            choice = torch.where(S.flag > 0.7, 3, torch.where(S.can, 3, 1))
            aim = unit(xy(const(obs, match.L), const(obs, match.W / 2)) - S.pos)
            return control(obs, torch.cat([choice[..., None].float(), aim], -1))
    else:
        ck, noise = shooter
        actor, encode = build_actor(ck).to(device), encoder(ck, device, match)
        command = motor_command if ck.get("kick_trigger") else (lambda a: a.clamp(-1, 1))

        def ours(obs):
            a = actor(encode(obs))
            return command(a + noise * torch.randn_like(a))

    obs = match.reset()
    goal = torch.zeros(games, dtype=torch.bool, device=device)
    on_target = torch.zeros_like(goal)
    first_kick = torch.full((games,), float("nan"), device=device)
    with torch.no_grad():
        for _ in range(round(seconds / match.dt)):
            before = match.last_kick[:, :n].clone()
            obs, _, _, _, info = match.step(torch.cat([ours(obs[:, :n]), keeper(obs[:, n:])], 1))
            match.drill[:] = False  # one attempt per game
            live = ~goal
            kicked = (match.last_kick[:, :n] != before).any(1) & live
            first_kick = torch.where(kicked & first_kick.isnan(), match.time, first_kick)
            on_target |= kicked & (match._on_target()[:, 0] > 0)
            goal |= (info["goal"] == 1) & live
            if (info["goal"] == -1).any() or info["done"].any():
                break
    t = first_kick[~first_kick.isnan()]
    return goal.float().mean().item(), on_target.float().mean().item(), (t.median().item() if len(t) else float("nan"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--team", action="append", default=[], help="motor checkpoint(s)")
    p.add_argument("--opponent", default="possession", help="scripted team whose keeper defends")
    p.add_argument("--kick-std", type=float, default=0.05)
    p.add_argument("--distances", type=float, nargs="+", default=[8, 12, 16, 20])
    p.add_argument("--games", type=int, default=1024)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_rule_args(p)
    args = p.parse_args(argv)
    rules = rules_from_args(args)
    shooters = {"scripted": "scripted"}
    for path in args.team:
        ck = torch.load(path, weights_only=False, map_location=args.device)
        std = ck["log_std"].clamp(-5, 1).exp().to(args.device)
        low = std.clone()
        low[3:] = args.kick_std  # the kick commands
        name = path.split("/")[-2]
        shooters |= {f"{name} sampled": (ck, std), f"{name} deterministic": (ck, torch.zeros_like(std)),
                     f"{name} kick std {args.kick_std}": (ck, low)}
    cells = [(d, o) for d in args.distances for o in (0.0, 6.0)]
    print("goal rate / on-target kick rate / median s to first kick, per start (distance m, offset m)")
    print(f"{'shooter':34}" + "".join(f"{f'{d:.0f}m {o:.0f}w':>20}" for d, o in cells) + f"{'mean goal':>11}")
    for name, shooter in shooters.items():
        r = [attempts(rules, d, o, shooter, args.opponent, args.games, device=args.device) for d, o in cells]
        print(f"{name:34}" + "".join(f"{g:7.2f}/{s:.2f}/{t:4.1f}s" for g, s, t in r) + f"{sum(x[0] for x in r) / len(r):11.3f}", flush=True)


if __name__ == "__main__":
    main()

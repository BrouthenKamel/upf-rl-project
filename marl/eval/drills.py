"""Does a drill need passing? Goal rate of scripted high-level teams (gameai.macro.scripted) attacking it against a bot.

    python -m marl.eval.drills --drill pass_2v1 --bot pro_press
"""
import argparse

import torch

from env.batched import PRESETS, BatchedMatch
from env.scenarios import TASKS, make_bank
from gameai.batched_bots import BOTS
from gameai.macro import scripted
from marl.gpu_eval import fit, torch_team


def goal_rate(drill, mode, bot, rules, team_size=4, games=2048, seconds=120.0, device="cuda", seed=0):
    bm = BatchedMatch(team_size, games, device, max_game_time=seconds + 10, terminate_on_goal=False, p_random=0.0, rules=rules)
    g = torch.Generator(device=device).manual_seed(seed)
    bm.enable_drills(make_bank(bm, [drill], 4096, g), 1)
    bm.drill[:] = True
    bm.next_start.copy_(torch.randint(0, 4096, (games,), device=device, generator=g))
    if mode.endswith(".pt"):  # a learned team attacks the drill
        me = torch_team(torch.load(mode, weights_only=False), device, bm=bm)
    else:
        me = scripted(bm, mode)
    opp, n = BOTS[bot](bm), bm.n
    obs = bm.reset()
    goals = segs = passes = 0
    with torch.no_grad():
        for _ in range(int(seconds / bm.dt)):
            att, start, p0 = bm.seg_att.clone(), bm.seg_start.clone(), bm.passes[:, 0].clone()
            a0, a1 = me(obs[:, :n]), opp(obs[:, n:])
            obs, _, _, _, info = bm.step(torch.cat([fit(a0, bm.act_dim), fit(a1, bm.act_dim)], 1))
            bm.next_start.copy_(torch.randint(0, 4096, (games,), device=device, generator=g))
            ours = att == 0
            goals += int((ours & (info["goal"] == 1)).sum())  # our goals while attacking (team 0 scored)
            segs += int((ours & (bm.seg_start != start)).sum())  # our attacking drills that ended
            passes += int(((bm.passes[:, 0] - p0).clamp(min=0) * ours).sum())  # our completed passes while attacking
    return goals / max(1, segs), segs, passes / max(1, segs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drill", default="pass_2v1", choices=list(TASKS))
    p.add_argument("--bot", default="pro_press")
    p.add_argument("--rules", default="real6")
    p.add_argument("--games", type=int, default=2048)
    p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--teams", nargs="*", default=["shoot", "dribble", "pass"], help="scripted modes or checkpoints")
    a = p.parse_args()
    for mode in a.teams:
        r, n, pp = goal_rate(a.drill, mode, a.bot, PRESETS[a.rules], games=a.games, seconds=a.seconds)
        print(f"{a.drill} {mode.split('/')[-2] if mode.endswith('.pt') else mode:8s} goal rate {r:.3f}, completed passes {pp:.2f} per drill, over {n} drills", flush=True)


if __name__ == "__main__":
    main()

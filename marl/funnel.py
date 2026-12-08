"""Attack diagnosis under the `real` rules. (1) Drill success: an attacker team vs a defender team on the scoring drills
(env.scenarios), only from starts where the attacker attacks. (2) The in-game attack funnel (marl.metrics): third and
box entries, near shots, shots, goals, where possession is lost.
python -m marl.funnel LABEL=path.pt [...]   (also scores the pro bots as a reference)"""
import sys

import torch

from env.batched import PRESETS, BatchedMatch
from env.scenarios import make_bank
from marl.gpu_eval import play_games, torch_team
from marl.suite import bot

DRILLS = ["shot_1v1", "counter_2v1", "final_third"]
FUNNEL = ["goals_for", "goals_against", "possession", "f3_in", "box_in", "shots", "near_shots", "shot_dist", "lost_own", "lost_mid", "lost_f3"]


@torch.no_grad()
def drill_rates(att, dfn, n=4, games=1024, seconds=60.0, rules=PRESETS["real"], names=DRILLS, seed=0, device="cuda"):
    """Attacker goal rate per drill, att as team 0 against dfn as team 1."""
    torch.manual_seed(seed)
    bm = BatchedMatch(n, games, device, max_game_time=seconds + 1, terminate_on_goal=False, p_random=0.0, rules=rules)
    g = torch.Generator(device=bm.dev).manual_seed(seed)
    bm.enable_drills(make_bank(bm, names, 512, g), len(names))
    bm.drill.fill_(True)
    ok = torch.nonzero(bm.bank_att == 0).squeeze(1)  # team 0 attacks
    draw = lambda: ok[torch.randint(len(ok), (games,), device=bm.dev, generator=g)]
    att, dfn = (t(bm) if getattr(t, "needs_bm", False) else t for t in (att, dfn))
    bm.next_start.copy_(draw())
    obs = bm.reset()
    act = torch.zeros(games, 2 * n, 5, device=bm.dev)
    for _ in range(round(seconds / bm.dt)):
        act[:, :n], act[:, n:] = att(obs[:, :n]), dfn(obs[:, n:])
        obs, *_ = bm.step(act)
        bm.next_start.copy_(draw())
    st = bm.task_stats.cpu()
    return {f"{k}": (st[i, 1] / st[i, 0].clamp(min=1)).item() for i, k in enumerate(names)}


def main(specs):
    teams = {label: torch_team(torch.load(path, weights_only=False), "cuda") for label, path in (s.split("=") for s in specs)}
    ref = {"pro_possession": bot("pro_possession"), "scripted": bot("scripted")}
    print("## drills: attacker goal rate (real rules)")
    print("attacker,defender," + ",".join(DRILLS))
    for a_lab, a in {**teams, **ref}.items():
        for d_lab, d in {**teams, **ref}.items():
            if a_lab == d_lab and a_lab in ref:
                continue
            r = drill_rates(a, d)
            print(f"{a_lab},{d_lab}," + ",".join(f"{r[k]:.3f}" for k in DRILLS), flush=True)
    print("## game funnel, per 60 s game (real rules, 256 games)")
    print("team,opponent," + ",".join(FUNNEL))
    for a_lab, a in {**teams, "pro_possession": ref["pro_possession"]}.items():
        for o_lab, o in {"scripted": bot("scripted"), "pro_possession": bot("pro_possession"), **teams}.items():
            r = play_games(a, o, 4, games=256, device="cuda", seed=5, rules=PRESETS["real"], metrics=True)
            print(f"{a_lab},{o_lab}," + ",".join(f"{r[k]:.3f}" for k in FUNNEL), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

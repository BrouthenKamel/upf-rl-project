"""Why don't teams score? Two policy-free and one policy diagnostic, under a rule set.

finishing: a lone attacker with the ball at distance d (central or wide) against the keeper of a bot team whose
           field players are far away; it shoots at once, or carries to 12 m / 8 m first (gameai.macro controller).
attacks:   how a learned high-level team's possessions end against a bot, and where (tackled while carrying, keeper,
           intercepted pass, after a shot, out of play, goal), plus its shots by zone and their outcome.
    python -m marl.eval.scoring --team runs/marl/final_high/model.pt --bot pro_direct
"""
import argparse
import math
from collections import Counter

import torch

from env.batched import PRESETS, BatchedMatch
from gameai.batched_bots import BOTS, _const, _unit, _xy
from gameai.macro import controller, controller_for
from gameai.strong_bots import _Scene
from marl.gpu_eval import encoder
from marl.nets import HighDist, build_actor


def _bank(bm, d, off, N):
    n, L, W = bm.n, bm.L, bm.W
    pos = torch.zeros(N, bm.P, 2, device=bm.dev)
    ori = torch.zeros(N, bm.P, device=bm.dev)
    for i in range(n):  # our others and their field players: far away at our end
        pos[:, i] = torch.tensor([4.0 + 2 * i, 4.0 + 3 * i])
        pos[:, n + i] = torch.tensor([6.0 + 2 * i, W - 4.0 - 3 * i])
    y = W / 2 + off * (torch.rand(N, device=bm.dev) * 2 - 1).sign()
    pos[:, 1, 0], pos[:, 1, 1] = L - d, y
    pos[:, n] = torch.tensor([L - 1.5, W / 2])
    ori[:, n] = math.pi
    face = torch.atan2(W / 2 - y, torch.full_like(y, d))
    ori[:, 1] = face
    ball = torch.stack([L - d + 1.3 * face.cos(), y + 1.3 * face.sin()], -1)
    z = torch.zeros(N, device=bm.dev)
    return pos, ori, ball, torch.zeros(N, 2, device=bm.dev), z.long(), z + 5.0


def shot_rate(rules, d, off, finish=99.0, bot="pro_press", N=1024, device="cuda"):
    """Goal rate of a lone attacker d m out (off m wide) who carries until finish m out, then shoots."""
    bm = BatchedMatch(4, N, device, max_game_time=7.0, terminate_on_goal=False, p_random=0.0, rules=rules)
    bm.enable_drills(_bank(bm, d, off, N), 1)
    bm.drill[:] = True
    ctrl, opp, n = controller(bm), BOTS[bot](bm), bm.n
    obs = bm.reset()
    goals = torch.zeros(N, dtype=torch.bool, device=device)
    for _ in range(50):
        S = _Scene(bm, obs[:, :n])
        far = (bm.L - S.pos[..., 0]) > finish
        c = torch.where(S.flag > 0.7, torch.where(far, 2, 3), torch.where(S.can, 3, 1))
        t = _unit(_xy(_const(obs, bm.L), _const(obs, bm.W / 2)) - S.pos)
        a = ctrl(obs[:, :n], torch.cat([c[..., None].float(), t], -1))
        obs, _, _, _, info = bm.step(torch.cat([a, opp(obs[:, n:])], 1))
        goals |= info["goal"] == 1
        bm.drill[:] = False  # one attempt per game
    return goals.float().mean().item()


def finishing(rules, bot="pro_press", N=1024, device="cuda"):
    out = {}
    for mode, finish in (("shoot now", 99.0), ("carry to 12 m", 12.0), ("carry to 8 m", 8.0)):
        for d in (8, 12, 16, 20, 25, 30):
            for off in (0.0, 6.0):
                if finish < d or mode == "shoot now":
                    out[(mode, d, off)] = shot_rate(rules, d, off, finish, bot, N, device)
    return out


def attacks(path, bot, rules, games=512, seconds=180.0, device="cuda"):
    ck = torch.load(path, weights_only=False)
    bm = BatchedMatch(4, games, device, max_game_time=seconds + 1, terminate_on_goal=False, p_random=0.0, rules=rules)
    actor, enc, ctrl, n = build_actor(ck).to(device), encoder(ck, device, bm), controller_for(bm, ck), bm.n
    log_std, opp = ck["log_std"].to(device), BOTS[bot](bm)
    L = bm.L
    obs = bm.reset()
    last_choice = torch.full((games,), -1, device=device)  # our last kicker's choice: 3 shot, >= 4 pass, else other
    shot_x = torch.zeros(games, device=device)
    prev_poss = torch.full((games,), -1, device=device)
    ends, zones, shots = Counter(), Counter(), Counter()
    with torch.no_grad():
        for _ in range(round(seconds / bm.dt)):
            high = HighDist(actor(enc(obs[:, :n])), log_std, ck.get("shot", "scripted") != "scripted", ck.get("heads", 1)).sample()
            a = ctrl(obs[:, :n], high)
            kick0 = bm.last_kick[:, :n].clone()
            held0, owner0 = bm.owner.clone(), bm.owner.clone()
            obs, _, _, _, info = bm.step(torch.cat([a, opp(obs[:, n:])], 1))
            kicked = (bm.last_kick[:, :n] != kick0) & (bm.last_kick[:, :n] >= bm.time[:, None] - 1.5 * bm.dt)
            if kicked.any():
                who = kicked.float().argmax(1)
                ch = high[torch.arange(games), who, 0]
                k = kicked.any(1)
                last_choice = torch.where(k, ch, last_choice)
                shot_x = torch.where(k, bm.ball[:, 0], shot_x)
            own_team = torch.where(bm.owner >= 0, (bm.owner >= n).long(), -1)
            touch_team = torch.where(bm.toucher >= 0, (bm.toucher >= n).long(), -1)
            rst = bm.restart
            poss = torch.where(own_team >= 0, own_team, torch.where(rst >= 0, rst, touch_team))
            goal = info["goal"] == 1
            lost = (prev_poss == 0) & ((poss == 1) | goal | (info["goal"] == -1))
            for b in torch.nonzero(lost).flatten().tolist():
                x = bm.ball[b, 0].item()
                zone = "own half" if x < L / 2 else "final third" if x < L - 12 else "box" if x >= L - 12 else ""
                zone = "middle third" if L / 3 <= x < 2 * L / 3 else zone if x >= 2 * L / 3 or x < L / 2 else "own half"
                if goal[b]:
                    cause = "GOAL"
                elif rst[b] == 1:
                    cause = "out of play / set piece"
                elif bm.owner[b] == n:
                    cause = "keeper" + (" (after a shot)" if last_choice[b] == 3 else "")
                elif held0[b] >= 0 and held0[b] < n:
                    cause = "tackled / stolen while carrying"
                elif last_choice[b] == 3:
                    cause = "after a shot (blocked or missed)"
                elif last_choice[b] >= 4:
                    cause = "pass intercepted"
                else:
                    cause = "loose ball lost"
                ends[cause] += 1
                zones[zone] += 1
            shot = kicked.any(1) & (last_choice == 3)
            for b in torch.nonzero(shot).flatten().tolist():
                dist = L - bm.ball[b, 0].item()
                shots["<12 m" if dist < 12 else "12-20 m" if dist < 20 else "20-30 m" if dist < 30 else ">30 m"] += 1
            prev_poss = poss
    return ends, zones, shots, games


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rules", default="real6")
    p.add_argument("--team", default=None)
    p.add_argument("--bot", default="pro_direct")
    p.add_argument("--skip-finishing", action="store_true")
    a = p.parse_args()
    rules = PRESETS[a.rules]
    if not a.skip_finishing:
        print("finishing (goal rate per attempt, lone attacker vs keeper):")
        for (mode, d, off), r in finishing(rules).items():
            print(f"  {mode:14s} from {d:2d} m, {'central' if off == 0 else 'wide 6 m'}: {r:.2f}", flush=True)
    if a.team:
        ends, zones, shots, g = attacks(a.team, a.bot, rules)
        tot = sum(ends.values())
        print(f"\n{a.team.split('/')[-2]} vs {a.bot}: {tot / g:.1f} possessions per 3-min game; how they end:")
        for k, v in ends.most_common():
            print(f"  {k:36s} {v / tot:.1%}")
        print("  where:", {k: f"{v / tot:.0%}" for k, v in zones.most_common()})
        print("  shots per game by distance:", {k: round(v / g, 2) for k, v in sorted(shots.items())})


if __name__ == "__main__":
    main()

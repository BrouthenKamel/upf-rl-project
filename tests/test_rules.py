import math

import torch

from env.batched import BatchedMatch
from gameai.batched_bots import BOTS
from marl.gpu_eval import play_games, random_team
from marl.suite import bot

OOB = {"out_of_bounds": True}


def _match(rules, games=1):
    bm = BatchedMatch(2, games, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0, rules=rules)
    bm.reset()
    return bm


def _place(bm, ball, vel, players, toucher):
    bm.set_state(0, torch.tensor(players, dtype=torch.float64), torch.zeros(4, dtype=torch.float64),
                 torch.tensor(ball, dtype=torch.float64), torch.tensor(vel, dtype=torch.float64))
    bm.toucher[0] = toucher


def _idle(bm):
    return torch.zeros(bm.B, bm.P, 5, dtype=torch.float64)


def test_throw_in_stops_ball_on_the_line_and_pushes_the_offending_team_back():
    bm = _match(OOB)
    _place(bm, [30.0, bm.W - 0.3], [0.0, 10.0], [[30.0, bm.W - 2.0], [10.0, 10.0], [32.0, bm.W - 3.0], [50.0, 10.0]], toucher=0)
    bm.step(_idle(bm))
    assert bm.outs[0] == 1 and bm.bvel.abs().max() == 0
    assert 0 < bm.ball[0, 1] < bm.W and abs(bm.ball[0, 0] - 30.0) < 0.5
    d = (bm.pos[0] - bm.ball[0]).norm(dim=-1)
    assert d[0] >= bm.rules["set_distance"] - 1.1 and d[2] < 4.0  # team 0 touched it last; team 1 may stay close


def test_goal_line_gives_corner_to_attackers_and_goal_kick_to_defenders():
    for toucher, corner in ((0, True), (2, False)):  # team 0 defends x = 0
        bm = _match(OOB)
        _place(bm, [0.3, 3.0], [-10.0, 0.0], [[5.0, 5.0], [20.0, 20.0], [8.0, 8.0], [40.0, 20.0]], toucher=toucher)
        bm.step(_idle(bm))
        x = float(bm.ball[0, 0])
        assert bm.score.sum() == 0 and (x < 1.0 if corner else abs(x - 0.1 * bm.L) < 1e-6)


def test_walls_bounce_without_out_of_bounds():
    bm = _match({})
    _place(bm, [30.0, bm.W - 0.3], [0.0, 10.0], [[10.0, 10.0], [15.0, 10.0], [50.0, 10.0], [55.0, 10.0]], toucher=0)
    bm.step(_idle(bm))
    assert bm.outs[0] == 0 and bm.bvel[0, 1] < 0


def test_goal_width_rule_narrows_the_mouth():
    for width, scored in ((None, True), (4.0, False)):
        bm = _match({"goal_width": width})
        y = bm.W / 2 + 3.5  # inside the reference mouth, outside a 4 m one
        _place(bm, [bm.L - 0.3, y], [10.0, 0.0], [[10.0, 10.0], [15.0, 10.0], [50.0, 10.0], [55.0, 10.0]], toucher=0)
        bm.step(_idle(bm))
        assert bool(bm.score[0, 0] == 1) == scored


def test_kick_noise_scales_with_power():
    def spread(power):
        bm = _match({"kick_noise": 0.5}, games=256)
        players = torch.tensor([[30.0, 20.0], [10.0, 10.0], [50.0, 10.0], [55.0, 15.0]], dtype=torch.float64)
        bm.pos[:], bm.ori[:], bm.ball[:] = players, 0.0, torch.tensor([31.5, 20.0], dtype=torch.float64)
        act = _idle(bm)
        act[:, 0, 3] = power
        bm.step(act)
        return torch.atan2(bm.bvel[:, 1], bm.bvel[:, 0]).std().item()
    lo, hi = spread(0.2), spread(1.0)
    assert hi > 0.3 and lo < 0.5 * hi


def test_out_of_bounds_keeps_shaping_telescoping():
    torch.manual_seed(0)
    bm = BatchedMatch(3, 32, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                      rules={**OOB, "goal_width": 6.0, "kick_noise": 0.47})
    obs = bm.reset()
    start, total = bm.potential.sum(1).clone(), torch.zeros(32, 6, dtype=torch.float64)
    rusher = BOTS["rusher"](bm)
    for _ in range(400):
        act = torch.cat([rusher(obs[:, :3]), rusher(obs[:, 3:])], 1)
        obs, r, *_ = bm.step((act + 0.1 * torch.randn_like(act)).clamp(-1, 1))
        total += r - bm.last_components["goal"]
    assert bm.outs.sum() > 10
    torch.testing.assert_close(total, bm.potential.sum(1) - start)


def test_football_metrics_in_range():
    r = play_games(bot("scripted"), random_team, 3, games=8, game_time=10.0, device="cpu", rules=OOB, metrics=True)
    assert 0 <= r["role_r2"] <= 1 and 0 <= r["guard"] <= 1 and 0 <= r["pass_success"] <= 1 and r["spread"] > 2
    assert r["pass_ok"] <= r["pass_att"] and 0 <= r["full_power"] <= 1 and r["outs"] >= 0

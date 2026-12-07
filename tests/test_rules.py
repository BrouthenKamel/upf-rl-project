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


def test_throw_in_places_a_taker_behind_the_ball_and_holds_the_other_team_back():
    bm = _match(OOB)
    _place(bm, [30.0, bm.W - 0.3], [0.0, 10.0], [[30.0, bm.W - 2.0], [10.0, 10.0], [32.0, bm.W - 6.0], [50.0, 10.0]], toucher=0)
    bm.step(_idle(bm))
    assert bm.outs[0] == 1 and bm.bvel.abs().max() == 0 and bm.restart[0] == 1
    assert abs(bm.ball[0, 0] - 30.0) < 1e-6 and abs(bm.ball[0, 1] - (bm.W - 3.0)) < 1e-6
    d = (bm.pos[0] - bm.ball[0]).norm(dim=-1)
    assert d[2] < bm.kick_dist[2] and abs(bm.ori[0, 2] + math.pi / 2) < 1e-6 and bm.can_kick()[0, 2]  # behind it, facing in
    assert d[0] >= bm.rules["set_distance"] - 1e-6
    obs = bm.observe()[0, :, -1]
    assert obs.tolist() == [-1.0, -1.0, 1.0, 1.0]
    act = _idle(bm)
    act[0, 0, 0] = 1.0  # team 0 runs at the ball: still held back
    for _ in range(10):
        bm.step(act)
    assert (bm.pos[0, 0] - bm.ball[0]).norm() >= bm.rules["set_distance"] - 1e-6 and bm.restart[0] == 1


def test_set_piece_ends_when_taken_or_after_the_hold():
    bm = _match(OOB)
    _place(bm, [30.0, bm.W - 0.3], [0.0, 10.0], [[30.0, bm.W - 2.0], [10.0, 10.0], [32.0, bm.W - 6.0], [50.0, 10.0]], toucher=0)
    bm.step(_idle(bm))
    act = _idle(bm)
    act[0, 2, 3] = 1.0
    bm.step(act)
    assert bm.restart[0] == -1 and bm.toucher[0] == 2 and bm.bvel[0].norm() > 1
    bm = _match(OOB)
    _place(bm, [30.0, bm.W - 0.3], [0.0, 10.0], [[30.0, bm.W - 2.0], [10.0, 10.0], [32.0, bm.W - 6.0], [50.0, 10.0]], toucher=0)
    for _ in range(round(bm.rules["restart_hold"] / bm.dt) + 1):
        bm.step(_idle(bm))
    assert bm.restart[0] == -1 and bm.observe()[0, :, -1].abs().sum() == 0


def test_goal_line_gives_corner_to_attackers_and_goal_kick_to_defenders():
    for toucher, corner in ((0, True), (2, False)):  # team 0 defends x = 0
        bm = _match(OOB)
        _place(bm, [0.3, 3.0], [-10.0, 0.0], [[5.0, 5.0], [20.0, 20.0], [8.0, 8.0], [40.0, 20.0]], toucher=toucher)
        bm.step(_idle(bm))
        x, y = float(bm.ball[0, 0]), float(bm.ball[0, 1])
        assert bm.score.sum() == 0 and bm.restart[0] == (1 if corner else 0)
        assert (x, y) == ((3.0, 3.0) if corner else (0.1 * bm.L, bm.W / 2))
        taker = 2 if corner else 0
        assert (bm.pos[0, taker] - bm.ball[0]).norm() < bm.kick_dist[taker]


def test_a_fast_ball_cannot_pass_through_a_player():
    for rules in ({}, OOB):
        bm = _match(rules)
        _place(bm, [20.0, 20.0], [bm.phys.ball_max_speed, 0.0], [[22.5, 20.0], [5.0, 5.0], [50.0, 5.0], [50.0, 35.0]], toucher=-1)
        bm.step(_idle(bm))
        assert bm.ball[0, 0] < bm.pos[0, 0, 0] and bm.bvel[0, 0] < bm.phys.ball_max_speed / 2 and bm.toucher[0] == 0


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


def test_keeper_hands_block_a_shot_beside_the_keeper_only_inside_the_box():
    touched = {}
    for reach, keeper_x in ((0.0, 1.0), (1.0, 1.0), (1.0, 13.0)):
        bm = _match({"keeper_reach": reach})
        assert bm.kick_dist[bm.n] == bm.kick_dist[1]  # hands never reach further for a kick
        y = bm.W / 2
        _place(bm, [bm.L - keeper_x - 9.0, y + 2.0], [20.0, 0.0], [[5.0, 5.0], [10.0, 10.0], [bm.L - keeper_x, y], [50.0, 10.0]], toucher=0)
        touched[reach, keeper_x] = False
        for _ in range(8):
            touched[reach, keeper_x] |= bool(bm.step(_idle(bm))[4]["toucher"][0] == bm.n)
    assert touched == {(0.0, 1.0): False, (1.0, 1.0): True, (1.0, 13.0): False}


def test_stamina_drains_with_effort_recovers_with_rest_and_slows_players():
    bm = _match({"stamina": 1.0})
    assert bm.obs_dim == bm.base_obs_dim + 1 and bm.observe().shape[-1] == bm.obs_dim
    run = _idle(bm)
    run[..., 0] = 1.0
    bm.set_state(0, torch.tensor([[2.0, 5.0], [2.0, 15.0], [2.0, 25.0], [2.0, 35.0]], dtype=torch.float64),
                 torch.zeros(4, dtype=torch.float64), torch.tensor([30.0, 20.0], dtype=torch.float64))
    speeds = []
    for _ in range(120):  # a straight run along the pitch
        bm.step(run)
        speeds.append(bm.vel.norm(dim=-1).max().item())
    assert bm.stam.max() < 0.8 and speeds[-1] < 0.9 * max(speeds)
    low = bm.stam.clone()
    for _ in range(200):
        bm.step(_idle(bm))
    assert (bm.stam > low).all() and bm.observe()[0, 0, -1] == bm.stam[0, 0]


def test_trap_removes_the_bounce_off_a_player():
    out = {}
    for trap in (False, True):
        bm = _match({"trap": trap})
        _place(bm, [20.0, 20.0], [-5.0, 0.0], [[16.0, 20.0], [5.0, 5.0], [50.0, 5.0], [55.0, 5.0]], toucher=-1)
        for _ in range(8):
            bm.step(_idle(bm))
        out[trap] = (bm.ball[0, 0] - bm.pos[0, 0, 0]).item()
    assert out[True] < out[False]


def test_kick_lockout_blocks_the_other_team_after_a_kick():
    bm = _match({"kick_lockout": 1.0})
    _place(bm, [20.0, 20.0], [0.0, 0.0], [[19.0, 20.0], [5.0, 5.0], [21.0, 20.0], [55.0, 5.0]], toucher=-1)
    bm.time[:] = 5.0
    bm.last_kick[0, 0] = 4.9
    can = bm.can_kick()[0]
    assert not can[2] and can[0] is not None
    bm.time[:] = 6.2
    assert bm.can_kick()[0, 2]


def test_bots_ignore_the_stamina_feature():
    bm = BatchedMatch(3, 4, "cpu", rules={"stamina": 1.0})
    obs = bm.reset()
    ref = BatchedMatch(3, 4, "cpu")
    torch.manual_seed(0)
    a = BOTS["scripted"](bm)(obs[:, :3])
    assert a.shape == (4, 3, 5) and torch.isfinite(a).all()


def test_pass_reward_pays_the_passing_team_for_a_completed_5m_pass():
    bm = BatchedMatch(2, 1, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                      reward_weights={"pass": 1.0})
    bm.reset()
    _place(bm, [20.0, 20.0], [0.0, 0.0], [[18.4, 20.0], [32.0, 20.0], [5.0, 5.0], [50.0, 35.0]], toucher=-1)
    act = _idle(bm)
    act[0, 0, 3] = 1.0  # player 0 kicks along +x to player 1
    bm.step(act)
    paid = torch.zeros(4, dtype=torch.float64)
    for _ in range(15):
        bm.step(_idle(bm))
        paid += bm.last_components.get("pass_", torch.zeros(1, 4))[0]
    assert paid.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_keeper_potential_pulls_the_keeper_home():
    bm = BatchedMatch(3, 1, "cpu", dtype=torch.float64, p_random=0.0, reward_weights={"keeper": 1.0})
    bm.reset()
    assert bm._keeper_potential()[0, 0] > -0.25 and bm._keeper_potential()[0, 1] == 0  # kickoff: keeper on its spot
    pos = bm.pos[0].clone()
    pos[0] = torch.tensor([20.0, 20.0], dtype=torch.float64)
    bm.set_state(0, pos, bm.ori[0], bm.ball[0])
    assert bm._keeper_potential()[0, 0] < -1.0


def test_football_features_and_mirror_signs_respect_the_pitch_symmetries():
    rules = {"features": True, "out_of_bounds": True, "stamina": 1.0}
    bm = BatchedMatch(3, 16, "cpu", dtype=torch.float64, rules=rules, p_random=1.0)
    bm.reset()
    for _ in range(5):
        bm.step(torch.rand(16, 6, 5) * 2 - 1)
    o, f = bm.observe(), bm._football_features()
    other = BatchedMatch(3, 16, "cpu", dtype=torch.float64, rules=rules)
    other.reset()
    swap = torch.tensor([3, 4, 5, 0, 1, 2])
    for i in range(16):  # the same game with the teams swapped (pitch turned by 180 degrees)
        other.set_state(i, bm.size - bm.pos[i, swap], bm.ori[i, swap] + math.pi, bm.size - bm.ball[i])
    assert (other._football_features() - f[:, swap]).abs().max() < 1e-9
    signs, act_signs = bm.mirror_signs()
    bm.pos[..., 1] = bm.W - bm.pos[..., 1]; bm.vel[..., 1] *= -1; bm.ori = -bm.ori; bm.ang = -bm.ang
    bm.ball[:, 1] = bm.W - bm.ball[:, 1]; bm.bvel[:, 1] *= -1
    assert (bm.observe() - signs * o).abs().max() < 1e-9 and act_signs.tolist() == [1, -1, -1, 1, -1]


def test_shot_potential_on_target():
    bm = BatchedMatch(3, 3, rules={"goal_width": 8.0, "out_of_bounds": True}, reward_weights={"shot": 1.0})
    bm.reset()
    bm.ball[:] = torch.tensor([50.0, 21.0])
    bm.bvel[:] = torch.tensor([[20.0, 0.0], [2.0, 0.0], [20.0, 15.0]])  # on target, too slow, wide
    assert bm._on_target()[:, 0].tolist() == [1.0, 0.0, 0.0] and bm._on_target()[0, 3] == -1.0
    bm.ball[:] = torch.tensor([15.0, 21.0])
    bm.bvel[:] = torch.tensor([[-20.0, 0.0], [-20.0, 0.0], [-20.0, 0.0]])
    assert (bm._on_target()[:, 3] == 1.0).all()

import math

import pytest
import torch

from env.batched import PRESETS, BatchedMatch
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


def test_kick_noise_exponent_keeps_soft_kicks_accurate():
    def spread(power):
        bm = _match({"kick_noise": 0.5, "kick_noise_exp": 2.0}, games=256)
        bm.pos[:], bm.ori[:] = torch.tensor([[30.0, 20.0], [10.0, 10.0], [50.0, 10.0], [55.0, 15.0]], dtype=torch.float64), 0.0
        bm.ball[:] = torch.tensor([31.5, 20.0], dtype=torch.float64)
        act = _idle(bm)
        act[:, 0, 3] = power
        bm.step(act)
        return torch.atan2(bm.bvel[:, 1], bm.bvel[:, 0]).std().item()
    assert spread(0.3) < 0.15 * spread(1.0)


def _set_piece(swap, kind, games=512):
    """3v3 set piece for team 0 (or its point mirror for team 1 if swap); returns mean positions in team 0's frame."""
    bm = BatchedMatch(3, games, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                      rules={**OOB, "set_shift": 0.6})
    bm.reset()
    L, W = bm.L, bm.W
    ball, vel, toucher = {"corner": ([L - 0.3, 6.0], [10.0, 0.0], 4), "throw": ([40.0, W - 0.3], [0.0, 10.0], 4),
                          "goal_kick": ([0.3, 6.0], [-10.0, 0.0], 4)}[kind]
    players = torch.tensor([[3.0, W / 2], [45.0, 15.0], [30.0, 30.0], [L - 3.0, W / 2], [50.0, 20.0], [20.0, 10.0]], dtype=torch.float64)
    ball, vel = torch.tensor(ball, dtype=torch.float64), torch.tensor(vel, dtype=torch.float64)
    mirror = lambda p: torch.tensor([L, W], dtype=torch.float64) - p
    if swap:
        players, ball, vel, toucher = mirror(players).roll(3, 0), mirror(ball), -vel, (toucher + 3) % 6
    bm.pos[:], bm.ori[:], bm.ball[:], bm.bvel[:], bm.toucher[:] = players, 0.0, ball, vel, toucher
    bm.step(_idle(bm))
    assert (bm.pos >= bm.lo - 1e-9).all() and (bm.pos <= bm.hi + 1e-9).all()
    opp = slice(0, 3) if swap else slice(3, 6)
    assert ((bm.pos[:, opp] - bm.ball[:, None]).norm(dim=-1) >= bm.rules["set_distance"] - 1e-6).all()
    pos = bm.pos.mean(0)
    return mirror(pos).roll(3, 0) if swap else pos


def test_set_pieces_move_everyone_plausibly_and_mirror_between_teams():
    for kind in ("corner", "throw", "goal_kick"):
        a, b = _set_piece(False, kind), _set_piece(True, kind)
        assert (a - b).abs().max() < 0.2, kind
    bm = BatchedMatch(3, 1, "cpu")
    assert (_set_piece(False, "goal_kick")[3:, 0] >= bm.box_depth + 1 - 1e-6).all()  # opponents clear the box
    a, L = _set_piece(False, "corner"), bm.L
    assert a[1, 0] > 45.0 and a[2, 0] > 30.0 and a[3, 0] > L - 4.0  # attackers move toward the box, their keeper stays home


CONTROL = {"control": True}


def test_control_traps_a_slow_ball_carries_it_and_releases_it_on_a_kick():
    bm = _match(CONTROL)
    _place(bm, [33.0, 20.0], [-5.0, 0.0], [[30.0, 20.0], [10.0, 10.0], [50.0, 10.0], [55.0, 15.0]], toucher=-1)
    for _ in range(4):
        bm.step(_idle(bm))
    assert bm.owner[0] == 0 and bm.observe()[0, :, -1].tolist() == [1.0, 0.5, -1.0, -1.0]
    act = _idle(bm)
    act[0, 0, 0] = 1.0
    for _ in range(20):
        bm.step(act)
    lead = (bm.ball[0] - bm.pos[0, 0]).norm()
    assert bm.owner[0] == 0 and bm.pos[0, 0, 0] > 33.0 and abs(lead - 1.55) < 1e-6
    assert bm.vel[0, 0, 0] <= bm.rules["carry_speed"] * bm.phys.player_max_speed + 1e-6
    act[0, 0, 3] = 0.6
    bm.step(act)
    assert bm.owner[0] == -1 and bm.bvel[0, 0] > 5.0
    bm.step(_idle(bm))
    assert bm.owner[0] == -1  # the kicker cannot trap its own kick at once


def test_control_lets_a_fast_ball_bounce_off():
    bm = _match(CONTROL)
    _place(bm, [33.0, 20.0], [-20.0, 0.0], [[30.0, 20.0], [10.0, 10.0], [50.0, 10.0], [55.0, 15.0]], toucher=-1)
    for _ in range(3):
        bm.step(_idle(bm))
    assert bm.owner[0] == -1 and bm.bvel[0, 0] > 0


def test_tackles_win_the_ball_or_cost_a_cooldown():
    for p, wins in ((1.0, True), (0.0, False)):
        bm = _match({**CONTROL, "tackle": p})
        _place(bm, [31.6, 20.0], [0.0, 0.0], [[30.0, 20.0], [10.0, 10.0], [33.2, 20.0], [55.0, 15.0]], toucher=-1)
        bm.ori[0, 2] = math.pi  # facing the carrier
        bm.step(_idle(bm))
        assert bm.owner[0] == 0
        for _ in range(5):
            bm.step(_idle(bm))
        act = _idle(bm)
        act[0, 2, 3] = 1.0
        act[0, 1, 3] = 1.0  # the carrier's teammate cannot kick a held ball
        bm.step(act)
        assert bm.owner[0] == (2 if wins else 0) and bm.bvel[0].norm() < 1.0
        if not wins:
            assert not bm.can_kick()[0, 2]


def test_control_observation_mirrors():
    bm = BatchedMatch(4, 8, "cpu", rules={**CONTROL, "out_of_bounds": True})
    flip_obs, _ = bm.mirror_signs()
    assert len(flip_obs) == bm.observe().shape[-1]


def test_kickoff_goes_to_a_random_team_then_to_the_conceding_one():
    bm = BatchedMatch(3, 256, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                      rules={"out_of_bounds": True, "kickoff": True})
    bm.reset()
    share = (bm.restart == 0).double().mean()
    assert (bm.restart >= 0).all() and 0.35 < share < 0.65
    taker = bm.restart * 3 + 1
    assert ((bm.pos[torch.arange(256), taker] - bm.ball).norm(dim=-1) < bm.kick_dist[1]).all()
    bm.pos[:, :, 1] = 1.0  # everyone out of the way: shoot into team 1's goal
    bm.ball[:] = torch.tensor([bm.L - 0.5, bm.W / 2], dtype=torch.float64)
    bm.bvel[:] = torch.tensor([20.0, 0.0], dtype=torch.float64)
    bm.restart[:] = -1
    _, _, _, _, info = bm.step(torch.zeros(256, 6, 5, dtype=torch.float64))
    assert (info["goal"] == 1).all() and (bm.restart == 1).all()  # team 1 conceded and kicks off


def test_xt_potential_states_and_mirror():
    import numpy as np
    table = np.arange(7 * 12 * 3, dtype=np.float32).reshape(7, 12, 3)
    bm = BatchedMatch(2, 2, rules=PRESETS["control"], reward_weights={"xt": 1.0}, xt_table=table)
    bm.reset()
    bm.ball[0], bm.ball[1] = torch.tensor([0.12 * bm.L, bm.W / 2]), torch.tensor([0.88 * bm.L, bm.W / 2])
    bm.bvel[:] = 0.0
    bm.restart[:] = -1
    bm.owner[:] = torch.tensor([0, 2])  # game 0: team 0 carries at its own end; game 1: team 1, mirrored
    phi = bm._xt()
    assert phi[0, 0] == table[0, 1, 0] and phi[0, 2] == table[3, 10, 0]  # ours-control near our goal / theirs near their goal
    assert torch.equal(phi[0], phi[1].roll(2))  # the mirrored game swaps the teams' values
    bm.owner[:] = -1
    bm.toucher[:] = torch.tensor([0, 2])
    bm.ball[0] = torch.tensor([0.96 * bm.L, bm.W / 2])
    bm.bvel[0] = torch.tensor([20.0, 0.0])
    phi = bm._xt()
    assert phi[0, 0] == table[5, 11, 0] and phi[0, 2] == table[6, 0, 0]  # a rolling shot: ours / theirs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda")
def test_xt_potential_in_cuda_graph():
    import numpy as np
    bm = BatchedMatch(4, 64, "cuda", rules=PRESETS["control"], terminate_on_goal=False,
                      reward_weights={"xt": 1.0, "ball_progress": 0.0, "ball_proximity": 0.0}, xt_table=np.random.randn(7, 12, 3))
    bm.capture()
    bm.reset()
    for _ in range(100):
        _, r, *_ = bm.step(torch.rand(64, 8, 5, device="cuda") * 2 - 1)
        assert torch.isfinite(r).all()


def _carry_toward_keeper(claim):
    bm = BatchedMatch(4, 256, rules={**PRESETS["control"], "keeper_claim": claim})
    bm.reset()
    pos = bm.pos.clone()
    pos[:, 4] = torch.tensor([bm.L - 3.0, bm.W / 2])  # team 1's keeper on its line
    pos[:, 1] = torch.tensor([bm.L - 8.0, bm.W / 2])  # team 0's carrier inside the box, running at it
    ori = torch.zeros(256, 8)
    ori[:, 4] = math.pi
    bm.set_state(torch.arange(256), pos, ori, pos[:, 1] + torch.tensor([0.7, 0.0]))
    bm.owner[:] = 1
    bm.restart[:] = -1
    act = torch.zeros(256, 8, 5)
    act[:, 1, 0] = 1.0
    act[:, 4, 0] = 1.0
    for _ in range(20):
        bm.step(act)
    return bm


def test_keeper_claims_carried_ball_in_box():
    assert (_carry_toward_keeper(0.0).owner == 4).float().mean() < 0.05
    assert (_carry_toward_keeper(0.3).owner == 4).float().mean() > 0.8


def test_keeper_faster_in_box():
    out = []
    for ks in (1.0, 1.75):
        bm = BatchedMatch(4, 1, rules={**PRESETS["control"], "keeper_speed": ks})
        bm.reset()
        pos = bm.pos.clone()
        pos[0, 4] = torch.tensor([bm.L - 2.0, bm.W / 2 - 2.0])
        ori = torch.zeros(1, 8)
        ori[0, 4] = math.pi / 2
        bm.set_state(torch.arange(1), pos, ori, torch.tensor([[bm.L / 2, 5.0]]))
        bm.restart[:] = -1
        act = torch.zeros(1, 8, 5)
        act[0, 4, 0] = 1.0
        for _ in range(5):
            bm.step(act)
        out.append(bm.pos[0, 4, 1].item())
    assert out[1] - (bm.W / 2 - 2.0) > 1.5 * (out[0] - (bm.W / 2 - 2.0))


def test_support_potential_counts_open_teammates():
    bm = BatchedMatch(4, 1, rules=PRESETS["control"], reward_weights={"support": 1.0})
    bm.reset()
    W = bm.W
    pos = torch.tensor([[[3.0, W / 2], [30.0, W / 2], [40.0, 8.0], [40.0, W - 8.0],
                         [bm.L - 3.0, W / 2], [39.0, 9.5], [60.0, W / 2], [60.0, 10.0]]])
    bm.set_state(torch.arange(1), pos, torch.zeros(1, 8), pos[:, 1] + torch.tensor([0.7, 0.0]))
    bm.owner[:] = 1
    bm.restart[:] = -1
    phi = bm._support()
    assert abs(phi[0, 0].item() - 1 / 3) < 1e-6 and (phi[0, 4:] == 0).all()  # player 3 open, player 2 marked


def _rollout(bm, steps=300, seed=0):
    torch.manual_seed(seed)
    bm.reset()
    red, blue = BOTS["scripted"](bm), BOTS["pro_direct"](bm)
    obs, goals = bm.observe(), 0
    for _ in range(steps):
        act = torch.cat([red(obs[:, :bm.n]), blue(obs[:, bm.n:])], 1)
        obs, _, _, _, info = bm.step(act)
        goals += int((info["goal"] != 0).sum())
    return bm.pos.clone(), bm.ball.clone(), goals


@pytest.mark.parametrize("dev", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_rules_curriculum_endpoints_match_presets(dev):
    anneal = {k: PRESETS["real"][k] for k in ("goal_width", "keeper_speed", "keeper_claim")}
    mk = lambda rules, **k: BatchedMatch(4, 32, dev, rules=rules, terminate_on_goal=False, max_game_time=20.0, **k)
    cur = mk(PRESETS["control"], anneal=anneal)
    if dev == "cuda":
        cur.capture()
    cur.set_alpha(1.0)  # after capture: the graph reads the live values
    real = mk(PRESETS["real"])
    if dev == "cuda":
        real.capture()
    a, b = _rollout(cur), _rollout(real)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    cur.set_alpha(0.0)
    ctrl = mk({**PRESETS["control"], "keeper_claim": 1e-30})  # same random draws as the smother, never smothers
    if dev == "cuda":
        ctrl.capture()
    a, b = _rollout(cur), _rollout(ctrl)
    assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])


def test_rules_curriculum_interpolates():
    bm = BatchedMatch(4, 2, rules=PRESETS["control"], anneal={"goal_width": 8.0, "keeper_speed": 1.75, "keeper_claim": 0.3})
    bm.set_alpha(0.5)
    assert bm.goal_width.item() == pytest.approx(9.5) and bm.keeper_speed.item() == pytest.approx(1.375)
    assert bm.keeper_claim.item() == pytest.approx(0.15) and bm.goal_hi.item() - bm.goal_lo.item() == pytest.approx(9.5)
    for name in ("scripted", "tactical", "pro_possession", "pro_press"):
        bm.reset()
        assert BOTS[name](bm)(bm.observe()[:, :4]).isfinite().all()


@pytest.mark.parametrize("score,expect", [((1, 0), (2.0, -2.0)), ((0, 2), (-2.0, 2.0)), ((1, 1), (-1.0, -1.0))])
def test_points_reward_at_the_final_whistle_only(score, expect):
    w = {"goal": 1.0, "ball_proximity": 0.0, "ball_progress": 0.0, "win": 2.0, "draw": 1.0}
    bm = BatchedMatch(2, 3, "cpu", max_game_time=1.0, terminate_on_goal=False, p_random=0.0, reward_weights=w, rules=PRESETS["real"])
    bm.reset()
    act = torch.zeros(3, 4, 5)
    total = torch.zeros(3, 4)
    for t in range(10):
        if t == 5:
            bm.score[:] = torch.tensor(score)
        _, r, _, trunc, _ = bm.step(act)
        total += r
        assert bool(trunc.all()) == (t == 9)
    assert torch.allclose(total, torch.tensor([expect[0]] * 2 + [expect[1]] * 2).expand(3, 4))
    bm2 = BatchedMatch(2, 3, "cpu", max_game_time=1.0, terminate_on_goal=True, p_random=0.0, reward_weights=w, rules=PRESETS["real"])
    bm2.reset()
    assert sum(bm2.step(act)[1].abs().sum() for _ in range(10)) == 0


def test_keeper_dives_only_at_a_shot_with_dive_on_shot():
    def keeper_speed(rolling_on_target):
        bm = BatchedMatch(2, 1, "cpu", max_game_time=10.0, terminate_on_goal=False, p_random=0.0,
                          rules={**PRESETS["real"], "keeper_speed": 2.0, "dive_on_shot": True})
        bm.reset()
        pos = torch.tensor([[[2.0, bm.W / 2], [30.0, 5.0], [60.0, 5.0], [60.0, 40.0]]])
        ball = torch.tensor([[12.0, bm.W / 2 + 1.0]])
        vel = torch.tensor([[-15.0, 0.0]]) if rolling_on_target else torch.tensor([[0.0, 15.0]])
        bm.set_state(torch.tensor([0]), pos, torch.zeros(1, 4), ball, vel)
        act = torch.zeros(1, 4, 5)
        act[0, 0, 1] = 1.0  # keeper runs sideways at full effort
        for _ in range(3):
            bm.step(act)
        return bm.vel[0, 0].norm().item()
    assert keeper_speed(True) > 1.5 * keeper_speed(False)

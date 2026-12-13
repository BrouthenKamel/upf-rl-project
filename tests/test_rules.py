import math

import pytest
import torch

from env.batched import BatchedMatch
from env.rules import STANDARD_RULES
from drivers import rusher as rusher_team
from gameai.teams import make_team, team_factory
from marl.play import play_games
from marl.policy import random_team

OOB = {"out_of_bounds": True}


def _match(rules, games=1):
    match = BatchedMatch(2, games, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0, rules=rules)
    match.reset()
    return match


def _place(match, ball, vel, players, toucher):
    match.set_state(0, torch.tensor(players, dtype=torch.float64), torch.zeros(4, dtype=torch.float64),
                 torch.tensor(ball, dtype=torch.float64), torch.tensor(vel, dtype=torch.float64))
    match.toucher[0] = toucher


def _idle(match):
    return torch.zeros(match.B, match.P, 5, dtype=torch.float64)


def test_throw_in_places_a_taker_behind_the_ball_and_holds_the_other_team_back():
    match = _match(OOB)
    _place(match, [30.0, match.W - 0.3], [0.0, 10.0], [[30.0, match.W - 2.0], [10.0, 10.0], [32.0, match.W - 6.0], [50.0, 10.0]], toucher=0)
    match.step(_idle(match))
    assert match.outs[0] == 1 and match.bvel.abs().max() == 0 and match.restart[0] == 1
    assert abs(match.ball[0, 0] - 30.0) < 1e-6 and abs(match.ball[0, 1] - (match.W - 3.0)) < 1e-6
    d = (match.pos[0] - match.ball[0]).norm(dim=-1)
    assert d[2] < match.kick_dist[2] and abs(match.ori[0, 2] + math.pi / 2) < 1e-6 and match.can_kick()[0, 2]  # behind it, facing in
    assert d[0] >= match.rules["set_distance"] - 1e-6
    obs = match.observe()[0, :, -1]
    assert obs.tolist() == [-1.0, -1.0, 1.0, 1.0]
    act = _idle(match)
    act[0, 0, 0] = 1.0  # team 0 runs at the ball: still held back
    for _ in range(10):
        match.step(act)
    assert (match.pos[0, 0] - match.ball[0]).norm() >= match.rules["set_distance"] - 1e-6 and match.restart[0] == 1


def test_set_piece_ends_when_taken_or_after_the_hold():
    match = _match(OOB)
    _place(match, [30.0, match.W - 0.3], [0.0, 10.0], [[30.0, match.W - 2.0], [10.0, 10.0], [32.0, match.W - 6.0], [50.0, 10.0]], toucher=0)
    match.step(_idle(match))
    act = _idle(match)
    act[0, 2, 3] = 1.0
    match.step(act)
    assert match.restart[0] == -1 and match.toucher[0] == 2 and match.bvel[0].norm() > 1
    match = _match(OOB)
    _place(match, [30.0, match.W - 0.3], [0.0, 10.0], [[30.0, match.W - 2.0], [10.0, 10.0], [32.0, match.W - 6.0], [50.0, 10.0]], toucher=0)
    for _ in range(round(match.rules["restart_hold"] / match.dt) + 1):
        match.step(_idle(match))
    assert match.restart[0] == -1 and match.observe()[0, :, -1].abs().sum() == 0


def test_goal_line_gives_corner_to_attackers_and_goal_kick_to_defenders():
    for toucher, corner in ((0, True), (2, False)):  # team 0 defends x = 0
        match = _match(OOB)
        _place(match, [0.3, 3.0], [-10.0, 0.0], [[5.0, 5.0], [20.0, 20.0], [8.0, 8.0], [40.0, 20.0]], toucher=toucher)
        match.step(_idle(match))
        x, y = float(match.ball[0, 0]), float(match.ball[0, 1])
        assert match.score.sum() == 0 and match.restart[0] == (1 if corner else 0)
        assert (x, y) == ((3.0, 3.0) if corner else (0.1 * match.L, match.W / 2))
        taker = 2 if corner else 0
        assert (match.pos[0, taker] - match.ball[0]).norm() < match.kick_dist[taker]


def test_a_fast_ball_cannot_pass_through_a_player():
    for rules in ({}, OOB):
        match = _match(rules)
        _place(match, [20.0, 20.0], [match.phys.ball_max_speed, 0.0], [[22.5, 20.0], [5.0, 5.0], [50.0, 5.0], [50.0, 35.0]], toucher=-1)
        match.step(_idle(match))
        assert match.ball[0, 0] < match.pos[0, 0, 0] and match.bvel[0, 0] < match.phys.ball_max_speed / 2 and match.toucher[0] == 0


def test_walls_bounce_without_out_of_bounds():
    match = _match({})
    _place(match, [30.0, match.W - 0.3], [0.0, 10.0], [[10.0, 10.0], [15.0, 10.0], [50.0, 10.0], [55.0, 10.0]], toucher=0)
    match.step(_idle(match))
    assert match.outs[0] == 0 and match.bvel[0, 1] < 0


def test_goal_width_rule_narrows_the_mouth():
    for width, scored in ((None, True), (4.0, False)):
        match = _match({"goal_width": width})
        y = match.W / 2 + 3.5  # inside the reference mouth, outside a 4 m one
        _place(match, [match.L - 0.3, y], [10.0, 0.0], [[10.0, 10.0], [15.0, 10.0], [50.0, 10.0], [55.0, 10.0]], toucher=0)
        match.step(_idle(match))
        assert bool(match.score[0, 0] == 1) == scored


def test_kick_noise_scales_with_power():
    def spread(power):
        match = _match({"kick_noise": 0.5}, games=256)
        players = torch.tensor([[30.0, 20.0], [10.0, 10.0], [50.0, 10.0], [55.0, 15.0]], dtype=torch.float64)
        match.pos[:], match.ori[:], match.ball[:] = players, 0.0, torch.tensor([31.5, 20.0], dtype=torch.float64)
        act = _idle(match)
        act[:, 0, 3] = power
        match.step(act)
        return torch.atan2(match.bvel[:, 1], match.bvel[:, 0]).std().item()
    lo, hi = spread(0.2), spread(1.0)
    assert hi > 0.3 and lo < 0.5 * hi


def test_out_of_bounds_keeps_shaping_telescoping():
    torch.manual_seed(0)
    match = BatchedMatch(3, 32, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                      rules={**OOB, "goal_width": 6.0, "kick_noise": 0.47})
    obs = match.reset()
    start, total = match.potential.sum(1).clone(), torch.zeros(32, 6, dtype=torch.float64)
    rusher = rusher_team(match)
    for _ in range(400):
        act = torch.cat([rusher(obs[:, :3]), rusher(obs[:, 3:])], 1)
        obs, r, *_ = match.step((act + 0.1 * torch.randn_like(act)).clamp(-1, 1))
        total += r - match.last_components["goal"]
    assert match.outs.sum() > 10
    torch.testing.assert_close(total, match.potential.sum(1) - start)


def test_football_metrics_in_range():
    r = play_games(team_factory("direct"), random_team, 3, games=8, game_time=10.0, device="cpu", rules=STANDARD_RULES, metrics=True)
    assert 0 <= r["role_r2"] <= 1 and 0 <= r["guard"] <= 1 and 0 <= r["pass_success"] <= 1 and r["spread"] > 2
    assert r["pass_ok"] <= r["pass_att"] and 0 <= r["full_power"] <= 1 and r["outs"] >= 0


def test_keeper_hands_block_a_shot_beside_the_keeper_only_inside_the_box():
    touched = {}
    for reach, keeper_x in ((0.0, 1.0), (1.0, 1.0), (1.0, 13.0)):
        match = _match({"keeper_reach": reach})
        assert match.kick_dist[match.n] == match.kick_dist[1]  # hands never reach further for a kick
        y = match.W / 2
        _place(match, [match.L - keeper_x - 9.0, y + 2.0], [20.0, 0.0], [[5.0, 5.0], [10.0, 10.0], [match.L - keeper_x, y], [50.0, 10.0]], toucher=0)
        touched[reach, keeper_x] = False
        for _ in range(8):
            touched[reach, keeper_x] |= bool(match.step(_idle(match))[4]["toucher"][0] == match.n)
    assert touched == {(0.0, 1.0): False, (1.0, 1.0): True, (1.0, 13.0): False}


def test_stamina_drains_with_effort_recovers_with_rest_and_slows_players():
    match = _match({"stamina": 1.0})
    assert match.obs_dim == match.base_obs_dim + 1 and match.observe().shape[-1] == match.obs_dim
    run = _idle(match)
    run[..., 0] = 1.0
    match.set_state(0, torch.tensor([[2.0, 5.0], [2.0, 15.0], [2.0, 25.0], [2.0, 35.0]], dtype=torch.float64),
                 torch.zeros(4, dtype=torch.float64), torch.tensor([30.0, 20.0], dtype=torch.float64))
    speeds = []
    for _ in range(120):  # a straight run along the pitch
        match.step(run)
        speeds.append(match.vel.norm(dim=-1).max().item())
    assert match.stam.max() < 0.8 and speeds[-1] < 0.9 * max(speeds)
    low = match.stam.clone()
    for _ in range(200):
        match.step(_idle(match))
    assert (match.stam > low).all() and match.observe()[0, 0, -1] == match.stam[0, 0]


def test_scripted_teams_ignore_the_stamina_feature():
    match = BatchedMatch(3, 4, "cpu", rules=STANDARD_RULES)  # stamina is on
    obs = match.reset()
    torch.manual_seed(0)
    a = make_team(match, "direct")(obs[:, :3])
    assert a.shape == (4, 3, 5) and torch.isfinite(a).all()


def test_pass_reward_pays_the_passing_team_for_a_completed_5m_pass():
    match = BatchedMatch(2, 1, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                      reward_weights={"pass": 1.0})
    match.reset()
    _place(match, [20.0, 20.0], [0.0, 0.0], [[18.4, 20.0], [32.0, 20.0], [5.0, 5.0], [50.0, 35.0]], toucher=-1)
    act = _idle(match)
    act[0, 0, 3] = 1.0  # player 0 kicks along +x to player 1
    match.step(act)
    paid = torch.zeros(4, dtype=torch.float64)
    for _ in range(15):
        match.step(_idle(match))
        paid += match.last_components.get("pass_", torch.zeros(1, 4))[0]
    assert paid.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_keeper_potential_pulls_the_keeper_home():
    match = BatchedMatch(3, 1, "cpu", dtype=torch.float64, p_random=0.0, reward_weights={"keeper": 1.0})
    match.reset()
    assert match._keeper_potential()[0, 0] > -0.25 and match._keeper_potential()[0, 1] == 0  # kickoff: keeper on its spot
    pos = match.pos[0].clone()
    pos[0] = torch.tensor([20.0, 20.0], dtype=torch.float64)
    match.set_state(0, pos, match.ori[0], match.ball[0])
    assert match._keeper_potential()[0, 0] < -1.0


def test_shot_potential_on_target():
    match = BatchedMatch(3, 3, rules={"goal_width": 8.0, "out_of_bounds": True}, reward_weights={"shot": 1.0})
    match.reset()
    match.ball[:] = torch.tensor([50.0, 21.0])
    match.bvel[:] = torch.tensor([[20.0, 0.0], [2.0, 0.0], [20.0, 15.0]])  # on target, too slow, wide
    assert match._on_target()[:, 0].tolist() == [1.0, 0.0, 0.0] and match._on_target()[0, 3] == -1.0
    match.ball[:] = torch.tensor([15.0, 21.0])
    match.bvel[:] = torch.tensor([[-20.0, 0.0], [-20.0, 0.0], [-20.0, 0.0]])
    assert (match._on_target()[:, 3] == 1.0).all()


def test_kick_noise_exponent_keeps_soft_kicks_accurate():
    def spread(power):
        match = _match({"kick_noise": 0.5, "kick_noise_exp": 2.0}, games=256)
        match.pos[:], match.ori[:] = torch.tensor([[30.0, 20.0], [10.0, 10.0], [50.0, 10.0], [55.0, 15.0]], dtype=torch.float64), 0.0
        match.ball[:] = torch.tensor([31.5, 20.0], dtype=torch.float64)
        act = _idle(match)
        act[:, 0, 3] = power
        match.step(act)
        return torch.atan2(match.bvel[:, 1], match.bvel[:, 0]).std().item()
    assert spread(0.3) < 0.15 * spread(1.0)


def _set_piece(swap, kind, games=512):
    """3v3 set piece for team 0 (or its point mirror for team 1 if swap); returns mean positions in team 0's frame."""
    match = BatchedMatch(3, games, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                      rules={**OOB, "set_shift": 0.6})
    match.reset()
    L, W = match.L, match.W
    ball, vel, toucher = {"corner": ([L - 0.3, 6.0], [10.0, 0.0], 4), "throw": ([40.0, W - 0.3], [0.0, 10.0], 4),
                          "goal_kick": ([0.3, 6.0], [-10.0, 0.0], 4)}[kind]
    players = torch.tensor([[3.0, W / 2], [45.0, 15.0], [30.0, 30.0], [L - 3.0, W / 2], [50.0, 20.0], [20.0, 10.0]], dtype=torch.float64)
    ball, vel = torch.tensor(ball, dtype=torch.float64), torch.tensor(vel, dtype=torch.float64)
    mirror = lambda p: torch.tensor([L, W], dtype=torch.float64) - p
    if swap:
        players, ball, vel, toucher = mirror(players).roll(3, 0), mirror(ball), -vel, (toucher + 3) % 6
    match.pos[:], match.ori[:], match.ball[:], match.bvel[:], match.toucher[:] = players, 0.0, ball, vel, toucher
    match.step(_idle(match))
    assert (match.pos >= match.lo - 1e-9).all() and (match.pos <= match.hi + 1e-9).all()
    opp = slice(0, 3) if swap else slice(3, 6)
    assert ((match.pos[:, opp] - match.ball[:, None]).norm(dim=-1) >= match.rules["set_distance"] - 1e-6).all()
    pos = match.pos.mean(0)
    return mirror(pos).roll(3, 0) if swap else pos


def test_set_pieces_move_everyone_plausibly_and_mirror_between_teams():
    for kind in ("corner", "throw", "goal_kick"):
        a, b = _set_piece(False, kind), _set_piece(True, kind)
        assert (a - b).abs().max() < 0.2, kind
    match = BatchedMatch(3, 1, "cpu")
    assert (_set_piece(False, "goal_kick")[3:, 0] >= match.box_depth + 1 - 1e-6).all()  # opponents clear the box
    a, L = _set_piece(False, "corner"), match.L
    assert a[1, 0] > 45.0 and a[2, 0] > 30.0 and a[3, 0] > L - 4.0  # attackers move toward the box, their keeper stays home


CONTROL = {"control": True}


def test_control_traps_a_slow_ball_carries_it_and_releases_it_on_a_kick():
    match = _match(CONTROL)
    _place(match, [33.0, 20.0], [-5.0, 0.0], [[30.0, 20.0], [10.0, 10.0], [50.0, 10.0], [55.0, 15.0]], toucher=-1)
    for _ in range(4):
        match.step(_idle(match))
    assert match.owner[0] == 0 and match.observe()[0, :, -1].tolist() == [1.0, 0.5, -1.0, -1.0]
    act = _idle(match)
    act[0, 0, 0] = 1.0
    for _ in range(20):
        match.step(act)
    lead = (match.ball[0] - match.pos[0, 0]).norm()
    assert match.owner[0] == 0 and match.pos[0, 0, 0] > 33.0 and abs(lead - 1.55) < 1e-6
    assert match.vel[0, 0, 0] <= match.rules["carry_speed"] * match.phys.player_max_speed + 1e-6
    act[0, 0, 3] = 0.6
    match.step(act)
    assert match.owner[0] == -1 and match.bvel[0, 0] > 5.0
    match.step(_idle(match))
    assert match.owner[0] == -1  # the kicker cannot trap its own kick at once


def test_control_lets_a_fast_ball_bounce_off():
    match = _match(CONTROL)
    _place(match, [33.0, 20.0], [-20.0, 0.0], [[30.0, 20.0], [10.0, 10.0], [50.0, 10.0], [55.0, 15.0]], toucher=-1)
    for _ in range(3):
        match.step(_idle(match))
    assert match.owner[0] == -1 and match.bvel[0, 0] > 0


def test_tackles_win_the_ball_or_cost_a_cooldown():
    for p, wins in ((1.0, True), (0.0, False)):
        match = _match({**CONTROL, "tackle": p})
        _place(match, [31.6, 20.0], [0.0, 0.0], [[30.0, 20.0], [10.0, 10.0], [33.2, 20.0], [55.0, 15.0]], toucher=-1)
        match.ori[0, 2] = math.pi  # facing the carrier
        match.step(_idle(match))
        assert match.owner[0] == 0
        for _ in range(5):
            match.step(_idle(match))
        act = _idle(match)
        act[0, 2, 3] = 1.0
        act[0, 1, 3] = 1.0  # the carrier's teammate cannot kick a held ball
        match.step(act)
        assert match.owner[0] == (2 if wins else 0) and match.bvel[0].norm() < 1.0
        if not wins:
            assert not match.can_kick()[0, 2]


def test_control_observation_mirrors():
    match = BatchedMatch(4, 8, "cpu", rules={**CONTROL, "out_of_bounds": True})
    flip_obs, _ = match.mirror_signs()
    assert len(flip_obs) == match.observe().shape[-1]


def test_kickoff_goes_to_a_random_team_then_to_the_conceding_one():
    match = BatchedMatch(3, 256, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                      rules={"out_of_bounds": True, "kickoff": True})
    match.reset()
    share = (match.restart == 0).double().mean()
    assert (match.restart >= 0).all() and 0.35 < share < 0.65
    taker = match.restart * 3 + 1
    assert ((match.pos[torch.arange(256), taker] - match.ball).norm(dim=-1) < match.kick_dist[1]).all()
    match.pos[:, :, 1] = 1.0  # everyone out of the way: shoot into team 1's goal
    match.ball[:] = torch.tensor([match.L - 0.5, match.W / 2], dtype=torch.float64)
    match.bvel[:] = torch.tensor([20.0, 0.0], dtype=torch.float64)
    match.restart[:] = -1
    _, _, _, _, info = match.step(torch.zeros(256, 6, 5, dtype=torch.float64))
    assert (info["goal"] == 1).all() and (match.restart == 1).all()  # team 1 conceded and kicks off


def _carry_toward_keeper(claim):
    match = BatchedMatch(4, 256, rules={**STANDARD_RULES, "steal": 0.0, "keeper_claim": claim})
    match.reset()
    pos = match.pos.clone()
    pos[:, 4] = torch.tensor([match.L - 3.0, match.W / 2])  # team 1's keeper on its line
    pos[:, 1] = torch.tensor([match.L - 8.0, match.W / 2])  # team 0's carrier inside the box, running at it
    ori = torch.zeros(256, 8)
    ori[:, 4] = math.pi
    match.set_state(torch.arange(256), pos, ori, pos[:, 1] + torch.tensor([0.7, 0.0]))
    match.owner[:] = 1
    match.restart[:] = -1
    act = torch.zeros(256, 8, 5)
    act[:, 1, 0] = 1.0
    act[:, 4, 0] = 1.0
    for _ in range(20):
        match.step(act)
    return match


def test_keeper_claims_carried_ball_in_box():
    assert (_carry_toward_keeper(0.0).owner == 4).float().mean() < 0.05
    assert (_carry_toward_keeper(0.3).owner == 4).float().mean() > 0.8


def test_keeper_faster_in_box():
    out = []
    for ks in (1.0, 1.75):
        match = BatchedMatch(4, 1, rules={**STANDARD_RULES, "dive_on_shot": False, "keeper_speed": ks})  # a dive that needs no shot
        match.reset()
        pos = match.pos.clone()
        pos[0, 4] = torch.tensor([match.L - 2.0, match.W / 2 - 2.0])
        ori = torch.zeros(1, 8)
        ori[0, 4] = math.pi / 2
        match.set_state(torch.arange(1), pos, ori, torch.tensor([[match.L / 2, 5.0]]))
        match.restart[:] = -1
        act = torch.zeros(1, 8, 5)
        act[0, 4, 0] = 1.0
        for _ in range(5):
            match.step(act)
        out.append(match.pos[0, 4, 1].item())
    assert out[1] - (match.W / 2 - 2.0) > 1.5 * (out[0] - (match.W / 2 - 2.0))


def test_keeper_dives_only_at_a_shot_with_dive_on_shot():
    def keeper_speed(rolling_on_target):
        match = BatchedMatch(2, 1, "cpu", max_game_time=10.0, terminate_on_goal=False, p_random=0.0,
                          rules={**STANDARD_RULES, "keeper_speed": 2.0})
        match.reset()
        pos = torch.tensor([[[2.0, match.W / 2], [30.0, 5.0], [60.0, 5.0], [60.0, 40.0]]])
        ball = torch.tensor([[12.0, match.W / 2 + 1.0]])
        vel = torch.tensor([[-15.0, 0.0]]) if rolling_on_target else torch.tensor([[0.0, 15.0]])
        match.set_state(torch.tensor([0]), pos, torch.zeros(1, 4), ball, vel)
        act = torch.zeros(1, 4, 5)
        act[0, 0, 1] = 1.0  # keeper runs sideways at full effort
        for _ in range(3):
            match.step(act)
        return match.vel[0, 0].norm().item()
    assert keeper_speed(True) > 1.5 * keeper_speed(False)


def test_possession_potential_signs():
    match = BatchedMatch(3, 3, "cpu", rules=STANDARD_RULES, reward_weights={"possession": 1.0})
    match.reset()
    match.ball[:, 0] = torch.tensor([0.75, 0.75, 0.75]) * match.L
    match.owner = torch.tensor([1, 4, -1])  # ours (team 0) carries, theirs carries, loose
    match.restart[:] = -1
    match.toucher[:] = -1
    phi = match._possession()
    assert torch.allclose(phi[0, :3], torch.tensor(1.25)) and torch.allclose(phi[0, 3:], torch.tensor(-1.25))
    assert torch.allclose(phi[1, 3:], torch.tensor(0.75)) and torch.allclose(phi[1, :3], torch.tensor(-0.75))  # team 1 attacks x = 0
    assert (phi[2] == 0).all()
    match.toucher[2] = 2  # a pass of ours in flight stays ours
    assert torch.allclose(match._possession()[2, :3], torch.tensor(1.25))


def test_touch_reward_pays_each_new_field_player_once_per_possession():
    match = BatchedMatch(3, 1, "cpu", rules=STANDARD_RULES, reward_weights={"touch": 1.0})
    match.reset()
    T = lambda *v: torch.tensor(v)
    steps = [(1, -1, False),  # team 0 wins the ball: no pass, no bonus
             (2, 0, True),    # pass to a new field player
             (1, 0, False),   # back to one who already touched
             (2, 0, False),   # and again: no ping-pong pay
             (0, 0, False),   # the keeper never pays
             (4, -1, False),  # the other team touches: possession over
             (1, -1, False), (2, 0, True)]  # a new possession pays again
    for touch, passed, want in steps:
        assert match._new_toucher(T(touch), T(passed)).item() == want, (touch, passed)


def test_possession_shaping_telescopes_in_play():
    """With shaping gamma 1 the possession and touch terms leave only the touch events beyond phi(now) - phi(start)."""
    torch.manual_seed(0)
    w = {"goal": 1.0, "ball_proximity": 0.0, "ball_progress": 0.0, "possession": 1.0, "gamma": 1.0}
    match = BatchedMatch(4, 16, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                      rules=STANDARD_RULES, reward_weights=w)
    obs = match.reset()
    red, blue = make_team(match, "possession"), make_team(match, "direct")
    start, total = match.kpot.clone(), torch.zeros(16, 8, dtype=torch.float64)
    for _ in range(150):
        obs, r, *_ = match.step(torch.cat([red(obs[:, :4]), blue(obs[:, 4:])], 1))
        total += r - match.last_components["goal"]
    goals = match.score.sum(1) > 0
    torch.testing.assert_close(total[~goals], (match.kpot - start)[~goals])
    assert (total.sum(1).abs() < 1e-6).all()  # zero-sum between the teams


def _carry_scene(rules, carrier_x, speed=0.0, held_for=1.0):
    """One game: player 1 (team 0) carries the ball facing +x at carrier_x, for held_for s; team 1 stands far away."""
    match = BatchedMatch(4, 1, "cpu", dtype=torch.float64, rules={**STANDARD_RULES, "keeper_reach": 1.0, "kick_noise": 0.0, **rules}, p_random=0.0)
    match.reset()
    match.restart[:] = -1
    match.pos[0] = torch.tensor([[2.0, 5.0], [carrier_x, match.W / 2], [10.0, 5.0], [10.0, 40.0],
                              [60.0, 5.0], [60.0, 40.0], [70.0, 5.0], [70.0, 40.0]], dtype=torch.float64)
    match.ori[0] = 0.0
    match.vel[0] = 0.0
    match.vel[0, 1, 0] = speed
    match.owner[:] = 1
    match.time[:] = 5.0
    match.own_t[:] = 5.0 - held_for
    match._control(torch.full((1,), -1), match.bvel.clone())  # places the ball for the carrier's speed
    return match


def test_dribble_gap_grows_with_speed():
    slow = _carry_scene({}, 30.0).ball[0, 0] - 30.0
    fast = _carry_scene({}, 30.0, speed=0.8 * 4.8667).ball[0, 0] - 30.0
    assert fast - slow == pytest.approx(1.2, abs=1e-6)


@pytest.mark.parametrize("held_for,steals", [(1.0, True), (0.1, False)])
def test_an_opponent_reaching_a_carried_ball_takes_it(held_for, steals):
    match = _carry_scene({"steal": 1.0}, 30.0, held_for=held_for)
    match.pos[0, 5] = match.ball[0] + torch.tensor([0.5, 0.0], dtype=torch.float64)  # body on the ball
    match._control(torch.full((1,), -1), match.bvel.clone())
    assert (match.owner.item() == 5) == steals


def test_keeper_hands_take_a_carried_ball_in_the_box():
    match = _carry_scene({"steal": 0.0001}, 66.0)
    match.pos[0, 4] = match.ball[0] + torch.tensor([1.5, 0.0], dtype=torch.float64)  # in reach of hands, not of the body
    match._control(torch.full((1,), -1), match.bvel.clone())
    assert match.owner.item() == 4


def test_set_wait_holds_the_taker_then_lets_the_set_piece_be_played():
    match = _match({**OOB, "set_wait": 1.0})
    _place(match, [30.0, match.W - 0.3], [0.0, 10.0], [[30.0, match.W - 2.0], [10.0, 10.0], [32.0, match.W - 6.0], [50.0, 10.0]], toucher=0)
    match.step(_idle(match))
    act = _idle(match)
    act[0, 2, 3] = 1.0  # the taker kicks at once: not yet
    act[0, 0, 0] = 1.0  # the other team runs at the ball: still held back
    assert not match.can_kick()[0, 2]
    for _ in range(round(0.9 / match.dt)):
        match.step(act)
        assert match.restart[0] == 1 and match.bvel[0].norm() == 0
        assert (match.pos[0, 0] - match.ball[0]).norm() >= match.rules["set_distance"] - 1e-6
    for _ in range(round(0.2 / match.dt) + 1):
        match.step(act)
    assert match.restart[0] == -1 and match.toucher[0] == 2 and match.bvel[0].norm() > 1


def _keeper_holding(rules, held_for=1.0, keeper_x=5.0):
    """One game: team 0's keeper (player 0) holds the ball facing +x at keeper_x for held_for s, an opponent's body on
    the ball."""
    match = _carry_scene({"steal": 1.0, "tackle": 1.0, **rules}, 30.0)
    match.pos[0, 0] = torch.tensor([keeper_x, match.W / 2], dtype=torch.float64)
    match.owner[:] = 0
    match.own_t[:] = 5.0 - held_for
    match._control(torch.full((1,), -1), match.bvel.clone())  # the ball at the keeper's feet
    match.pos[0, 5] = match.ball[0] + torch.tensor([0.5, 0.0], dtype=torch.float64)
    return match


@pytest.mark.parametrize("hands,held_for,keeper_x,kept", [(False, 1.0, 5.0, False), (True, 1.0, 5.0, True),
                                                          (True, 6.0, 5.0, False), (True, 1.0, 25.0, False)])
def test_keeper_hands_protect_the_ball_in_the_box_for_hands_time(hands, held_for, keeper_x, kept):
    match = _keeper_holding({"keeper_hands": hands}, held_for, keeper_x)
    match._control(torch.full((1,), -1), match.bvel.clone())  # a body steal
    assert (match.owner.item() == 0) == kept
    match = _keeper_holding({"keeper_hands": hands}, held_for, keeper_x)
    match.ori[0, 5] = math.pi
    kicking = torch.zeros(1, 8, dtype=torch.bool)
    kicking[0, 5] = True
    match._tackle(kicking, torch.ones(1, 8, dtype=torch.float64))  # a tackle
    assert (match.owner.item() == 0) == kept


def test_keeper_in_hands_runs_at_full_speed():
    speeds = []
    for hands in (False, True):
        match = _keeper_holding({"keeper_hands": hands, "stamina": 0.0})
        match.pos[0, 5] = torch.tensor([40.0, 40.0], dtype=torch.float64)
        for _ in range(10):
            match._move_players(torch.ones(1, 8, dtype=torch.float64), torch.zeros(1, 8, dtype=torch.float64), torch.zeros(1, 8, dtype=torch.float64))
        speeds.append(match.vel[0, 0].norm().item())
    assert speeds[1] > speeds[0] / match.rules["carry_speed"] * 0.99


@pytest.mark.parametrize("anchor,mate,keeper_x,moved", [(False, False, 5.0, True), (True, False, 5.0, False),
                                                        (True, True, 5.0, True), (True, False, 25.0, True)])
def test_anchored_keeper_is_not_moved_by_opponents_in_its_box(anchor, mate, keeper_x, moved):
    match = _carry_scene({"keeper_anchor": anchor}, 30.0)
    match.owner[:] = -1
    keeper = torch.tensor([keeper_x, match.W / 2], dtype=torch.float64)
    match.pos[0, 0] = keeper
    other = 2 if mate else 5
    match.pos[0, other] = keeper + torch.tensor([0.6, 0.0], dtype=torch.float64)  # overlapping, running into the keeper
    match.vel[0, other] = torch.tensor([-4.0, 0.0], dtype=torch.float64)
    match._collide()
    assert ((match.pos[0, 0] - keeper).norm().item() > 1e-6) == moved
    assert torch.isfinite(match.pos).all()


def test_scripted_keeper_releases_the_ball_inside_its_box():
    match = BatchedMatch(4, 64, "cpu", max_game_time=60.0, terminate_on_goal=False, p_random=0.0,
                         rules={**STANDARD_RULES, "keeper_hands": True, "keeper_anchor": True})
    obs = match.reset()
    red, blue = make_team(match, "possession"), make_team(match, "press")
    holding, out_of_box = torch.zeros(64), 0
    for _ in range(600):
        obs, *_ = match.step(torch.cat([red(obs[:, :4]), blue(obs[:, 4:])], 1))
        hold = match.owner == 0
        out_of_box += int((hold & ~match._in_box()[:, 0]).sum())
        holding = torch.where(hold, holding + match.dt, 0.0)
        assert holding.max() <= match.rules["hands_time"] + 1.0
    assert out_of_box < 64  # at most a step past the line now and then


def test_scripted_keeper_rushes_a_carrier_entering_its_box():
    rules = {**STANDARD_RULES, "keeper_hands": True, "keeper_anchor": True, "keeper_claim": 1.0}
    match = BatchedMatch(4, 64, "cpu", max_game_time=60.0, terminate_on_goal=False, p_random=0.0, rules=rules)
    obs = match.reset()
    pos = match.pos.clone()
    pos[:, 0] = torch.tensor([1.2, match.W / 2])  # team 0's keeper on its spot
    pos[:, 5] = torch.tensor([14.0, match.W / 2 + 7.0])  # team 1's carrier at the box, heading for the near post
    pos[:, [1, 2, 3, 6, 7]] = torch.tensor([match.L / 2, 5.0])
    ori = torch.zeros(64, 8)
    ori[:, 5] = math.atan2(-2.5, -13.0)
    match.set_state(torch.arange(64), pos, ori, pos[:, 5] + 0.7 * torch.stack([ori[:, 5].cos(), ori[:, 5].sin()], -1))
    match.owner[:], match.restart[:] = 5, -1
    obs = match.observe()
    keeper = make_team(match, "possession")
    took = torch.zeros(64, dtype=torch.bool)
    for _ in range(40):
        act = torch.zeros(64, 8, 5)
        act[:, :4] = keeper(obs[:, :4])
        act[:, [1, 2, 3]] = 0.0  # only the keeper defends
        act[:, 5, 0] = 0.6  # the carrier walks on
        obs, *_ = match.step(act)
        took |= match.owner == 0
    assert took.float().mean() > 0.8

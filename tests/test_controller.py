import pytest
import torch

from env.batched import BatchedMatch
from env.rules import STANDARD_RULES
from gameai.controller import CHOICES, controller, n_choices, pass_target
from marl.nets import N_FIXED_CHOICES, MacroAgent, MacroDist


def _scene(n=4):
    """Team 0's player 1 holds the ball at (30, W/2) facing +x; teammate 2 stands 15 m ahead; everyone else far."""
    match = BatchedMatch(n, 1, "cpu", p_random=0.0, rules={**STANDARD_RULES, "keeper_reach": 1.0, "kick_noise": 0.0})
    match.reset()
    match.restart[:] = -1
    pos = [[2.0, match.W / 2], [30.0, match.W / 2], [45.0, match.W / 2]] + [[8.0 + 2 * i, 4.0] for i in range(n - 3)]
    pos += [[match.L - 2.0, match.W / 2]] + [[match.L - 4.0, 3.0 + 3.0 * i] for i in range(n - 1)]
    match.pos[0] = torch.tensor(pos)
    match.ori[0], match.vel[0] = 0.0, 0.0
    match.owner[:], match.time[:], match.own_t[:] = 1, 5.0, 4.0
    match._control(torch.full((1,), -1), match.bvel.clone())
    return match


def _run(match, choice_of_1, steps=50, stop=None, t=(0.0, 0.0)):
    ctrl, n = controller(match), match.n
    obs = match.observe()
    for _ in range(steps):
        macro = torch.zeros(1, n, 3)
        macro[..., 0] = 0  # everyone else: MOVE in place
        macro[0, 1, 0] = choice_of_1
        macro[0, 1, 1:] = torch.tensor(t)
        idle = torch.zeros(1, n, 5)
        idle[..., 3] = -1
        obs, *_ = match.step(torch.cat([ctrl(obs[:, :n], macro), idle], 1))
        if stop is not None and stop(match):
            return True
    return False


def test_choices_follow_the_team_size():
    assert [n_choices(n) for n in (2, 4, 5)] == [len(CHOICES) + 1, len(CHOICES) + 3, len(CHOICES) + 4]
    c = torch.tensor([[4, 4, 5, 6]])  # first, first, second, third teammate of each player
    assert pass_target(c, 4).tolist() == [[1, 0, 1, 2]]  # mates of 2: (0, 1, 3); of 3: (0, 1, 2)


def test_pass_reaches_the_chosen_teammate():
    match = _scene()
    assert _run(match, len(CHOICES) + 1, stop=lambda match: match.owner.item() == 2)  # player 1's second teammate is slot 2


def test_dribble_keeps_the_ball():
    match = _scene()
    _run(match, 2, steps=20)
    assert match.owner.item() == 1 and match.ball[0, 0] > 31.0


@pytest.mark.parametrize("n", [3, 4, 5])
def test_macro_dist_masks_the_direction_for_kicks_and_matches_its_samples(n):
    agent = MacroAgent(10 + n * 7, [32], n, -0.5)
    x = torch.randn(64, 10 + n * 7)
    x[:, : 7 * n] = torch.randn(64, 7 * n)
    out = agent.actor(x)
    assert out.shape[-1] == N_FIXED_CHOICES + n - 1 + 2
    d = agent.dist(x)
    a = d.sample()
    lp = d.log_prob(a)[..., 0]
    kicks = a[:, 0] == 3
    moved = a.clone()
    moved[:, 1:] += 5.0
    assert torch.allclose(d.log_prob(moved)[kicks, 0], lp[kicks])  # the direction does not count for a shot
    assert torch.isfinite(lp).all()


def test_standard_finishing_rewards_close_shots_only():
    from marl.eval.scoring import shot_rate
    torch.manual_seed(0)
    # the same game with a plain keeper (hands as the body, no dive) and noisier kicks: close shots are rarely converted
    plain = {**STANDARD_RULES, "kick_noise": 0.25, "keeper_reach": 1.0, "keeper_speed": 1.0, "dive_on_shot": False}
    close_plain, close = shot_rate(plain, 8, 0.0, games=512, device="cpu"), shot_rate(STANDARD_RULES, 8, 0.0, games=512, device="cpu")
    assert close > 0.35 and close > 2 * close_plain
    assert shot_rate(STANDARD_RULES, 30, 0.0, games=512, device="cpu") < 0.05


def test_macro_training_with_a_learned_shot(tmp_path, monkeypatch):
    from marl import train
    from marl.play import play_games
    from marl.policy import team_from_checkpoint
    monkeypatch.chdir(tmp_path)
    train.main(["--device", "cpu", "--no-compile", "--team-size", "3", "--num-envs", "8", "--blocks", "2", "--num-steps", "8",
                "--game-time", "2", "--total-steps", "256", "--snapshot-every", "1", "--eval-every", "100",
                "--minibatch-size", "64", "--run-name", "t", "--actions", "macro", "--shot", "learned"])
    ck = torch.load(tmp_path / "runs/marl/t/model.pt", weights_only=False)
    assert ck["shot"] == "learned" and ck["per_choice_directions"] and ck["actions"] == "macro"
    r = play_games(team_from_checkpoint(ck, "cpu"), team_from_checkpoint(ck, "cpu", True), 3, games=4, game_time=3.0,
                   device="cpu", rules=ck["rules"])
    assert 0.0 <= r["score"] <= 1.0


def test_learned_shot_goes_where_the_policy_aims():
    goals = {}
    for ty in (0.0, 0.6, -0.6):
        match = _scene()
        match.pos[0, 1] = torch.tensor([match.L - 10.0, match.W / 2])
        match.ball[0] = torch.tensor([match.L - 8.8, match.W / 2])
        match.pos[0, match.n] = torch.tensor([match.L - 4.0, 2.0])  # their keeper out of the way
        ctrl, n = controller(match, shot="learned"), match.n
        obs, hit_y = match.observe(), None
        for _ in range(30):
            macro = torch.zeros(1, n, 3)
            macro[0, 1] = torch.tensor([3.0, 1.0, ty])
            idle = torch.zeros(1, n, 5)
            idle[..., 3] = -1
            obs, _, _, _, info = match.step(torch.cat([ctrl(obs[:, :n], macro), idle], 1))
            if match.ball[0, 0] > match.L - 6.0 and hit_y is None:  # the ball's line on its way in
                hit_y = match.ball[0, 1].item()
            if info["goal"][0] != 0:
                break
        goals[ty] = (info["goal"][0].item(), hit_y)
    assert goals[0.0][0] == 1
    assert goals[0.6][1] > match.W / 2 + 1.0 > match.W / 2 - 1.0 > goals[-0.6][1]


def test_learned_shot_makes_shoot_a_directed_choice():
    agent = MacroAgent(10 + 4 * 7, [32], 4, -0.5, shot=True)
    d = agent.dist(torch.randn(8, 10 + 4 * 7))
    a = torch.zeros(8, 3)
    a[:, 0] = 3
    b = a.clone()
    b[:, 1:] = 0.7
    assert not torch.allclose(d.log_prob(a), d.log_prob(b))


def test_per_choice_heads_start_as_the_shared_mean_and_pick_by_choice():
    from marl.nets import Mirror, macro_out_sign, split_direction_heads
    n, din = 4, 10 + 4 * 7
    one = Mirror(MacroAgent(din, [32], n, -0.5).actor, din, N_FIXED_CHOICES + n - 1 + 2)
    three = Mirror(MacroAgent(din, [32], n, -0.5, heads=3).actor, din, N_FIXED_CHOICES + n - 1 + 6)
    one.out_sign.copy_(macro_out_sign(n))
    three.load_state_dict(split_direction_heads(one.state_dict(), 3))
    assert torch.equal(three.out_sign, macro_out_sign(n, heads=3))
    x = torch.randn(16, din)
    a, b = MacroDist(one(x), torch.zeros(2)), MacroDist(three(x), torch.zeros(2), heads=3)
    assert torch.allclose(a.mode(), b.mode(), atol=1e-6)
    act = a.sample()
    assert torch.allclose(a.log_prob(act), b.log_prob(act), atol=1e-5)
    out = three(x).detach().clone()
    out[..., -2:] += 5.0  # move the shoot mean only
    d = MacroDist(out, torch.zeros(2), shot=True, heads=3)
    for choice, head in ((0, 0), (2, 1), (3, 2), (5, 0)):
        assert torch.allclose(d._mu(torch.full((16,), choice)), d.mus[..., head, :])


def test_residual_shot_starts_as_the_scripted_one():
    from marl.nets import split_direction_heads
    match = _scene()
    match.pos[0, 1] = torch.tensor([match.L - 14.0, match.W / 2 + 3.0])
    match.ball[0] = torch.tensor([match.L - 12.8, match.W / 2 + 3.0])
    obs = match.observe()[:, : match.n]
    macro = torch.zeros(1, match.n, 3)
    macro[0, 1, 0] = 3
    assert torch.allclose(controller(match, shot="residual")(obs, macro), controller(match)(obs, macro))
    macro[0, 1, 1:] = torch.tensor([1.0, 1.0])
    assert not torch.allclose(controller(match, shot="residual")(obs, macro), controller(match)(obs, macro))
    sd = split_direction_heads(MacroAgent(10 + 4 * 7, [32], 4, -0.5).actor.state_dict(), 3, zero_shot=True)
    assert not sd["mean.weight"][4:].any() and sd["mean.weight"][:2].any()


def test_xg_shift_calibrates_only_the_scripted_teams_shot_model():
    from gameai.features import geometry_features
    from gameai.teams import Scene, shot_chance
    scene = _scene()
    uncalibrated = BatchedMatch(4, 1, "cpu", p_random=0.0, rules={**scene.rules, "xg_shift": 0.0})
    uncalibrated.pos, uncalibrated.ball = scene.pos, scene.ball
    obs = scene.observe()[:, : scene.n]
    S, S0 = Scene(scene, obs), Scene(uncalibrated, obs)
    assert torch.all(shot_chance(scene, S, S.pos)[0] > shot_chance(uncalibrated, S0, S0.pos)[0])
    assert torch.allclose(geometry_features(scene, obs), geometry_features(uncalibrated, obs))

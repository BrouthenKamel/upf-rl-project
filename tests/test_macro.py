import pytest
import torch

from env.batched import PRESETS, BatchedMatch
from gameai.macro import FIXED, controller, n_choices, pass_target
from marl.nets import HighAgent, HighDist, N_FIXED


def _scene(n=4):
    """Team 0's player 1 holds the ball at (30, W/2) facing +x; teammate 2 stands 15 m ahead; everyone else far."""
    bm = BatchedMatch(n, 1, "cpu", p_random=0.0, rules={**PRESETS["real3"], "kick_noise": 0.0})
    bm.reset()
    bm.restart[:] = -1
    pos = [[2.0, bm.W / 2], [30.0, bm.W / 2], [45.0, bm.W / 2]] + [[8.0 + 2 * i, 4.0] for i in range(n - 3)]
    pos += [[bm.L - 2.0, bm.W / 2]] + [[bm.L - 4.0, 3.0 + 3.0 * i] for i in range(n - 1)]
    bm.pos[0] = torch.tensor(pos)
    bm.ori[0], bm.vel[0] = 0.0, 0.0
    bm.owner[:], bm.time[:], bm.own_t[:] = 1, 5.0, 4.0
    bm._control(torch.full((1,), -1), bm.bvel.clone())
    return bm


def _run(bm, choice_of_1, steps=50, stop=None, t=(0.0, 0.0)):
    ctrl, n = controller(bm), bm.n
    obs = bm.observe()
    for _ in range(steps):
        high = torch.zeros(1, n, 3)
        high[..., 0] = 0  # everyone else: MOVE in place
        high[0, 1, 0] = choice_of_1
        high[0, 1, 1:] = torch.tensor(t)
        idle = torch.zeros(1, n, 5)
        idle[..., 3] = -1
        obs, *_ = bm.step(torch.cat([ctrl(obs[:, :n], high), idle], 1))
        if stop is not None and stop(bm):
            return True
    return False


def test_choices_follow_the_team_size():
    assert [n_choices(n) for n in (2, 4, 5)] == [len(FIXED) + 1, len(FIXED) + 3, len(FIXED) + 4]
    c = torch.tensor([[4, 4, 5, 6]])  # first, first, second, third teammate of each player
    assert pass_target(c, 4).tolist() == [[1, 0, 1, 2]]  # mates of 2: (0, 1, 3); of 3: (0, 1, 2)


def test_pass_reaches_the_chosen_teammate():
    bm = _scene()
    assert _run(bm, len(FIXED) + 1, stop=lambda bm: bm.owner.item() == 2)  # player 1's second teammate is slot 2


def test_dribble_keeps_the_ball():
    bm = _scene()
    _run(bm, 2, steps=20)
    assert bm.owner.item() == 1 and bm.ball[0, 0] > 31.0


@pytest.mark.parametrize("n", [3, 4, 5])
def test_high_dist_masks_the_direction_for_kicks_and_matches_its_samples(n):
    agent = HighAgent(10 + n * 7, [32], n, -0.5)
    x = torch.randn(64, 10 + n * 7)
    x[:, : 7 * n] = torch.randn(64, 7 * n)
    out = agent.actor(x)
    assert out.shape[-1] == N_FIXED + n - 1 + 2
    d = agent.dist(x)
    a = d.sample()
    lp = d.log_prob(a)[..., 0]
    kicks = a[:, 0] == 3
    moved = a.clone()
    moved[:, 1:] += 5.0
    assert torch.allclose(d.log_prob(moved)[kicks, 0], lp[kicks])  # the direction does not count for a shot
    assert torch.isfinite(lp).all()


def test_real4_finishing_rewards_close_shots_only():
    from marl.eval.scoring import shot_rate
    torch.manual_seed(0)
    r3, r4 = PRESETS["real3"], PRESETS["real4"]
    close3, close4 = shot_rate(r3, 8, 0.0, N=512, device="cpu"), shot_rate(r4, 8, 0.0, N=512, device="cpu")
    assert close4 > 0.35 and close4 > 2 * close3
    assert shot_rate(r4, 30, 0.0, N=512, device="cpu") < 0.05


def test_high_level_training_with_a_learned_shot(tmp_path, monkeypatch):
    from marl import train
    from marl.gpu_eval import play_games, torch_team
    monkeypatch.chdir(tmp_path)
    train.main(["--device", "cpu", "--team-size", "3", "--num-envs", "8", "--blocks", "2", "--num-steps", "8",
                "--game-time", "2", "--total-steps", "256", "--snapshot-every", "1", "--eval-every", "100",
                "--minibatch-size", "64", "--rules", "real4", "--run-name", "t", "--actions", "high", "--mirror",
                "--shot", "learned", "--heads", "3"])
    ck = torch.load(tmp_path / "runs/marl/t/model.pt", weights_only=False)
    assert ck["shot"] == "learned" and ck["heads"] == 3
    r = play_games(torch_team(ck, "cpu"), torch_team(ck, "cpu", True), 3, games=4, game_time=3.0, device="cpu", rules=PRESETS["real4"])
    assert 0.0 <= r["score"] <= 1.0


def test_learned_shot_goes_where_the_policy_aims():
    goals = {}
    for ty in (0.0, 0.6, -0.6):
        bm = _scene()
        bm.pos[0, 1] = torch.tensor([bm.L - 10.0, bm.W / 2])
        bm.ball[0] = torch.tensor([bm.L - 8.8, bm.W / 2])
        bm.pos[0, bm.n] = torch.tensor([bm.L - 4.0, 2.0])  # their keeper out of the way
        ctrl, n = controller(bm, shot="learned"), bm.n
        obs, hit_y = bm.observe(), None
        for _ in range(30):
            high = torch.zeros(1, n, 3)
            high[0, 1] = torch.tensor([3.0, 1.0, ty])
            idle = torch.zeros(1, n, 5)
            idle[..., 3] = -1
            obs, _, _, _, info = bm.step(torch.cat([ctrl(obs[:, :n], high), idle], 1))
            if bm.ball[0, 0] > bm.L - 6.0 and hit_y is None:  # the ball's line on its way in
                hit_y = bm.ball[0, 1].item()
            if info["goal"][0] != 0:
                break
        goals[ty] = (info["goal"][0].item(), hit_y)
    assert goals[0.0][0] == 1
    assert goals[0.6][1] > bm.W / 2 + 1.0 > bm.W / 2 - 1.0 > goals[-0.6][1]


def test_learned_shot_makes_shoot_a_directed_choice():
    agent = HighAgent(10 + 4 * 7, [32], 4, -0.5, shot=True)
    d = agent.dist(torch.randn(8, 10 + 4 * 7))
    a = torch.zeros(8, 3)
    a[:, 0] = 3
    b = a.clone()
    b[:, 1:] = 0.7
    assert not torch.allclose(d.log_prob(a), d.log_prob(b))


def test_per_choice_heads_start_as_the_shared_mean_and_pick_by_choice():
    from marl.nets import Mirror, high_out_sign, split_heads
    n, din = 4, 10 + 4 * 7
    one = Mirror(HighAgent(din, [32], n, -0.5).actor, din, N_FIXED + n - 1 + 2)
    three = Mirror(HighAgent(din, [32], n, -0.5, heads=3).actor, din, N_FIXED + n - 1 + 6)
    one.out_sign.copy_(high_out_sign(n))
    three.load_state_dict(split_heads(one.state_dict(), 3))
    assert torch.equal(three.out_sign, high_out_sign(n, heads=3))
    x = torch.randn(16, din)
    a, b = HighDist(one(x), torch.zeros(2)), HighDist(three(x), torch.zeros(2), heads=3)
    assert torch.allclose(a.mode(), b.mode(), atol=1e-6)
    act = a.sample()
    assert torch.allclose(a.log_prob(act), b.log_prob(act), atol=1e-5)
    out = three(x).detach().clone()
    out[..., -2:] += 5.0  # move the shoot mean only
    d = HighDist(out, torch.zeros(2), shot=True, heads=3)
    for choice, head in ((0, 0), (2, 1), (3, 2), (5, 0)):
        assert torch.allclose(d._mu(torch.full((16,), choice)), d.mus[..., head, :])


def test_residual_shot_starts_as_the_scripted_one():
    from marl.nets import split_heads
    bm = _scene()
    bm.pos[0, 1] = torch.tensor([bm.L - 14.0, bm.W / 2 + 3.0])
    bm.ball[0] = torch.tensor([bm.L - 12.8, bm.W / 2 + 3.0])
    obs = bm.observe()[:, : bm.n]
    high = torch.zeros(1, bm.n, 3)
    high[0, 1, 0] = 3
    assert torch.allclose(controller(bm, shot="residual")(obs, high), controller(bm)(obs, high))
    high[0, 1, 1:] = torch.tensor([1.0, 1.0])
    assert not torch.allclose(controller(bm, shot="residual")(obs, high), controller(bm)(obs, high))
    sd = split_heads(HighAgent(10 + 4 * 7, [32], 4, -0.5).actor.state_dict(), 3, zero_shot=True)
    assert not sd["mean.weight"][4:].any() and sd["mean.weight"][:2].any()


def test_real5_calibrates_only_the_bots_shot_model():
    from gameai.macro import geo_features
    from gameai.strong_bots import _Scene, _xg
    bm4 = _scene()
    bm4.rules = {**bm4.rules, **PRESETS["real5"], "xg_shift": 0.0}
    bm5 = BatchedMatch(4, 1, "cpu", p_random=0.0, rules=PRESETS["real5"])
    bm5.pos, bm5.ball = bm4.pos, bm4.ball
    obs = bm4.observe()[:, : bm4.n]
    S4, S5 = _Scene(bm4, obs), _Scene(bm5, obs)
    assert torch.all(_xg(bm5, S5, S5.pos)[0] > _xg(bm4, S4, S4.pos)[0])
    assert torch.allclose(geo_features(bm5, obs), geo_features(bm4, obs))


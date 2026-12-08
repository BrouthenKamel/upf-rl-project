import numpy as np
import pytest
import torch

from env.batched import PRESETS, BatchedMatch
from gameai.batched_bots import BOTS, scripted_team
from gameai.scripted_team import make_scripted_team
from marl.match import make_match_env


def _random_state(bm, rng):
    k, r = bm.B, bm.dims.player_radius
    pos = rng.uniform([r, r], [bm.L - r, bm.W - r], (k, bm.P, 2))
    ball = rng.uniform([r, r], [bm.L - r, bm.W - r], (k, 2))
    t = lambda x: torch.as_tensor(x, dtype=torch.float32)
    bm.set_state(torch.arange(k), t(pos), t(rng.uniform(-np.pi, np.pi, (k, bm.P))), t(ball), t(rng.uniform(-10, 10, (k, 2))))


@pytest.mark.parametrize("n", [2, 3, 5])
@pytest.mark.parametrize("team", [0, 1])
def test_scripted_matches_numpy(n, team):
    k, rng = 400, np.random.default_rng(n)
    bm = BatchedMatch(n, k)
    _random_state(bm, rng)
    bm.last_kick[:] = torch.where(torch.rand(k, bm.P) < 0.5, -torch.inf, 0.0)
    bm.ball = torch.where(torch.rand(k, 1) < 0.3, bm.pos[:, team * n], bm.ball)  # some kickable balls
    obs = bm.observe()[:, team * n : (team + 1) * n]
    out = scripted_team(bm)(obs).numpy()
    env = make_match_env(n)
    ref = make_scripted_team(env)
    names = [f"team{team}_player{i}" for i in range(n)]
    expected = np.stack([np.stack([ref({nm: o[i].numpy()})[nm] for i, nm in enumerate(names)]) for o in obs])
    assert np.abs(out - expected).max() < 1e-4


def _play(bm, team0, team1, steps):
    n, obs = bm.n, bm.reset()
    score = torch.zeros(bm.B, 2, dtype=torch.long)
    for _ in range(steps):
        act = torch.cat([team0(obs[:, :n]), team1(obs[:, n:])], 1)
        obs, _, _, _, info = bm.step(act)
        score += info["goal"][:, None].eq(torch.tensor([1, -1])).long()
    return score.sum(0).tolist()


def _random(n):
    return lambda obs: torch.rand(obs.shape[0], n, 5) * 2 - 1


STRONG_BOTS = ("pro_possession", "pro_direct", "pro_counter", "pro_press")
CONTROL_BOTS = ("tiki", "press", "block", "wing") + STRONG_BOTS  # play under the control rule


@pytest.mark.parametrize("name", list(BOTS))
@pytest.mark.parametrize("n", [3])
def test_bot_beats_random(name, n, capsys):
    torch.manual_seed(0)
    rules = {"control": True, "out_of_bounds": True} if name in CONTROL_BOTS else None
    bm = BatchedMatch(n, 32, max_game_time=30.0, terminate_on_goal=False, rules=rules)
    goals = _play(bm, BOTS[name](bm), _random(n), 300)
    with capsys.disabled():
        print(f"\n{name} vs random: {goals}")
    assert goals[0] >= goals[1] if name in ("wall", "bus") else goals[0] > goals[1]  # the wall and the bus only defend


@pytest.mark.parametrize("name", [b for b in BOTS if b != "scripted" and b not in CONTROL_BOTS])
def test_style_vs_scripted(name, capsys):
    torch.manual_seed(0)
    bm = BatchedMatch(3, 32, max_game_time=30.0, terminate_on_goal=False)
    goals = _play(bm, BOTS[name](bm), BOTS["scripted"](bm), 300)
    with capsys.disabled():
        print(f"\n{name} vs scripted: {goals}")


@pytest.mark.parametrize("name", STRONG_BOTS)
@pytest.mark.parametrize("n", [3, 4])
def test_strong_bot_actions(name, n):
    torch.manual_seed(0)
    bm = BatchedMatch(n, 16, max_game_time=30.0, terminate_on_goal=False, rules=PRESETS["control"])
    team, obs = BOTS[name](bm), bm.reset()
    for _ in range(100):
        act = torch.cat([team(obs[:, :n]), team(obs[:, n:])], 1)
        assert torch.isfinite(act).all() and act.abs().max() <= 1.0
        obs = bm.step(act)[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
@pytest.mark.parametrize("name", STRONG_BOTS)
def test_strong_bot_graphs(name):
    from marl.gpu_eval import graphed
    bm = BatchedMatch(4, 8, "cuda", rules=PRESETS["control"])
    team = BOTS[name](bm)
    obs = bm.reset()[:, :4]
    for _ in range(3):
        obs = bm.reset()[:, :4]
    assert (graphed(team)(obs) - team(obs)).abs().max() < 1e-4

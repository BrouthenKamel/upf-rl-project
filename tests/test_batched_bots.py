import pytest
import torch

from env.batched import PRESETS, BatchedMatch
from gameai.batched_bots import BOTS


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


STRONG_BOTS = tuple(BOTS)


@pytest.mark.parametrize("name", STRONG_BOTS)
def test_bot_beats_random(name, capsys):
    torch.manual_seed(0)
    bm = BatchedMatch(4, 32, max_game_time=30.0, terminate_on_goal=False, rules=PRESETS["real2"])
    goals = _play(bm, BOTS[name](bm), _random(4), 300)
    with capsys.disabled():
        print(f"\n{name} vs random: {goals}")
    assert goals[0] > goals[1]


@pytest.mark.parametrize("name", STRONG_BOTS)
@pytest.mark.parametrize("n", [3, 4])
def test_strong_bot_actions(name, n):
    torch.manual_seed(0)
    bm = BatchedMatch(n, 16, max_game_time=30.0, terminate_on_goal=False, rules=PRESETS["real2"])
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


def test_pro_shooter_is_pro_possession_that_shoots():
    from gameai.batched_bots import BOTS
    from gameai.strong_bots import STYLES
    a, b = STYLES["pro_shooter"], STYLES["pro_possession"]
    assert a.shoot < b.shoot and a.square == 0 and a.prog == b.prog and a.safety == b.safety
    bm = BatchedMatch(4, 2, "cpu", p_random=0.0, rules=PRESETS["real4"])
    obs = bm.reset()
    assert BOTS["pro_shooter"](bm)(obs[:, 4:]).shape == (2, 4, 5)

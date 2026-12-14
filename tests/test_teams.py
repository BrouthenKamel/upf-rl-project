import pytest
import torch

from env.batched import BatchedMatch
from env.rules import STANDARD_RULES
from gameai.teams import SCRIPTED_TEAMS, make_team


def _play(match, team0, team1, steps):
    n, obs = match.n, match.reset()
    score = torch.zeros(match.B, 2, dtype=torch.long)
    for _ in range(steps):
        act = torch.cat([team0(obs[:, :n]), team1(obs[:, n:])], 1)
        obs, _, _, _, info = match.step(act)
        score += info["goal"][:, None].eq(torch.tensor([1, -1])).long()
    return score.sum(0).tolist()


def _random(n):
    return lambda obs: torch.rand(obs.shape[0], n, 5) * 2 - 1


@pytest.mark.parametrize("name", SCRIPTED_TEAMS)
def test_scripted_team_beats_random(name, capsys):
    torch.manual_seed(0)
    match = BatchedMatch(4, 32, max_game_time=30.0, terminate_on_goal=False, rules=STANDARD_RULES)
    goals = _play(match, make_team(match, name), _random(4), 300)
    with capsys.disabled():
        print(f"\n{name} vs random: {goals}")
    assert goals[0] > goals[1]


@pytest.mark.parametrize("name", SCRIPTED_TEAMS)
@pytest.mark.parametrize("n", [3, 4])
def test_scripted_team_actions_are_finite_and_in_range(name, n):
    torch.manual_seed(0)
    match = BatchedMatch(n, 16, max_game_time=30.0, terminate_on_goal=False, rules=STANDARD_RULES)
    team, obs = make_team(match, name), match.reset()
    for _ in range(100):
        act = torch.cat([team(obs[:, :n]), team(obs[:, n:])], 1)
        assert torch.isfinite(act).all() and act.abs().max() <= 1.0
        obs = match.step(act)[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
@pytest.mark.parametrize("name", SCRIPTED_TEAMS)
def test_scripted_team_graphs(name):
    from marl.policy import graphed
    match = BatchedMatch(4, 8, "cuda", rules=STANDARD_RULES)
    team = make_team(match, name)
    obs = match.reset()[:, :4]
    for _ in range(3):
        obs = match.reset()[:, :4]
    assert (graphed(team)(obs) - team(obs)).abs().max() < 1e-4

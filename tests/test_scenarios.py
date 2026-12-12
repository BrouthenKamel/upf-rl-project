import pytest
import torch

from env.batched import BatchedMatch
from env.rules import STANDARD_RULES
from env.scenarios import TASKS, generate
from marl.curriculum import Teacher

NARROW_GOAL = {"goal_width": 8.0, "out_of_bounds": True, "keeper_reach": 1.0, "stamina": 1.0}
SETUPS = [(3, NARROW_GOAL), (4, STANDARD_RULES)]  # out-of-bounds rules only, and the full game


@pytest.mark.parametrize("n,rules", SETUPS)
@pytest.mark.parametrize("name", list(TASKS))
def test_drills_in_bounds_and_mirrored(name, n, rules):
    match = BatchedMatch(n, 2, rules=rules)
    pos, ori, ball, vel, att = generate(match, name, 512, torch.Generator().manual_seed(0))
    assert pos.shape == (512, 2 * n, 2) and ori.shape == (512, 2 * n) and ball.shape == (512, 2)
    assert (pos[..., 0] >= 0).all() and (pos[..., 0] <= match.L).all() and (pos[..., 1] >= 0).all() and (pos[..., 1] <= match.W).all()
    assert 0.4 < att.float().mean() < 0.6
    goal_x = torch.where(att == 0, match.L, 0.0)
    assert ((ball[:, 0] - goal_x).abs() <= (pos[:, :, 0] - goal_x[:, None]).abs().max(1).values + 1e-4).all() or name == "build_up"
    keeper_d = torch.where(att == 0, pos[:, n, 0], pos[:, 0, 0])  # the defending keeper stays near its goal
    assert ((keeper_d - goal_x).abs() < 5).all()
    if name == "keeper_shot":
        assert (vel[:, 0] * torch.where(att == 0, 1.0, -1.0) > 0).all()


def _run(dev, steps=120, n=3, rules=NARROW_GOAL):
    match = BatchedMatch(n, 64, dev, max_game_time=60.0, terminate_on_goal=False, p_random=0.3, rules=rules)
    t = Teacher(match, list(TASKS), 32)
    match.drill[:32] = True
    t.assign()
    if dev == "cuda":
        match.capture()
    match.reset()
    for _ in range(steps):
        obs, r, *_ = match.step(torch.rand(64, 2 * n, 5, device=dev) * 2 - 1)
    assert torch.isfinite(obs).all() and torch.isfinite(r).all()
    return match, t


@pytest.mark.parametrize("n,rules", SETUPS)
def test_drill_restarts_and_stats(n, rules):
    match, t = _run("cpu", n=n, rules=rules)
    st = match.task_stats.clone()
    assert st[TASKS_IDX("keeper_shot"), 0] > 0  # 3 s drills ended within 12 s
    assert (st[:, 1] + st[:, 2] <= st[:, 0]).all()
    assert (match.seg_task[32:] == -1).all() and (match.seg_task[:32] >= 0).all()
    log = t.update()
    assert abs(sum(v for k, v in log.items() if "/p_" in k) - 1) < 1e-6 and match.task_stats.sum() == 0


def TASKS_IDX(name):
    return list(TASKS).index(name)


def test_kickoffs_skip_drill_games():
    match = BatchedMatch(4, 64, p_random=0.0, rules=STANDARD_RULES)
    Teacher(match, list(TASKS), 32)
    match.drill[:32] = True
    match.reset()
    assert (match.restart[:32] == -1).all() and (match.restart[32:] >= 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda")
@pytest.mark.parametrize("n,rules", SETUPS)
def test_drills_cuda_graph(n, rules):
    match, _ = _run("cuda", n=n, rules=rules)
    assert match.task_stats[:, 0].sum() > 0

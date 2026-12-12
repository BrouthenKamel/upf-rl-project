import numpy as np
import pytest
import torch

from env.batched import BatchedMatch
from drivers import rusher as rusher_team
from support.match import make_match_env


def _reference_games(n, k, seed, game_time):
    """k reference games from random positions and ball velocities, kickoff restarts after goals."""
    rng = np.random.default_rng(seed)
    envs, states = [], []
    for g in range(k):
        env = make_match_env(n, max_game_time=game_time, terminate_on_goal=False, p_random=0.0)
        env.reset(seed=g)
        w, r = env.world, env.dimensions.player_radius
        pos = rng.uniform([r, r], [w.L - r, w.W - r], (env.num_players, 2))
        pos[0] = [w.L / 2 - 2.0, w.W / 2]  # one player next to the ball so kicks and touches happen early
        state = (pos, rng.uniform(-np.pi, np.pi, env.num_players), np.array([w.L / 2, w.W / 2]), rng.uniform(-15, 15, 2))
        w.reset(*state)
        env._potential = env._potentials()
        envs.append(env)
        states.append(state)
    return envs, [np.stack(s) for s in zip(*states)]


def _sync(match, refs):
    """Copy the reference games' full state into the batched games."""
    t = lambda x: torch.as_tensor(np.stack(x), dtype=torch.float64)
    w = [e.world for e in refs]
    match.pos, match.vel, match.ori, match.ang = t([x.pos for x in w]), t([x.vel for x in w]), t([x.ori for x in w]), t([x.ang_vel for x in w])
    match.ball, match.bvel, match.last_kick, match.time = t([x.ball_pos for x in w]), t([x.ball_vel for x in w]), t([x.last_kick_time for x in w]), t([x.time for x in w])
    match.potential = t([e._potential for e in refs])
    match.score = torch.tensor([e.game_state.score for e in refs])
    match.toucher = torch.tensor([-1 if e.game_state.last_toucher is None else e.game_state.last_toucher for e in refs])


@pytest.mark.parametrize("n", [2, 3, 5])
def test_batched_steps_match_reference(n):
    """Every transition (physics, goals and kickoff restarts, rewards, observations) matches the reference env.
    State is re-synced each step: contacts sit exactly at touching distance, so trajectories are chaotic at
    the last bit and a free-running comparison would diverge after a few hundred steps."""
    k, steps = 6, 400
    refs, (pos, ori, ball, bvel) = _reference_games(n, k, seed=n, game_time=steps * 0.1)
    match = BatchedMatch(n, k, dtype=torch.float64, max_game_time=steps * 0.1, terminate_on_goal=False, p_random=0.0)
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)
    match.set_state(torch.arange(k), t(pos), t(ori), t(ball), t(bvel))
    driver = rusher_team(match)
    rng = np.random.default_rng(0)
    names = refs[0].possible_agents
    obs_r = np.stack([np.stack(list(e._observations(names).values())) for e in refs])
    np.testing.assert_allclose(match.observe().numpy(), obs_r, atol=1e-6)
    goals = touches = 0
    for s in range(steps):
        acts = rng.uniform(-1, 1, (k, 2 * n, 5))
        acts[:, n - 1] = driver(t(obs_r[:, :n])).numpy()[:, n - 1]  # one player rushes the goal, so goals and restarts happen
        _sync(match, refs)
        out = [e.step(dict(zip(names, a))) for e, a in zip(refs, acts)]
        obs_b, rew_b, term_b, trunc_b, info = match.step(t(acts))
        rew_r = np.stack([[o[1][nm] for nm in names] for o in out])
        np.testing.assert_allclose(rew_b.numpy(), rew_r, atol=1e-6, err_msg=f"reward at step {s}")
        assert trunc_b.tolist() == [o[3][names[0]] for o in out] and not term_b.any()
        if s < steps - 1:
            obs_r = np.stack([np.stack([o[0][nm] for nm in names]) for o in out])
            np.testing.assert_allclose(obs_b.numpy(), obs_r, atol=1e-6, err_msg=f"obs at step {s}")
            np.testing.assert_allclose(match.pos.numpy(), np.stack([e.world.pos for e in refs]), atol=1e-9)
            assert match.score.tolist() == [e.game_state.score for e in refs]
            assert match.toucher.tolist() == [-1 if e.game_state.last_toucher is None else e.game_state.last_toucher for e in refs]
        goals += int((info["goal"] != 0).sum())
        touches += int((info["toucher"] >= 0).sum())
    assert goals > 0 and touches > 0


def test_terminate_on_goal_resets_and_reports_final_observation():
    match = BatchedMatch(3, 4, max_game_time=40.0, terminate_on_goal=True, p_random=0.0)
    match.reset()
    match.ball[0] = torch.tensor([match.L - 0.2, match.W / 2])
    match.bvel[0] = torch.tensor([20.0, 0.0])
    obs, rew, term, trunc, info = match.step(torch.zeros(4, 6, 5))
    assert term.tolist() == [True, False, False, False]
    assert match.last_components["goal"][0].tolist() == [10.0] * 3 + [-10.0] * 3
    assert info["episode"]["score"][info["done"]].tolist() == [[1, 0]] and match.score[0].tolist() == [0, 0]
    assert float(match.time[0]) == 0.0 and info["final_obs"][0, 0, -1] < 1.0 and obs[0, 0, -1] == 1.0  # time left


@pytest.mark.parametrize("rules", [{}, {"out_of_bounds": True, "goal_width": 6.0},
                                   {"out_of_bounds": True, "goal_width": 8.0, "keeper_reach": 1.0, "stamina": 1.0},
                                   {"out_of_bounds": True, "set_shift": 0.5, "kick_scale": 0.8},
                                   {"out_of_bounds": True, "control": True, "keeper_reach": 1.0, "stamina": 1.0}])
def test_cuda_graph_step_matches_eager(rules):
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    torch.manual_seed(0)
    eager = BatchedMatch(3, 64, device="cuda", p_random=0.0, rules=rules)
    graph = BatchedMatch(3, 64, device="cuda", p_random=0.0, rules=rules).capture()
    eager.reset(), graph.reset()
    for s in range(100):
        a = torch.rand(64, 6, 5, device="cuda") * 2 - 1
        oe, re, *_ = eager.step(a)
        og, rg, *_ = graph.step(a)
        torch.testing.assert_close(og, oe), torch.testing.assert_close(rg, re)


def test_shaping_telescopes_across_goals():
    """With gamma = 1, shaping summed over play is phi(now) - phi(start): goals must not pay shaping to either team."""
    torch.manual_seed(0)
    match = BatchedMatch(3, 64, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0)
    obs = match.reset()
    start, total = match.potential.sum(1).clone(), torch.zeros(64, 6, dtype=torch.float64)
    rusher = rusher_team(match)
    for _ in range(400):  # within one game: no auto-reset
        act = torch.cat([rusher(obs[:, :3]), rusher(obs[:, 3:])], 1)
        obs, r, *_ = match.step((act + 0.1 * torch.randn_like(act)).clamp(-1, 1))
        total += r - match.last_components["goal"]
    assert match.score.sum() > 3
    torch.testing.assert_close(total, match.potential.sum(1) - start)


def test_cuda_graph_runs_random_kickoffs():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    torch.manual_seed(0)
    match = BatchedMatch(4, 256, device="cuda", p_random=0.0, rules={"out_of_bounds": True, "control": True, "kickoff": True}).capture()
    obs = match.reset()
    first = match.restart.clone()
    assert (first >= 0).all() and 0.3 < (first == 0).float().mean() < 0.7
    for _ in range(50):
        obs, *_ = match.step(torch.rand(256, 8, 5, device="cuda") * 2 - 1)
    assert torch.isfinite(obs).all() and ((match.restart >= -1) & (match.restart <= 1)).all()

import numpy as np
import pytest
import torch

from env.batched import BatchedMatch
from gameai.batched_bots import BOTS
from gameai.scripted_team import make_scripted_team
from marl.match import make_match_env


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


def _sync(bm, refs):
    """Copy the reference games' full state into the batched games."""
    t = lambda x: torch.as_tensor(np.stack(x), dtype=torch.float64)
    w = [e.world for e in refs]
    bm.pos, bm.vel, bm.ori, bm.ang = t([x.pos for x in w]), t([x.vel for x in w]), t([x.ori for x in w]), t([x.ang_vel for x in w])
    bm.ball, bm.bvel, bm.last_kick, bm.time = t([x.ball_pos for x in w]), t([x.ball_vel for x in w]), t([x.last_kick_time for x in w]), t([x.time for x in w])
    bm.potential = t([e._potential for e in refs])
    bm.score = torch.tensor([e.game_state.score for e in refs])
    bm.toucher = torch.tensor([-1 if e.game_state.last_toucher is None else e.game_state.last_toucher for e in refs])


@pytest.mark.parametrize("n", [2, 3, 5])
def test_batched_steps_match_reference(n):
    """Every transition (physics, goals and kickoff restarts, rewards, observations) matches the reference env.
    State is re-synced each step: contacts sit exactly at touching distance, so trajectories are chaotic at
    the last bit and a free-running comparison would diverge after a few hundred steps."""
    k, steps = 6, 400
    refs, (pos, ori, ball, bvel) = _reference_games(n, k, seed=n, game_time=steps * 0.1)
    bm = BatchedMatch(n, k, dtype=torch.float64, max_game_time=steps * 0.1, terminate_on_goal=False, p_random=0.0)
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)
    bm.set_state(torch.arange(k), t(pos), t(ori), t(ball), t(bvel))
    scripted = make_scripted_team(refs[0])
    rng = np.random.default_rng(0)
    names = refs[0].possible_agents
    obs_r = np.stack([np.stack(list(e._observations(names).values())) for e in refs])
    np.testing.assert_allclose(bm.observe().numpy(), obs_r, atol=1e-6)
    goals = touches = 0
    for s in range(steps):
        acts = rng.uniform(-1, 1, (k, 2 * n, 5))
        for g, e in enumerate(refs):  # team 0 scripted, so goals and restarts happen
            a0 = scripted({nm: o for nm, o in zip(names[:n], obs_r[g, :n])})
            acts[g, :n] = np.stack([a0[nm] for nm in names[:n]])
        _sync(bm, refs)
        out = [e.step(dict(zip(names, a))) for e, a in zip(refs, acts)]
        obs_b, rew_b, term_b, trunc_b, info = bm.step(t(acts))
        rew_r = np.stack([[o[1][nm] for nm in names] for o in out])
        np.testing.assert_allclose(rew_b.numpy(), rew_r, atol=1e-6, err_msg=f"reward at step {s}")
        assert trunc_b.tolist() == [o[3][names[0]] for o in out] and not term_b.any()
        if s < steps - 1:
            obs_r = np.stack([np.stack([o[0][nm] for nm in names]) for o in out])
            np.testing.assert_allclose(obs_b.numpy(), obs_r, atol=1e-6, err_msg=f"obs at step {s}")
            np.testing.assert_allclose(bm.pos.numpy(), np.stack([e.world.pos for e in refs]), atol=1e-9)
            assert bm.score.tolist() == [e.game_state.score for e in refs]
            assert bm.toucher.tolist() == [-1 if e.game_state.last_toucher is None else e.game_state.last_toucher for e in refs]
        goals += int((info["goal"] != 0).sum())
        touches += int((info["toucher"] >= 0).sum())
    assert goals > 0 and touches > 0


def test_terminate_on_goal_resets_and_reports_final_observation():
    bm = BatchedMatch(3, 4, max_game_time=40.0, terminate_on_goal=True, p_random=0.0)
    bm.reset()
    bm.ball[0] = torch.tensor([bm.L - 0.2, bm.W / 2])
    bm.bvel[0] = torch.tensor([20.0, 0.0])
    obs, rew, term, trunc, info = bm.step(torch.zeros(4, 6, 5))
    assert term.tolist() == [True, False, False, False]
    assert bm.last_components["goal"][0].tolist() == [10.0] * 3 + [-10.0] * 3
    assert info["episode"]["score"][info["done"]].tolist() == [[1, 0]] and bm.score[0].tolist() == [0, 0]
    assert float(bm.time[0]) == 0.0 and info["final_obs"][0, 0, -1] < 1.0 and obs[0, 0, -1] == 1.0  # time left


@pytest.mark.parametrize("rules", [{}, {"out_of_bounds": True, "goal_width": 6.0},
                                   {"out_of_bounds": True, "goal_width": 8.0, "keeper_reach": 1.0, "stamina": 1.0, "trap": True, "kick_lockout": 0.5},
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
    bm = BatchedMatch(3, 64, "cpu", dtype=torch.float64, max_game_time=60.0, terminate_on_goal=False, p_random=0.0)
    obs = bm.reset()
    start, total = bm.potential.sum(1).clone(), torch.zeros(64, 6, dtype=torch.float64)
    rusher = BOTS["rusher"](bm)
    for _ in range(400):  # within one game: no auto-reset
        act = torch.cat([rusher(obs[:, :3]), rusher(obs[:, 3:])], 1)
        obs, r, *_ = bm.step((act + 0.1 * torch.randn_like(act)).clamp(-1, 1))
        total += r - bm.last_components["goal"]
    assert bm.score.sum() > 3
    torch.testing.assert_close(total, bm.potential.sum(1) - start)


def test_cuda_graph_runs_random_kickoffs():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    torch.manual_seed(0)
    bm = BatchedMatch(4, 256, device="cuda", p_random=0.0, rules={"out_of_bounds": True, "control": True, "kickoff": True}).capture()
    obs = bm.reset()
    first = bm.restart.clone()
    assert (first >= 0).all() and 0.3 < (first == 0).float().mean() < 0.7
    for _ in range(50):
        obs, *_ = bm.step(torch.rand(256, 8, 5, device="cuda") * 2 - 1)
    assert torch.isfinite(obs).all() and ((bm.restart >= -1) & (bm.restart <= 1)).all()

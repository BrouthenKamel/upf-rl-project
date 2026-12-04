"""Focused tests for the 2D football environment (engine, FootballEnv, single-agent tasks)."""
import numpy as np
import pytest

from env.engine import World, wrap_angle
from env.environment import FootballEnv
from env.schema import Dimensions, Physics
from env.utils import get_dimensions, get_physics
from env import tasks

BIG = 22  # full-size pitch (105 x 68, scale 1) to keep numbers easy


def big_env(team_size=1, opponent="agents", **kw):
    env = FootballEnv(team_size=team_size, opponent=opponent, pitch_players=BIG, **kw)
    env.reset(seed=0)
    return env


def make_world(n):
    return World(get_dimensions(BIG), get_physics(BIG), 0.1, n)


def ke(w):
    return 0.5 * (np.sum((1 / w.inv_mass[:-1]) * np.sum(w.vel ** 2, axis=1))
                  + (1 / w.inv_mass[-1]) * np.sum(w.ball_vel ** 2))


def momentum(w):
    return (1 / w.inv_mass[:-1, None] * w.vel).sum(0) + (1 / w.inv_mass[-1]) * w.ball_vel


# ---------------------------------------------------------------- 1. collisions

def test_head_on_player_collision_conserves_momentum_and_does_not_gain_energy():
    w = make_world(2)
    for v0, v1 in [(5.0, -5.0), (6.0, -2.0), (3.0, 0.0)]:
        w.reset([[50, 34], [51.5, 34]], [0, np.pi], [20, 10])
        w.vel[:] = [[v0, 0], [v1, 0]]
        p0, e0 = momentum(w), ke(w)
        w._resolve_collisions()
        assert np.allclose(momentum(w), p0)
        assert ke(w) <= e0 + 1e-9
        assert w.vel[0, 0] <= w.vel[1, 0] + 1e-9  # no longer approaching


def test_player_pushes_resting_ball_and_ball_takes_most_of_the_velocity_change():
    w = make_world(1)
    w.reset([[50, 34]], [0], [51.45, 34])
    w.vel[0] = [5.0, 0.0]
    p0, e0 = momentum(w), ke(w)
    v_before = w.vel[0].copy()
    touchers = w._resolve_collisions()
    assert touchers == [0]
    assert w.ball_vel[0] > 0
    assert np.allclose(momentum(w), p0) and ke(w) <= e0 + 1e-9
    # equal and opposite impulses: the light ball gets most of the velocity change
    assert abs(w.ball_vel[0]) > np.linalg.norm(w.vel[0] - v_before)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_no_overlaps_after_step_for_random_configurations(seed):
    rng = np.random.default_rng(seed)
    n = 3
    w = make_world(n)
    pos = rng.uniform([40, 25], [60, 40], size=(n, 2))
    w.reset(pos, rng.uniform(-np.pi, np.pi, n), rng.uniform([45, 28], [55, 38]))
    w.vel[:] = rng.uniform(-5, 5, (n, 2))
    w.ball_vel[:] = rng.uniform(-10, 10, 2)
    w.step(np.zeros((n, 5)))
    pts = np.vstack([w.pos, w.ball_pos])
    for i in range(n):
        for j in range(i + 1, n + 1):
            assert np.linalg.norm(pts[i] - pts[j]) >= w.radius[i] + w.radius[j] - 1e-6


# ---------------------------------------------------------------- 2. speed caps

def _run_thrust(controls, steps=40):
    env = big_env(team_size=1, opponent=None)
    w = env.world
    w.reset([[52.0, 34.0]], [0.0], [5.0, 5.0])
    for _ in range(steps):
        w.step(np.array([controls]))
    return w, env.physics


def test_forward_speed_saturates_at_player_max_speed():
    w, p = _run_thrust([1, 0, 0, 0, 0])
    speed = np.linalg.norm(w.vel[0])
    assert 0.9 * p.player_max_speed <= speed <= p.player_max_speed + 1e-9


def test_backward_speed_tops_out_near_back_ratio_times_max():
    w, p = _run_thrust([-1, 0, 0, 0, 0])
    cap = p.player_back_ratio * p.player_max_speed
    assert w.vel[0, 0] < 0
    assert 0.9 * cap <= np.linalg.norm(w.vel[0]) <= cap + 1e-9


def test_lateral_speed_tops_out_near_side_ratio_times_max():
    w, p = _run_thrust([0, 1, 0, 0, 0])
    cap = p.player_side_ratio * p.player_max_speed
    assert w.vel[0, 1] > 0  # +lateral is body-left (+y when facing +x)
    assert 0.9 * cap <= np.linalg.norm(w.vel[0]) <= cap + 1e-9


# ---------------------------------------------------------------- 3. kicking

def kick_setup(dist=1.6, ori=0.7):
    env = big_env(team_size=1, opponent=None)
    w = env.world
    player = np.array([50.0, 34.0])
    ball = player + dist * np.array([np.cos(ori), np.sin(ori)])
    w.reset([player], [ori], ball)
    return env, w


@pytest.mark.parametrize("power", [0.25, 0.6, 1.0])
def test_kick_sets_ball_speed_to_power_times_max_impulse(power):
    env, w = kick_setup()
    ev = w.step(np.array([[0, 0, 0, power, 0]]))
    assert ev.kicker == 0
    expected = power * env.physics.player_max_kick_impulse * env.physics.ball_friction_factor
    assert np.linalg.norm(w.ball_vel) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("angle", [-1.0, -0.4, 0.0, 0.5, 1.0])
def test_kick_direction_is_orientation_plus_scaled_kick_angle(angle):
    env, w = kick_setup(ori=0.7)
    w.step(np.array([[0, 0, 0, 1.0, angle]]))
    heading = np.arctan2(w.ball_vel[1], w.ball_vel[0])
    expected = 0.7 + angle * env.physics.kick_angle_range
    assert wrap_angle(heading - expected) == pytest.approx(0.0, abs=1e-6)


def test_no_kick_out_of_reach_or_without_positive_power():
    env, w = kick_setup(dist=1.9)  # > 1 + 0.5 + 0.3
    assert env.world.kick_distance == pytest.approx(1.8)
    assert w.step(np.array([[0, 0, 0, 1.0, 0]])).kicker is None
    assert np.allclose(w.ball_vel, 0)
    for power in (0.0, -1.0):
        env, w = kick_setup(dist=1.6)
        assert w.step(np.array([[0, 0, 0, power, 0]])).kicker is None
        assert np.allclose(w.ball_vel, 0)


def test_kick_cooldown_blocks_second_kick_until_it_expires():
    env, w = kick_setup()
    cooldown = env.physics.kick_cooldown
    last, ok, n_kicks = None, True, 0
    for _ in range(8):
        w.ball_pos = w.pos[0] + 1.6 * np.array([np.cos(w.ori[0]), np.sin(w.ori[0])])
        w.ball_vel[:] = 0
        t = w.time
        ev = w.step(np.array([[0, 0, 0, 1.0, 0]]))
        kicked = ev.kicker is not None
        expected = last is None or t - last >= cooldown - 1e-9
        assert kicked == expected, f"t={t}"
        if kicked:
            last, n_kicks = t, n_kicks + 1
    assert n_kicks == 2  # t=0 and t=0.5


def test_no_reward_for_kicking():
    env = big_env(team_size=1, opponent="agents")
    w = env.world
    w.reset([[50, 34], [10, 10]], [0, 0], [51.6, 34])
    _, rew, _, _, info = env.step({"team0_player0": np.array([0, 0, 0, 1, 0], np.float32),
                                   "team1_player0": np.zeros(5, np.float32)})
    assert info["team0_player0"]["kicked"]
    assert rew == {"team0_player0": 0.0, "team1_player0": 0.0}


# ---------------------------------------------------------------- 4. goals and termination

def goal_env(**kw):
    env = big_env(team_size=1, opponent="agents", **kw)
    return env


ZERO = {"team0_player0": np.zeros(5, np.float32), "team1_player0": np.zeros(5, np.float32)}


def test_ball_through_right_mouth_rewards_team0_and_penalises_team1():
    env = goal_env()
    w = env.world
    w.reset([[30, 10], [30, 50]], [0, 0], [w.L - 2, w.W / 2], [30, 0])
    _, rew, _, _, info = env.step(ZERO)
    assert rew["team0_player0"] == pytest.approx(1.0)
    assert rew["team1_player0"] == pytest.approx(-1.0)
    assert info["team0_player0"]["goal_for"] and info["team1_player0"]["goal_against"]


def test_ball_through_left_mouth_rewards_team1():
    env = goal_env()
    w = env.world
    w.reset([[30, 10], [30, 50]], [0, 0], [2, w.W / 2], [-30, 0])
    _, rew, _, _, _ = env.step(ZERO)
    assert rew["team1_player0"] == pytest.approx(1.0)
    assert rew["team0_player0"] == pytest.approx(-1.0)


def test_ball_hitting_end_wall_outside_mouth_bounces_without_goal():
    env = goal_env()
    w = env.world
    y = (w.goal_min_y - 3)
    w.reset([[30, 10], [30, 50]], [0, 0], [w.L - 2, y], [30, 0])
    _, rew, terms, _, info = env.step(ZERO)
    assert rew == {"team0_player0": 0.0, "team1_player0": 0.0}
    assert info["team0_player0"]["score"] == [0, 0]
    assert w.ball_vel[0] < 0 and w.ball_pos[0] <= w.L - env.dimensions.ball_radius + 1e-9


def test_terminate_on_goal_sets_terminations_and_ends_episode():
    env = goal_env(terminate_on_goal=True)
    w = env.world
    w.reset([[30, 10], [30, 50]], [0, 0], [w.L - 2, w.W / 2], [30, 0])
    _, _, terms, truncs, _ = env.step(ZERO)
    assert all(terms.values()) and not any(truncs.values())
    assert env.agents == []


def test_goal_without_terminate_restarts_play_and_increments_score():
    env = goal_env(terminate_on_goal=False)
    w = env.world
    w.reset([[30, 10], [30, 50]], [0, 0], [w.L - 2, w.W / 2], [30, 0])
    _, _, terms, truncs, info = env.step(ZERO)
    assert not any(terms.values()) and not any(truncs.values())
    assert info["team0_player0"]["score"] == [1, 0]
    assert env.agents  # still running
    assert np.allclose(w.ball_pos, [w.L / 2, w.W / 2]) and np.allclose(w.ball_vel, 0)


def test_time_limit_truncates_not_terminates():
    env = big_env(team_size=1, opponent="agents", max_game_time=1.0)
    for k in range(10):
        _, _, terms, truncs, _ = env.step(ZERO)
        if k < 9:
            assert not any(truncs.values()) and not any(terms.values())
    assert all(truncs.values()) and not any(terms.values())
    assert env.agents == []


# ---------------------------------------------------------------- 5. symmetry

def random_state(rng, w):
    r = 1.2
    return dict(pos=rng.uniform([r + 3, r + 3], [w.L - r - 3, w.W - r - 3], (2, 2)),
                ori=rng.uniform(-np.pi, np.pi, 2),
                vel=rng.uniform(-4, 4, (2, 2)), ang=rng.uniform(-2, 2, 2),
                ball=rng.uniform([r + 3, r + 3], [w.L - r - 3, w.W - r - 3]),
                bvel=rng.uniform(-8, 8, 2))


def apply_state(env, s):
    w = env.world
    w.reset(s["pos"], s["ori"], s["ball"], s["bvel"])
    w.vel[:] = s["vel"]
    w.ang_vel[:] = s["ang"]


def rotate_swap(env, s):
    size = np.array([env.world.L, env.world.W])
    return dict(pos=(size - s["pos"])[::-1], ori=wrap_angle(s["ori"] + np.pi)[::-1],
                vel=(-s["vel"])[::-1], ang=s["ang"][::-1],
                ball=size - s["ball"], bvel=-s["bvel"])


def world_state(w):
    return dict(pos=w.pos.copy(), ori=w.ori.copy(), vel=w.vel.copy(), ang=w.ang_vel.copy(),
                ball=w.ball_pos.copy(), bvel=w.ball_vel.copy())


@pytest.mark.parametrize("seed", range(5))
def test_team1_observation_matches_rotated_team0_observation(seed):
    rng = np.random.default_rng(seed)
    env = FootballEnv(team_size=1, opponent="agents")
    env.reset(seed=0)
    s = random_state(rng, env.world)
    apply_state(env, s)
    obs0 = env._observations(["team0_player0"])["team0_player0"]
    apply_state(env, rotate_swap(env, s))
    obs1 = env._observations(["team1_player0"])["team1_player0"]
    np.testing.assert_allclose(obs1, obs0, atol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_rotated_swapped_state_evolves_to_rotated_equivalent_state(seed):
    rng = np.random.default_rng(100 + seed)
    envA = FootballEnv(team_size=1, opponent="agents")
    envB = FootballEnv(team_size=1, opponent="agents")
    envA.reset(seed=0), envB.reset(seed=0)
    s = random_state(rng, envA.world)
    if seed % 2:  # bring the ball into contact range of player 0 to exercise kicks/collisions
        s["ball"] = s["pos"][0] + 1.6 * np.array([np.cos(s["ori"][0]), np.sin(s["ori"][0])])
    apply_state(envA, s)
    apply_state(envB, rotate_swap(envA, s))
    for _ in range(3):
        a0, a1 = rng.uniform(-1, 1, 5).astype(np.float32), rng.uniform(-1, 1, 5).astype(np.float32)
        envA.step({"team0_player0": a0, "team1_player0": a1})
        envB.step({"team0_player0": a1, "team1_player0": a0})
        expected = rotate_swap(envA, world_state(envA.world))
        got = world_state(envB.world)
        for k in expected:
            diff = np.abs(wrap_angle(expected[k] - got[k])) if k == "ori" else np.abs(expected[k] - got[k])
            assert diff.max() < 1e-6, k


# ---------------------------------------------------------------- 6. reward shaping

@pytest.mark.parametrize("name", ["open_goal", "keeper", "defender"])
@pytest.mark.parametrize("seed", [0, 1])
def test_shaping_telescopes_to_potential_difference(name, seed):
    env = tasks.make(name, max_game_time=4.0, reward_weights={"goal": 10.0, "gamma": 1.0})
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    inner = env.env
    phi0 = inner._potentials()[:, 0].copy()
    assert np.any(phi0 != 0)
    done, total_r, info = False, 0.0, {}
    while not done:
        _, r, term, trunc, info = env.step(rng.uniform(-1, 1, 5).astype(np.float32))
        total_r += r
        done = term or trunc
    if info["is_success"] or info["own_goal"]:
        pytest.skip("goal occurred; telescoping only holds without a goal")
    phiT = inner._potentials()[:, 0]
    assert info["reward_ball_proximity"] == pytest.approx(phiT[0] - phi0[0], abs=1e-6)
    assert info["reward_ball_progress"] == pytest.approx(phiT[1] - phi0[1], abs=1e-6)
    assert total_r == pytest.approx((phiT - phi0).sum(), abs=1e-6)


# ---------------------------------------------------------------- 7. determinism, spaces, API

def rollout(seed, steps=40):
    env = tasks.make("keeper")
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(123)
    acts = rng.uniform(-1, 1, (steps, 5)).astype(np.float32)
    traj = [obs]
    for a in acts:
        o, r, te, tr, _ = env.step(a)
        traj.append(np.concatenate([o, [r, te, tr]]))
        if te or tr:
            break
    return traj


def test_same_seed_and_actions_give_identical_trajectories():
    t1, t2 = rollout(7), rollout(7)
    assert len(t1) == len(t2)
    for a, b in zip(t1, t2):
        np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_initial_states():
    env = tasks.make("keeper")
    o1, _ = env.reset(seed=1)
    o2, _ = env.reset(seed=2)
    assert not np.array_equal(o1, o2)


@pytest.mark.parametrize("name", ["open_goal", "keeper", "defender"])
def test_task_observations_are_float32_in_declared_box(name):
    env = tasks.make(name)
    space = env.observation_space
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    for k in range(150):
        assert obs.dtype == np.float32 and obs.shape == space.shape
        assert obs.min() >= -1 and obs.max() <= 1
        assert space.contains(obs)
        obs, _, te, tr, _ = env.step(rng.uniform(-1, 1, 5).astype(np.float32))
        if te or tr:
            obs, _ = env.reset()


def test_pettingzoo_parallel_api():
    try:
        from pettingzoo.test import parallel_api_test
    except ImportError:
        pytest.skip("pettingzoo.test unavailable")
    env = FootballEnv(team_size=2, opponent="agents")
    parallel_api_test(env, num_cycles=50)


def test_unequal_teams_name_and_index_players_consistently():
    env = FootballEnv(team_size=1, opponent="agents", opponent_size=2)
    assert env.possible_agents == ["team0_player0", "team1_player0", "team1_player1"]
    assert [env._index(a) for a in env.possible_agents] == [0, 1, 2]
    assert list(env.teams) == [0, 1, 1]
    obs, _ = env.reset(seed=0)
    assert all(o.shape == (7 * 3 + 17,) for o in obs.values())


def test_defender_task_has_keeper_and_goal_side_defender():
    env = tasks.make("defender")
    env.reset(seed=0)
    w = env.unwrapped.env.world
    assert w.pos.shape == (3, 2)
    assert w.pos[1, 0] > w.pos[2, 0] > w.ball_pos[0]  # keeper behind defender behind ball

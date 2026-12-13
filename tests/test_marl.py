import numpy as np
import torch

from env.environment import FootballEnv
from support.match import make_match_env, neural_actor, neural_team, play
from marl.eval.tournament import elo
from rl.common.nets import Agent


def test_team_proximity_uses_closest_teammate():
    env = FootballEnv(team_size=2, opponent="agents", team_proximity=True, reward_weights={"ball_proximity": 1.0})
    env.reset(seed=0)
    d = np.linalg.norm(env.world.pos - env.world.ball_pos, axis=1)
    expected = -np.repeat([d[:2].min(), d[2:].min()], 2) / env.diagonal
    assert np.allclose(env._potentials()[0], expected)


def test_neural_team_acts_for_every_player_in_bounds():
    env = make_match_env(3)
    obs, _ = env.reset(seed=0)
    acts = neural_team(_random_ckpt(3))({n: o for n, o in obs.items() if n.startswith("team1")})
    assert sorted(acts) == ["team1_player0", "team1_player1", "team1_player2"]
    assert all(a.shape == (5,) and np.abs(a).max() <= 1 for a in acts.values())


def test_elo_orders_players_by_results():
    r = elo(["a", "b", "c"], [("b", "a", 0.9, 10), ("c", "b", 0.9, 10), ("c", "a", 0.95, 10)])
    assert r["a"] == 0 and r["a"] < r["b"] < r["c"]
    even = elo(["a", "b"], [("a", "b", 0.5, 10)])
    assert abs(even["b"]) < 1
    many = elo(["a", "b"], [("b", "a", 0.633, 256)])  # many games per pair: converges to the closed form
    assert abs(many["b"] - 400 * np.log10(0.633 / 0.367)) < 0.5


def test_spacing_potential_penalises_close_teammates_only():
    env = FootballEnv(team_size=2, opponent="agents", reward_weights={"spacing": 1.0})
    env.reset(seed=0)
    r0 = 0.1 * env.world.L
    env.world.pos[:] = [[10, 10], [10 + r0 / 2, 10], [10, 11], [40, 10]]  # mates 0-1 at r0/2; 2 is near 0 but an opponent
    phi = env._potentials()[2]
    assert np.allclose(phi, [-0.5, -0.5, 0.0, 0.0])


def _random_ckpt(team_size, seed=0):
    torch.manual_seed(seed)
    d = make_match_env(team_size)._obs_dim
    agent = Agent(d + team_size, 5, [16], 0.0)
    rng = np.random.default_rng(seed)
    return {"actor": agent.actor.state_dict(), "log_std": agent.log_std.data, "obs_dim": d + team_size, "act_dim": 5,
            "out_dim": 5, "hidden": [16], "team_size": team_size, "actions": "motor", "arch": "mlp", "mirror": False,
            "geometry_features": False, "obs_rms": {"mean": rng.normal(size=d), "var": rng.uniform(0.5, 2, d), "count": 10.0}}


def test_stochastic_games_depend_on_seed_not_on_process_rng():
    ckpt = _random_ckpt(2)
    env = make_match_env(2, max_game_time=3.0, terminate_on_goal=False, p_random=0.0)

    def final_positions(seed, process_seed):
        np.random.seed(process_seed)
        play(env, neural_team(ckpt, False), neural_team(ckpt, False), seed)
        return env.world.pos.copy()

    assert np.array_equal(final_positions(5, 1), final_positions(5, 2))
    assert not np.array_equal(final_positions(5, 1), final_positions(6, 1))
    np.random.seed(1)
    expected = np.random.rand()
    np.random.seed(1)
    play(env, neural_team(ckpt, False), neural_team(ckpt, False), 5)
    assert np.random.rand() == expected  # the caller's RNG stream is untouched

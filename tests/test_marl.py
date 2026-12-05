import numpy as np
import torch

from env.environment import FootballEnv
from env.opponents import make_noop_opponent
from gameai.scripted_team import make_scripted_team
from marl.match import head_to_head, make_match_env, neural_actor, neural_team, play
from marl.transfer import _layout, grow
from marl.tournament import elo
from marl.vec import MatchVecEnv
from rl.ppo.train import Agent


def test_team_proximity_uses_closest_teammate():
    env = FootballEnv(team_size=2, opponent="agents", team_proximity=True, reward_weights={"ball_proximity": 1.0})
    env.reset(seed=0)
    d = np.linalg.norm(env.world.pos - env.world.ball_pos, axis=1)
    expected = -np.repeat([d[:2].min(), d[2:].min()], 2) / env.diagonal
    assert np.allclose(env._potentials()[0], expected)


def test_match_vec_env_shapes_and_autoreset():
    env = MatchVecEnv(lambda: make_match_env(2, max_game_time=0.5), num_envs=3, num_workers=2)
    obs = env.reset()
    assert obs.shape == (3, 4, 7 * 4 + 17)
    ended = []
    for _ in range(6):
        obs, rew, term, trunc, final, done_info = env.step(np.zeros((3, 4, 5), np.float32))
        ended += done_info
    env.close()
    assert rew.shape == (3, 4) and final.shape == obs.shape
    assert len(ended) >= 3 and all(e["length"] == 5 for e in ended)  # 0.5 s at dt = 0.1, truncated


def test_scripted_team_beats_standing_team():
    out = head_to_head(make_scripted_team(make_match_env(3)), make_noop_opponent(), 3, games=2, game_time=30.0)
    assert out["goals_for"] > 0 and out["goals_against"] == 0


def test_neural_team_acts_for_every_player_in_bounds():
    env = make_match_env(3)
    agent = Agent(env._obs_dim, 5, [16], 0.0)
    ckpt = {"actor": agent.actor.state_dict(), "log_std": agent.log_std.data, "obs_dim": env._obs_dim, "act_dim": 5,
            "hidden": [16], "obs_rms": {"mean": np.zeros(env._obs_dim), "var": np.ones(env._obs_dim)}}
    obs, _ = env.reset(seed=0)
    acts = neural_team(ckpt)({n: o for n, o in obs.items() if n.startswith("team1")})
    assert sorted(acts) == ["team1_player0", "team1_player1", "team1_player2"]
    assert all(a.shape == (5,) and np.abs(a).max() <= 1 for a in acts.values())


def test_elo_orders_players_by_results():
    r = elo(["a", "b", "c"], [("b", "a", 0.9, 10), ("c", "b", 0.9, 10), ("c", "a", 0.95, 10)])
    assert r["a"] == 0 and r["a"] < r["b"] < r["c"]
    even = elo(["a", "b"], [("a", "b", 0.5, 10)])
    assert abs(even["b"]) < 1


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
            "hidden": [16], "team_size": team_size, "agent_ids": True,
            "obs_rms": {"mean": rng.normal(size=d), "var": rng.uniform(0.5, 2, d), "count": 10.0}}


def test_grown_policy_matches_original_and_ignores_new_players():
    small, cols2 = _random_ckpt(2), _layout(2)[0]
    big, cols3 = grow(small, 3), _layout(3)[0]
    obs, _ = make_match_env(3).reset(seed=0)
    o3 = np.stack([obs[f"team0_player{i}"] for i in range(3)])
    a = neural_actor(big)(o3)

    moved = o3.copy()
    new = [j for (blk, k, _), j in cols3.items() if (blk, k) in (("mate", 1), ("opp", 2))]
    moved[:, new] += 5.0
    assert np.allclose(a, neural_actor(big)(moved), atol=1e-5)

    o2 = np.zeros((2, make_match_env(2)._obs_dim))
    for key, j in cols2.items():
        if key[0] != "id":
            o2[:, j] = o3[:2, cols3[key]]
    assert np.allclose(a[:2], neural_actor(small)(o2), atol=1e-5)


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

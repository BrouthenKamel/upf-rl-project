"""N-v-N matches: environment factory, team policies and head-to-head evaluation."""
from typing import Callable, Dict

import numpy as np
import torch

from env.environment import FootballEnv, spawn_kickoff, spawn_random

TeamPolicy = Callable[[Dict[str, np.ndarray]], Dict[str, np.ndarray]]
REWARDS = {"goal": 10.0, "ball_proximity": 1.0, "ball_progress": 5.0, "gamma": 1.0}


def spawn_mixed(p_random: float):
    """Kickoff, or (with probability p_random) players and ball placed uniformly at random."""
    def spawn(rng, env):
        return spawn_random(rng, env) if rng.random() < p_random else spawn_kickoff(rng, env)
    return spawn


def make_match_env(team_size: int, max_game_time: float = 40.0, terminate_on_goal: bool = True,
                   p_random: float = 0.5, render_mode=None, spacing: float = 0.0) -> FootballEnv:
    return FootballEnv(team_size=team_size, opponent="agents", spawn=spawn_mixed(p_random), render_mode=render_mode,
                       max_game_time=max_game_time, terminate_on_goal=terminate_on_goal,
                       reward_weights={**REWARDS, "spacing": spacing}, team_proximity=True)


def neural_actor(ckpt: dict, deterministic: bool = True) -> Callable[[np.ndarray], np.ndarray]:
    """Team observations (..., n_players, obs_dim), in player order -> actions (..., n_players, act_dim)."""
    from rl.ppo.train import mlp
    actor = mlp(ckpt["obs_dim"], ckpt["hidden"], ckpt["act_dim"], 0.01)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    mean, std = ckpt["obs_rms"]["mean"], np.sqrt(ckpt["obs_rms"]["var"] + 1e-8)
    noise = ckpt["log_std"].clamp(-5, 1).exp().numpy()

    def act(obs):
        x = np.clip((obs - mean) / std, -10, 10)
        if ckpt.get("agent_ids"):  # one-hot player index within the team
            ids = np.broadcast_to(np.eye(obs.shape[-2]), (*obs.shape[:-1], obs.shape[-2]))
            x = np.concatenate([x, ids], -1)
        with torch.no_grad():
            a = actor(torch.as_tensor(x, dtype=torch.float32)).numpy()
        if not deterministic:
            a = a + noise * np.random.randn(*a.shape)
        return np.clip(a, -1, 1)
    return act


def neural_team(ckpt: dict, deterministic: bool = True) -> TeamPolicy:
    """Team policy from a self-play checkpoint (shared actor over all players of a side)."""
    act = neural_actor(ckpt, deterministic)
    return lambda observations: dict(zip(observations, act(np.stack(list(observations.values())))))


def random_team(seed: int = 0) -> TeamPolicy:
    rng = np.random.default_rng(seed)
    return lambda observations: {n: rng.uniform(-1, 1, 5).astype(np.float32) for n in observations}


def play(env: FootballEnv, team0: TeamPolicy, team1: TeamPolicy, seed: int) -> dict:
    """One game; returns goals per team and passes/turnovers (consecutive touches by mates/opponents).
    Stochastic policies draw from numpy's global RNG, which forked workers share: it is seeded per game."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        return _play(env, team0, team1, seed)
    finally:
        np.random.set_state(state)


def _play(env, team0, team1, seed):
    obs, _ = env.reset(seed=seed)
    passes, turnovers, last = np.zeros(2, int), np.zeros(2, int), None
    while env.agents:
        actions = {**team0({n: o for n, o in obs.items() if n.startswith("team0")}),
                   **team1({n: o for n, o in obs.items() if n.startswith("team1")})}
        obs, _, _, _, _ = env.step(actions)
        toucher = env.game_state.last_toucher
        if toucher is not None and last is not None and toucher != last:
            t = env.teams[last]
            if env.teams[toucher] == t:
                passes[t] += 1
            else:
                turnovers[t] += 1
        last = toucher if toucher is not None else last
    return {"goals": np.array(env.game_state.score), "passes": passes, "turnovers": turnovers}


def head_to_head(a: TeamPolicy, b: TeamPolicy, team_size: int, games: int = 20, game_time: float = 60.0,
                 seed: int = 10_000) -> dict:
    """`a` vs `b` over full games (play restarts at kickoff after a goal), sides swapped every game."""
    env = make_match_env(team_size, max_game_time=game_time, terminate_on_goal=False, p_random=0.0)
    gf = ga = wins = draws = passes = 0
    for g in range(games):
        flip = g % 2
        out = play(env, *((b, a) if flip else (a, b)), seed=seed + g)
        mine, theirs = out["goals"][flip], out["goals"][1 - flip]
        gf, ga, passes = gf + mine, ga + theirs, passes + out["passes"][flip]
        wins, draws = wins + (mine > theirs), draws + (mine == theirs)
    env.close()
    return {"win": wins / games, "draw": draws / games, "loss": 1 - (wins + draws) / games,
            "goals_for": gf / games, "goals_against": ga / games, "passes": passes / games,
            "score": (wins + 0.5 * draws) / games}

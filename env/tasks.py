"""Single-agent Gymnasium tasks built on FootballEnv."""
from typing import Optional

import gymnasium
import numpy as np

from env.environment import FootballEnv
from env.opponents import defender_policy, keeper_policy, make_lineup

DEFAULT_REWARDS = {"goal": 10.0, "ball_proximity": 1.0, "ball_progress": 5.0, "gamma": 1.0}


def spawn_attack(rng: np.random.Generator, env: FootballEnv):
    """Striker anywhere in the left 60% with a random heading, ball at rest in the middle-attacking zone,
    the keeper (if present) in front of the right goal and the defender (if present) goal-side of the ball."""
    w, r = env.world, env.dimensions.player_radius
    defended = env.opponent_size == 2
    ball = rng.uniform([0.3 * w.L, 0.2 * w.W], [(0.6 if defended else 0.8) * w.L, 0.8 * w.W])
    while True:
        striker = rng.uniform([r, r], [0.6 * w.L, w.W - r])
        if np.linalg.norm(striker - ball) > 3.0:
            break
    pos, ori = [striker], [rng.uniform(-np.pi, np.pi)]
    if env.opponent_size >= 1:
        pos.append([w.L - 2.5, w.W / 2])
        ori.append(np.pi)
    if defended:
        pos.append([rng.uniform(0.65, 0.75) * w.L, np.clip(ball[1] + rng.uniform(-3, 3), r, w.W - r)])
        ori.append(np.pi)
    return np.array(pos), np.array(ori), ball, np.zeros(2)


class SingleAgentFootball(gymnasium.Env):
    """One controlled striker (team 0) attacking the right goal; the episode ends at the first goal."""

    metadata = FootballEnv.metadata

    def __init__(self, keeper: bool = True, defender: bool = False, max_game_time: float = 30.0,
                 reward_weights: Optional[dict] = None, render_mode: Optional[str] = None,
                 keeper_kwargs: Optional[dict] = None, defender_kwargs: Optional[dict] = None,
                 defender_speed_range: Optional[tuple] = None):
        self.render_mode = render_mode
        probe = FootballEnv(team_size=1, opponent=None, pitch_players=2)
        scale = (probe.diagonal, probe.physics.player_max_speed)
        lineup = {}
        if keeper:
            lineup["team1_player0"] = keeper_policy(*scale, **(keeper_kwargs or {}))
        self._defender, self._defender_speed_range = None, defender_speed_range
        if defender:
            self._defender = lineup["team1_player1"] = defender_policy(*scale, **(defender_kwargs or {}))
        self.env = FootballEnv(
            team_size=1, opponent=make_lineup(lineup) if lineup else None, opponent_size=len(lineup) or None,
            render_mode=render_mode, spawn=spawn_attack,
            max_game_time=max_game_time, terminate_on_goal=True, pitch_players=2,
            reward_weights={**DEFAULT_REWARDS, **(reward_weights or {})},
        )
        self.agent = self.env.possible_agents[0]
        self.observation_space = self.env.observation_space(self.agent)
        self.action_space = self.env.action_space(self.agent)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs, infos = self.env.reset(seed=None if seed is None else int(seed), options=options)
        if self._defender is not None and self._defender_speed_range is not None:
            self._defender.speed = self.env.np_random.uniform(*self._defender_speed_range)  # curriculum by randomization
        return obs[self.agent], infos[self.agent]

    def step(self, action):
        obs, rewards, terms, truncs, infos = self.env.step({self.agent: action})
        raw = infos[self.agent]
        info = {"is_success": raw["goal_for"], "own_goal": raw["goal_against"], "kicked": raw["kicked"],
                "game_time": raw["game_time"], **{f"reward_{k}": v for k, v in raw["reward_components"].items()}}
        return obs[self.agent], rewards[self.agent], terms[self.agent], truncs[self.agent], info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


TASKS = {
    "open_goal": lambda **kw: SingleAgentFootball(keeper=False, **kw),
    "keeper": lambda **kw: SingleAgentFootball(keeper=True, **kw),
    "defender": lambda **kw: SingleAgentFootball(keeper=True, defender=True, **kw),
}


def make(name: str, **kwargs) -> gymnasium.Env:
    return TASKS[name](**kwargs)

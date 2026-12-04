from typing import Callable

import gymnasium as gym
from gymnasium.wrappers import RecordEpisodeStatistics, RescaleAction


def make_env(env_id: str, seed: int, **kwargs) -> Callable[[], gym.Env]:
    """Env factory. `gym:<name>` -> gymnasium env rescaled to [-1, 1]; else env.tasks.make."""

    def thunk():
        if env_id.startswith("gym:"):
            env = RescaleAction(gym.make(env_id[4:], **kwargs), -1.0, 1.0)
        else:
            from env.tasks import make as make_task

            env = make_task(env_id, **kwargs)
        env = RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk

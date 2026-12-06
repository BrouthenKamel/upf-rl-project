"""Single-agent Gymnasium tasks built on FootballEnv."""
from typing import Optional, Union

import gymnasium
import numpy as np

from env.environment import PLAYER_FEATURES, FootballEnv
from env.opponents import defender_policy, keeper_policy, make_lineup

DEFAULT_REWARDS = {"goal": 10.0, "ball_proximity": 1.0, "ball_progress": 5.0, "gamma": 1.0}
DEFENDER_SPEED = 0.85  # default speed of the scripted defender; trained defenders get the same handicap
# the defender's features in the striker's observation: players come self first, then the keeper, then the defender
DEFENDER_OBS = slice(2 * PLAYER_FEATURES, 3 * PLAYER_FEATURES)


def learned_player(run_dir: str, checkpoint: str = "model.pt", speed: float = 1.0):
    """A frozen trained policy as a per-player `obs -> action` function, like the scripted opponents.
    `speed` scales its movement commands, as `speed` does for the scripted defender."""
    from rl.common.policy import load_policy  # lazy: env does not otherwise depend on rl

    act = load_policy(run_dir, checkpoint)

    def play(obs: np.ndarray) -> np.ndarray:
        action = act(obs).astype(np.float32)
        action[:2] *= speed
        return action
    return play


def stand_still(obs: np.ndarray) -> np.ndarray:
    """A player that does nothing (no movement, no kicks)."""
    return np.zeros(5, dtype=np.float32)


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
                 defender_speed_range: Optional[tuple] = None, defender_run: Union[str, list, None] = None,
                 defender_checkpoint: str = "model.pt", scripted_share: float = 0.0, defender_presence: float = 1.0,
                 defender_start: float = 1.0, defender_wander: float = 0.0, defender_obs_noise: float = 0.0):
        self.render_mode = render_mode
        probe = FootballEnv(team_size=1, opponent=None, pitch_players=2)
        scale = (probe.diagonal, probe.physics.player_max_speed)
        lineup = {}
        if keeper:
            lineup["team1_player0"] = keeper_policy(*scale, **(keeper_kwargs or {}))
        self._defender, self._defender_speed_range, self._learned = None, defender_speed_range, []
        self._defender_presence, self._benched = defender_presence, False
        self._defender_start = defender_start
        # share of episodes in which the defender starts anywhere on the pitch and moves at random, so the striker
        # sees defenders in places the scripted one never goes (the self-play defenders exploit exactly that)
        self._defender_wander, self._wandering = defender_wander, False
        # std of Gaussian noise added to what the striker sees of the defender, so it cannot rely on exact details
        # of the defender's position and movement (which the self-play defenders exploit)
        self._defender_obs_noise = defender_obs_noise if defender else 0.0
        if defender:
            self._defender = defender_policy(*scale, **(defender_kwargs or {}))
            # trained defenders (see DefenderSeat), as slow as the scripted one. With several, or with
            # scripted_share > 0, each episode picks one at reset: the scripted defender with probability
            # scripted_share, otherwise one of the trained ones at random.
            runs = [defender_run] if isinstance(defender_run, str) else (defender_run or [])
            self._learned = [learned_player(r, defender_checkpoint, speed=DEFENDER_SPEED) for r in runs]
            self._scripted_share = scripted_share
            self._playing = self._learned[0] if self._learned else self._defender
            lineup["team1_player1"] = lambda obs: self._playing(obs)
        self.env = FootballEnv(
            team_size=1, opponent=make_lineup(lineup) if lineup else None, opponent_size=len(lineup) or None,
            render_mode=render_mode, spawn=self._spawn,
            max_game_time=max_game_time, terminate_on_goal=True, pitch_players=2,
            reward_weights={**DEFAULT_REWARDS, **(reward_weights or {})},
        )
        self.agent = self.env.possible_agents[0]
        self.observation_space = self.env.observation_space(self.agent)
        self.action_space = self.env.action_space(self.agent)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # progressive difficulty (rl.common.curriculum): the defender sits this episode out with prob. 1 - presence
        self._benched = self._defender_presence < 1 and self.np_random.random() >= self._defender_presence
        self._wandering = self._defender_wander > 0 and self.np_random.random() < self._defender_wander
        obs, infos = self.env.reset(seed=None if seed is None else int(seed), options=options)
        if self._defender is not None:  # choose this episode's defender
            self._playing = self._defender
            rng = self.env.np_random
            if self._learned and rng.random() >= self._scripted_share:
                self._playing = self._learned[rng.integers(len(self._learned))]
            if self._benched:
                self._playing = stand_still
            elif self._wandering:
                self._playing = self._random_action
        if self._defender is not None and self._defender_speed_range is not None:
            self._defender.speed = self.env.np_random.uniform(*self._defender_speed_range)  # curriculum by randomization
        return self._observe(obs[self.agent]), infos[self.agent]

    def set_defender_speed(self, speed: float):
        """Fix the defender's speed from the next reset on (used by rl.common.curriculum)."""
        self._defender_speed_range = (speed, speed)

    def set_defender_min_speed(self, speed: float):
        """Draw the defender's speed in [speed, DEFENDER_SPEED] every episode, from the next reset on (used by
        rl.common.curriculum): lowering `speed` adds slower defenders without dropping the fast ones."""
        self._defender_speed_range = (speed, DEFENDER_SPEED)

    def set_defender_presence(self, presence: float):
        """Share of episodes in which the defender plays, from the next reset on (used by rl.common.curriculum)."""
        self._defender_presence = presence

    def set_defender_start(self, start: float):
        """Where the defender starts, from the next reset on (used by rl.common.curriculum): 1 = its normal spot,
        0 = out of position, in the corner of its own goal line farthest from the ball (it plays, but needs a few
        seconds to get back between the ball and the goal), in between = on the straight line between the two."""
        self._defender_start = start

    def _observe(self, obs):
        """The striker's observation, with noise on the defender's features if defender_obs_noise > 0."""
        if self._defender_obs_noise > 0:
            obs = obs.copy()
            obs[DEFENDER_OBS] += self.np_random.normal(0, self._defender_obs_noise, PLAYER_FEATURES)
            np.clip(obs, -1, 1, out=obs)
        return obs

    def _random_action(self, obs):
        """The wandering defender: uniform random moves and kicks."""
        return self.env.np_random.uniform(-1, 1, 5).astype(np.float32)

    def _spawn(self, rng, env):
        """spawn_attack, but a benched defender waits out of play in the corner behind the striker's own goal line,
        and with defender_start < 1 the defender starts out of position (see set_defender_start)."""
        pos, ori, ball, ball_vel = spawn_attack(rng, env)
        if self._defender is not None:
            w, r = env.world, env.dimensions.player_radius
            if self._benched:
                pos[-1] = [r, r]
            elif self._wandering:  # anywhere, at least 3 m from the ball and the other players
                while True:
                    pos[-1] = rng.uniform([r, r], [w.L - r, w.W - r])
                    if min(np.linalg.norm(pos[:-1] - pos[-1], axis=1).min(), np.linalg.norm(ball - pos[-1])) > 3:
                        break
            elif self._defender_start < 1:
                far_corner = np.array([w.L - r, r if ball[1] > w.W / 2 else w.W - r])
                pos[-1] = far_corner + self._defender_start * (pos[-1] - far_corner)
        return pos, ori, ball, ball_vel

    def step(self, action):
        obs, rewards, terms, truncs, infos = self.env.step({self.agent: action})
        raw = infos[self.agent]
        info = {"is_success": raw["goal_for"], "own_goal": raw["goal_against"], "kicked": raw["kicked"],
                "game_time": raw["game_time"], **{f"reward_{k}": v for k, v in raw["reward_components"].items()}}
        return self._observe(obs[self.agent]), rewards[self.agent], terms[self.agent], truncs[self.agent], info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


class DefenderSeat(gymnasium.Env):
    """The `defender` task seen from the other side: the learner is the defender (team 1, next to the scripted
    keeper) against a frozen trained striker. Same spawn, pitch, time limit and reward as `defender`; for team 1
    the shaping pays for being near the ball and for moving it away from its own goal.
    Success: the episode ends without conceding."""

    metadata = FootballEnv.metadata
    agent = "team1_player1"

    def __init__(self, striker_run: str, striker_checkpoint: str = "model.pt", speed: float = DEFENDER_SPEED,
                 max_game_time: float = 30.0, reward_weights: Optional[dict] = None, render_mode: Optional[str] = None):
        self.render_mode, self.speed = render_mode, speed
        self.env = FootballEnv(
            team_size=1, opponent="agents", opponent_size=2, render_mode=render_mode, spawn=spawn_attack,
            max_game_time=max_game_time, terminate_on_goal=True, pitch_players=2,
            reward_weights={**DEFAULT_REWARDS, **(reward_weights or {})},
        )
        self.striker = learned_player(striker_run, striker_checkpoint)
        self.keeper = keeper_policy(self.env.diagonal, self.env.physics.player_max_speed)
        self.observation_space = self.env.observation_space(self.agent)
        self.action_space = self.env.action_space(self.agent)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._obs, infos = self.env.reset(seed=None if seed is None else int(seed), options=options)
        return self._obs[self.agent], infos[self.agent]

    def step(self, action):
        action = np.array(action, dtype=np.float32)
        action[:2] *= self.speed  # same handicap as the scripted defender
        actions = {"team0_player0": self.striker(self._obs["team0_player0"]),
                   "team1_player0": self.keeper(self._obs["team1_player0"]), self.agent: action}
        self._obs, rewards, terms, truncs, infos = self.env.step(actions)
        raw = infos[self.agent]
        info = {"is_success": not raw["goal_against"], "goal_against": raw["goal_against"],
                "game_time": raw["game_time"], **{f"reward_{k}": v for k, v in raw["reward_components"].items()}}
        return self._obs[self.agent], rewards[self.agent], terms[self.agent], truncs[self.agent], info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


TASKS = {
    "open_goal": lambda **kw: SingleAgentFootball(keeper=False, **kw),
    "keeper": lambda **kw: SingleAgentFootball(keeper=True, **kw),
    "defender": lambda **kw: SingleAgentFootball(keeper=True, defender=True, **kw),
    "defend": lambda **kw: DefenderSeat(**kw),  # the learner is the defender; needs striker_run
}


def make(name: str, **kwargs) -> gymnasium.Env:
    return TASKS[name](**kwargs)

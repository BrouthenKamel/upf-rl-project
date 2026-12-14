import functools
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from env import config as C
from env.engine import World, wrap_angle
from env.schema import GameState
from env.utils import get_dimensions, get_physics, get_simulation

# spawn(rng, env) -> (player_pos (P,2), player_ori (P,), ball_pos (2,), ball_vel (2,))
SpawnFn = Callable[[np.random.Generator, "FootballEnv"], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]

PLAYER_FEATURES = 7  # pos(2), vel(2), cos, sin, angular velocity
EXTRA_FEATURES = 4 + 5 + 3 + 3 + 1 + 1  # ball, ego ball, ego opponent goal, ego own goal, can kick, time left
ACTION_DIM = 5  # forward, lateral, turn, kick power, kick angle


class FootballEnv(ParallelEnv):
    """2D football environment implementing the PettingZoo Parallel API.

    Team 0 attacks the right goal (x = L), team 1 the left goal (x = 0). Every agent observes the
    pitch in its own team frame (team 1 sees the field rotated by 180 degrees), so one policy can
    play either side; actions are body-relative and need no transformation.

    Args:
        team_size: players per team.
        opponent: None (no opponents), "agents" (both teams are PettingZoo agents) or a callable
            policy (observations: dict[str, ndarray]) -> dict[str, ndarray] controlling team 1.
        spawn: "kickoff", "random" or a SpawnFn; also used to restart play after a goal.
        terminate_on_goal: end the episode at the first goal instead of restarting play.
        reward_weights: overrides for {"goal", "ball_proximity", "ball_progress", "spacing", "gamma"}. "spacing"
            penalises each player for teammates closer than 10% of the pitch length (0 by default).
        pitch_players: number of players the pitch is sized for (defaults to the players on it).
        opponent_size: players in team 1 (defaults to team_size).
        team_proximity: ball-proximity potential uses the team's closest player (shared by the team)
            instead of each player's own distance, so teammates are not all drawn to the ball.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": C.FPS, "name": "football_2d_v1"}

    def __init__(
        self,
        team_size: int = 1,
        opponent: Union[None, str, Callable] = "agents",
        render_mode: Optional[str] = None,
        spawn: Union[str, SpawnFn] = "kickoff",
        max_game_time: Optional[float] = None,
        terminate_on_goal: bool = False,
        reward_weights: Optional[Dict[str, float]] = None,
        pitch_players: Optional[float] = None,
        opponent_size: Optional[int] = None,
        team_proximity: bool = False,
    ):
        super().__init__()
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        if opponent is None:
            self._opponent_mode, self._opponent_policy = "none", None
        elif opponent == "agents":
            self._opponent_mode, self._opponent_policy = "agents", None
        elif callable(opponent):
            self._opponent_mode, self._opponent_policy = "policy", opponent
        else:
            raise ValueError(f"opponent must be None, 'agents' or a callable, got {opponent!r}")

        self.team_size = team_size
        self.render_mode = render_mode
        self.terminate_on_goal = terminate_on_goal
        self._spawn = {"kickoff": spawn_kickoff, "random": spawn_random}.get(spawn, spawn)
        assert callable(self._spawn), f"unknown spawn {spawn!r}"

        num_teams = 1 if self._opponent_mode == "none" else 2
        self.opponent_size = 0 if num_teams == 1 else (opponent_size or team_size)
        self.num_players = team_size + self.opponent_size
        self.teams = np.repeat([0, 1], [team_size, self.opponent_size])
        pitch_players = pitch_players or (self.num_players if num_teams == 2 else 1.5 * self.num_players)
        self.dimensions = get_dimensions(pitch_players)
        self.physics = get_physics(pitch_players)
        self.simulation = get_simulation()
        if max_game_time is not None:
            self.simulation.max_game_time = max_game_time
        self.world = World(self.dimensions, self.physics, self.simulation.dt, self.num_players)
        self.diagonal = float(np.hypot(self.world.L, self.world.W))
        self._pos_scale = np.array([2 / self.world.L, 2 / self.world.W])
        self._attack_goals = np.where(self.teams[:, None] == 0, [self.world.L, self.world.W / 2], [0.0, self.world.W / 2])
        # per player: self, teammates, then opponents
        self._obs_order = [[i] + [j for j in range(self.num_players) if self.teams[j] == self.teams[i] and j != i]
                           + [j for j in range(self.num_players) if self.teams[j] != self.teams[i]]
                           for i in range(self.num_players)]

        self.rewards_cfg = {"goal": C.GOAL_REWARD, "ball_proximity": C.BALL_PROXIMITY_WEIGHT,
                            "ball_progress": C.BALL_PROGRESS_WEIGHT, "spacing": 0.0, "gamma": C.SHAPING_GAMMA}
        self.rewards_cfg.update(reward_weights or {})
        self.team_proximity = team_proximity

        names = [f"team{t}_player{i}" for t, n in enumerate((team_size, self.opponent_size)) for i in range(n)]
        self._names = names
        self.possible_agents = names if self._opponent_mode == "agents" else names[:team_size]
        self._opponent_names = names[team_size:] if self._opponent_mode == "policy" else []
        self._obs_dim = PLAYER_FEATURES * self.num_players + EXTRA_FEATURES

        self.np_random = np.random.default_rng()
        self.game_state: Optional[GameState] = None
        self._potential = np.zeros((3, self.num_players))
        self._reward_components: List[Dict[str, float]] = []
        self._screen = None
        self._clock = None
        self.keeper_reach = 0.0  # render only: draw the keepers' extra blocking reach (the batched keeper_reach rule)

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Box:
        return spaces.Box(-1.0, 1.0, shape=(self._obs_dim,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Box:
        return spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)

    # --- PettingZoo API ---

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.game_state = GameState(game_time=0.0, score=[0, 0], possession=None, last_toucher=None)
        self._restart_play()
        self._reward_components = [{"goal": 0.0, "ball_proximity": 0.0, "ball_progress": 0.0, "spacing": 0.0}
                                   for _ in range(self.num_players)]
        self.agents = list(self.possible_agents)
        return self._observations(self.agents), {a: {} for a in self.agents}

    def step(self, actions: Dict[str, np.ndarray]):
        controls = np.zeros((self.num_players, ACTION_DIM))
        for agent in self.agents:
            controls[self._index(agent)] = actions[agent]
        if self._opponent_policy is not None:
            opp_actions = self._opponent_policy(self._observations(self._opponent_names))
            for name in self._opponent_names:
                controls[self._index(name)] = opp_actions[name]

        events = self.world.step(controls)
        self.game_state.game_time = self.world.time
        toucher = events.kicker if events.kicker is not None else (events.touchers[0] if events.touchers else None)
        if toucher is not None:
            self.game_state.last_toucher = toucher
            self.game_state.possession = int(self.teams[toucher])

        scoring_team = None if events.goal is None else (0 if events.goal > 0 else 1)
        rewards = self._rewards(scoring_team)

        terminated = scoring_team is not None and self.terminate_on_goal
        truncated = not terminated and self.world.time >= self.simulation.max_game_time - 1e-9
        if scoring_team is not None:
            self.game_state.score[scoring_team] += 1
            if not terminated:
                self._restart_play(rebase=False)

        obs = self._observations(self.agents)
        infos = {}
        for agent in self.agents:
            i = self._index(agent)
            infos[agent] = {
                "score": list(self.game_state.score),
                "game_time": self.world.time,
                "possession": self.game_state.possession,
                "kicked": events.kicker == i,
                "goal_for": scoring_team is not None and scoring_team == self.teams[i],
                "goal_against": scoring_team is not None and scoring_team != self.teams[i],
                "reward_components": dict(self._reward_components[i]),
            }
        rews = {a: float(rewards[self._index(a)]) for a in self.agents}
        terms = {a: terminated for a in self.agents}
        truncs = {a: truncated for a in self.agents}
        if terminated or truncated:
            self.agents = []
        if self.render_mode == "human":
            self.render()
        return obs, rews, terms, truncs, infos

    # --- game flow and rewards ---

    def _restart_play(self, rebase: bool = True):
        """rebase=False after a goal: the potential stays 0, so the next step pays phi(kickoff) - 0 and shaping
        telescopes to zero between goals (re-basing would hand both teams -phi(kickoff) per goal)."""
        player_pos, player_ori, ball_pos, ball_vel = self._spawn(self.np_random, self)
        self.world.reset(player_pos, player_ori, ball_pos, ball_vel)
        self.world.time = self.game_state.game_time
        self.world.last_kick_time[:] = -np.inf
        self.game_state.possession = None
        self.game_state.last_toucher = None
        if rebase:
            self._potential = self._potentials()

    def _potentials(self) -> np.ndarray:
        """Per-player shaping potentials, shape (3, P): [ball proximity, ball progress, spacing]."""
        cfg = self.rewards_cfg
        d = self.world.pos - self.world.ball_pos
        to_ball = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)
        if self.team_proximity:
            to_ball = np.array([to_ball[self.teams == t].min() for t in range(self.teams.max() + 1)])[self.teams]
        g = self._attack_goals - self.world.ball_pos
        ball_to_goal = np.sqrt(g[:, 0] ** 2 + g[:, 1] ** 2)
        crowding = np.zeros(self.num_players)
        if cfg["spacing"]:
            p = self.world.pos
            dist = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))
            mates = (self.teams[:, None] == self.teams[None]) & ~np.eye(self.num_players, dtype=bool)
            crowding = (np.maximum(0.0, 1 - dist / (0.1 * self.world.L)) * mates).sum(1)
        return -np.stack([cfg["ball_proximity"] * to_ball / self.diagonal, cfg["ball_progress"] * ball_to_goal / self.diagonal,
                          cfg["spacing"] * crowding])

    def _rewards(self, scoring_team: Optional[int]) -> np.ndarray:
        """Sparse goal reward plus potential-based shaping F = gamma * phi(s') - phi(s), with phi = 0 at a goal."""
        cfg = self.rewards_cfg
        goal = np.zeros(self.num_players)
        if scoring_team is not None:
            goal = np.where(self.teams == scoring_team, cfg["goal"], -cfg["goal"])
            next_potential = np.zeros_like(self._potential)
        else:
            next_potential = self._potentials()
        shaping = cfg["gamma"] * next_potential - self._potential
        self._potential = next_potential
        for i, rc in enumerate(self._reward_components):
            rc["goal"] += goal[i]
            rc["ball_proximity"] += shaping[0, i]
            rc["ball_progress"] += shaping[1, i]
            rc["spacing"] += shaping[2, i]
        return goal + shaping.sum(axis=0)

    # --- observations ---

    def _observations(self, names: List[str]) -> Dict[str, np.ndarray]:
        frames, obs = {}, {}
        can_kick = self.world.can_kick()
        for name in names:
            i = self._index(name)
            team = int(self.teams[i])
            if team not in frames:
                frames[team] = self._team_frame(team)
            obs[name] = self._agent_obs(i, can_kick[i], *frames[team])
        return obs

    def _team_frame(self, team: int):
        """Normalized player features and raw state as seen by `team` (team 1 sees the pitch rotated by 180 degrees)."""
        w, p = self.world, self.physics
        pos, vel, ori, ball_pos, ball_vel = w.pos, w.vel, w.ori, w.ball_pos, w.ball_vel
        if team == 1:
            size = np.array([w.L, w.W])
            pos, vel, ori, ball_pos, ball_vel = size - pos, -vel, wrap_angle(ori + np.pi), size - ball_pos, -ball_vel
        players = np.empty((self.num_players, PLAYER_FEATURES))
        players[:, :2] = pos * self._pos_scale - 1
        players[:, 2:4] = vel / p.player_max_speed
        players[:, 4], players[:, 5] = np.cos(ori), np.sin(ori)
        players[:, 6] = w.ang_vel / p.player_max_angular_speed
        ball = np.concatenate([ball_pos * self._pos_scale - 1, ball_vel / p.ball_max_speed])
        return players, pos, vel, ball, ball_pos, ball_vel

    def _agent_obs(self, i, can_kick, players, pos, vel, ball, ball_pos, ball_vel) -> np.ndarray:
        """[self, teammates, opponents, ball, ego ball (bearing, distance, relative velocity),
        ego opponent goal, ego own goal, can kick, time left]; ego quantities are in the body frame."""
        cos, sin = players[i, 4], players[i, 5]
        x, y = pos[i]
        diag = self.diagonal

        def ego(tx, ty):
            dx, dy = tx - x, ty - y
            fx, fy = cos * dx + sin * dy, -sin * dx + cos * dy
            dist = (fx * fx + fy * fy) ** 0.5
            return (fx / dist, fy / dist, dist / diag) if dist > 1e-8 else (1.0, 0.0, 0.0)

        rvx, rvy = ball_vel[0] - vel[i, 0], ball_vel[1] - vel[i, 1]
        vmax = self.physics.ball_max_speed
        half_w = self.world.W / 2
        extras = (*ego(ball_pos[0], ball_pos[1]), (cos * rvx + sin * rvy) / vmax, (-sin * rvx + cos * rvy) / vmax,
                  *ego(self.world.L, half_w), *ego(0.0, half_w),
                  float(can_kick), 1.0 - self.world.time / self.simulation.max_game_time)
        out = np.concatenate([players[self._obs_order[i]].ravel(), ball, extras])
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def _index(self, agent: str) -> int:
        team, idx = agent.split("_")
        return int(team[4:]) * self.team_size + int(idx[6:])  # team 1 players follow team 0

    # --- rendering ---

    def render(self):
        if self.render_mode is None:
            return None
        import pygame
        if self._screen is None:
            pygame.init()
            self._scale = C.RENDER_SCALE
            self._width_px = int((self.world.L + 2 * self.dimensions.goal_depth + C.PADDING) * self._scale)
            self._height_px = int((self.world.W + 1.5 * C.PADDING) * self._scale)
            if self.render_mode == "human":
                pygame.display.init()
                self._screen = pygame.display.set_mode((self._width_px, self._height_px))
                pygame.display.set_caption("2D Football Environment")
                self._clock = pygame.time.Clock()
            else:
                self._screen = pygame.Surface((self._width_px, self._height_px))
        self._draw_frame(pygame)
        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self._clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(np.array(pygame.surfarray.pixels3d(self._screen)), axes=(1, 0, 2))

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self._screen = None
            self._clock = None

    def _draw_frame(self, pygame):
        d, s, w = self.dimensions, self._scale, self.world
        screen = self._screen
        screen.fill(C.GREEN)
        pygame.draw.rect(screen, C.BLACK, (0, 0, self._width_px, 0.375 * C.PADDING * s))
        font = pygame.font.SysFont("Consolas", int(0.25 * C.PADDING * s))
        text = font.render(f"A {self.game_state.score[0]} - {self.game_state.score[1]} B  |  "
                           f"Time: {w.time:.1f} / {self.simulation.max_game_time}", True, C.WHITE)
        screen.blit(text, ((self._width_px - text.get_width()) // 2, 0.1875 * C.PADDING * s - text.get_height() // 2))

        field_l, field_w = w.L * s, w.W * s
        ox, oy = (self._width_px - field_l) // 2, (self._height_px - field_w) // 2

        def rect(x, y, length, width, color=C.WHITE):
            pygame.draw.rect(screen, color, pygame.Rect(x, y, length, width), 2)

        def disc(x, y, radius, color=C.WHITE):
            pygame.draw.circle(screen, color, (int(x), int(y)), int(radius))

        rect(ox, oy, field_l, field_w)
        cx, cy = ox + field_l // 2, oy + field_w // 2
        pygame.draw.line(screen, C.WHITE, (cx, oy), (cx, oy + field_w), 2)
        pygame.draw.circle(screen, C.WHITE, (cx, cy), int(d.center_circle_radius * s), 2)
        for length, width in ((d.penalty_area_length, d.penalty_area_width), (d.goal_area_length, d.goal_area_width)):
            top = oy + (field_w - width * s) / 2
            rect(ox, top, length * s, width * s)
            rect(ox + field_l - length * s, top, length * s, width * s)
        disc(ox + d.penalty_spot_distance * s, cy, d.penalty_spot_radius * s)
        disc(ox + field_l - d.penalty_spot_distance * s, cy, d.penalty_spot_radius * s)
        goal_top = oy + (field_w - d.goal_width * s) / 2
        rect(ox - d.goal_depth * s + 1, goal_top, d.goal_depth * s, d.goal_width * s, C.RED)
        rect(ox + field_l - 1, goal_top, d.goal_depth * s, d.goal_width * s, C.BLUE)

        if self.keeper_reach > 0 and self.team_size > 1:
            for i in (0, self.team_size):  # slot 0 of each team, while its hands work: inside its own box
                x = w.pos[i, 0] if self.teams[i] == 0 else w.L - w.pos[i, 0]
                if x < d.penalty_area_length and abs(w.pos[i, 1] - w.W / 2) < d.penalty_area_width / 2:
                    color = C.RED if self.teams[i] == 0 else C.BLUE
                    r = int((d.player_radius + self.keeper_reach) * s)
                    halo = pygame.Surface((2 * r + 2, 2 * r + 2), pygame.SRCALPHA)
                    pygame.draw.circle(halo, (*color, 100), (r + 1, r + 1), r)
                    pygame.draw.circle(halo, (*color, 255), (r + 1, r + 1), r, 2)
                    screen.blit(halo, (ox + w.pos[i, 0] * s - r - 1, oy + w.pos[i, 1] * s - r - 1))
        for i in range(self.num_players):
            px, py = ox + w.pos[i, 0] * s, oy + w.pos[i, 1] * s
            disc(px, py, d.player_radius * s, C.RED if self.teams[i] == 0 else C.BLUE)
            off = d.player_radius * s * 0.5
            disc(px + np.cos(w.ori[i]) * off, py + np.sin(w.ori[i]) * off, d.player_radius * s * 0.3)
        disc(ox + w.ball_pos[0] * s, oy + w.ball_pos[1] * s, d.ball_radius * s, C.YELLOW)


def kickoff_positions(sizes, L: float, W: float) -> np.ndarray:
    """(sum(sizes), 2) kickoff spots for teams of the given sizes; team 1 mirrors team 0. In a team of 2+ slot 0 (the
    keeper) stands in front of its goal and the others line up 3 m apart at a quarter of the pitch."""
    def side(n):
        x, y = np.full(n, 0.25 * L), W / 2 + (np.arange(n) - (n - 1) / 2) * 3.0
        if n > 1:
            x[0], y[0] = 0.06 * L, W / 2
            y[1:] = W / 2 + (np.arange(n - 1) - (n - 2) / 2) * 3.0
        return np.stack([x, y], 1)
    return np.concatenate([side(n) if t == 0 else np.array([L, W]) - side(n) for t, n in enumerate(sizes)])


def spawn_kickoff(rng: np.random.Generator, env: FootballEnv):
    w = env.world
    pos = kickoff_positions(np.bincount(env.teams), w.L, w.W)
    ori = np.where(env.teams == 0, 0.0, np.pi)
    return pos, ori, np.array([w.L / 2, w.W / 2]), np.zeros(2)


def spawn_random(rng: np.random.Generator, env: FootballEnv):
    w, r = env.world, env.dimensions.player_radius
    pos = rng.uniform([r, r], [w.L - r, w.W - r], size=(env.num_players, 2))
    ori = rng.uniform(-np.pi, np.pi, size=env.num_players)
    ball = rng.uniform([r, r], [w.L - r, w.W - r])
    return pos, ori, ball, np.zeros(2)

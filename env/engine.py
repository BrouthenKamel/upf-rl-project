import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from env.schema import Dimensions, Physics

REFERENCE_DT = 0.1  # friction factors are specified per REFERENCE_DT
VELOCITY_EPS = 1e-2
COLLISION_ITERATIONS = 3


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


@dataclass
class StepEvents:
    goal: Optional[int] = None  # +1: ball entered the right goal (x > L), -1: the left goal (x < 0)
    kicker: Optional[int] = None  # player index whose kick set the ball velocity
    touchers: List[int] = field(default_factory=list)  # players that collided with the ball


class World:
    """Disc physics for P players and one ball on a walled pitch with goal mouths at x=0 and x=L.

    Each player is controlled in its body frame with normalized controls in [-1, 1]:
    [forward, lateral, turn, kick_power, kick_angle]. Backward and lateral motion are weaker
    than forward motion; kick_power <= 0 means no kick. Because controls are body-relative,
    they are invariant to the 180-degree rotation used to give both teams the same view.
    """

    def __init__(self, dims: Dimensions, physics: Physics, dt: float, num_players: int):
        self.dims, self.phys, self.dt = dims, physics, dt
        self.L, self.W = float(dims.stadium_length), float(dims.stadium_width)
        self.goal_min_y = (self.W - dims.goal_width) / 2
        self.goal_max_y = self.goal_min_y + dims.goal_width
        self.num_players = num_players

        self.radius = np.array([dims.player_radius] * num_players + [dims.ball_radius])
        self.inv_mass = np.array([1 / physics.player_mass] * num_players + [1 / physics.ball_mass])
        self._min_dist2 = (self.radius[:, None] + self.radius[None, :]) ** 2
        self.kick_distance = dims.player_radius + dims.ball_radius + physics.kick_reach
        self._ball_friction = physics.ball_friction_factor ** (dt / REFERENCE_DT)

        self.pos = np.zeros((num_players, 2))
        self.vel = np.zeros((num_players, 2))
        self.ori = np.zeros(num_players)
        self.ang_vel = np.zeros(num_players)
        self.ball_pos = np.zeros(2)
        self.ball_vel = np.zeros(2)
        self.last_kick_time = np.full(num_players, -np.inf)
        self.time = 0.0

    def reset(self, player_pos, player_ori, ball_pos, ball_vel=(0.0, 0.0)):
        self.pos = np.array(player_pos, dtype=np.float64).reshape(self.num_players, 2)
        self.vel = np.zeros((self.num_players, 2))
        self.ori = wrap_angle(np.array(player_ori, dtype=np.float64).reshape(self.num_players))
        self.ang_vel = np.zeros(self.num_players)
        self.ball_pos = np.array(ball_pos, dtype=np.float64)
        self.ball_vel = np.array(ball_vel, dtype=np.float64)
        self.last_kick_time = np.full(self.num_players, -np.inf)
        self.time = 0.0

    def can_kick(self) -> np.ndarray:
        d = self.pos - self.ball_pos
        in_reach = d[:, 0] ** 2 + d[:, 1] ** 2 <= self.kick_distance ** 2
        rested = self.time - self.last_kick_time >= self.phys.kick_cooldown - 0.5 * self.dt  # whole steps despite float drift
        return in_reach & rested

    def step(self, controls: np.ndarray) -> StepEvents:
        c = np.clip(np.asarray(controls, dtype=np.float64).reshape(self.num_players, 5), -1.0, 1.0)
        events = StepEvents()
        events.kicker = self._kick(c[:, 3], c[:, 4])
        self._move_players(c[:, 0], c[:, 1], c[:, 2])
        self._move_ball()
        events.touchers = self._resolve_collisions()
        self._resolve_walls()
        events.goal = self._goal()
        self.time += self.dt
        return events

    def _kick(self, power, angle) -> Optional[int]:
        power = np.clip(power, 0.0, 1.0)
        kicking = self.can_kick() & (power > 0)
        if not kicking.any():
            return None
        direction = self.ori + angle * self.phys.kick_angle_range
        impulses = (power * self.phys.player_max_kick_impulse)[:, None] * np.stack([np.cos(direction), np.sin(direction)], 1)
        # a kick sets (rather than adds to) the ball velocity: first touch + strike
        self.ball_vel = impulses[kicking].mean(axis=0)
        self.last_kick_time[kicking] = self.time
        return int(np.flatnonzero(kicking)[np.argmax(power[kicking])])

    def _move_players(self, forward, lateral, turn):
        p, dt = self.phys, self.dt
        forward = forward * np.where(forward > 0, 1.0, p.player_back_ratio) * p.player_max_acceleration
        lateral = lateral * p.player_side_ratio * p.player_max_acceleration
        cos, sin = np.cos(self.ori), np.sin(self.ori)
        self.vel[:, 0] += dt * (cos * forward - sin * lateral)
        self.vel[:, 1] += dt * (sin * forward + cos * lateral)
        self.ang_vel = np.clip(self.ang_vel + dt * turn * p.player_max_angular_acceleration,
                               -p.player_max_angular_speed, p.player_max_angular_speed)

        # elliptical speed cap in the body frame: fastest forward, slower backward and sideways
        v_fwd = cos * self.vel[:, 0] + sin * self.vel[:, 1]
        v_lat = -sin * self.vel[:, 0] + cos * self.vel[:, 1]
        cap_fwd = np.where(v_fwd >= 0, 1.0, p.player_back_ratio) * p.player_max_speed
        cap_lat = p.player_side_ratio * p.player_max_speed
        excess = (v_fwd / cap_fwd) ** 2 + (v_lat / cap_lat) ** 2
        self.vel /= np.sqrt(np.maximum(excess, 1.0))[:, None]

        ratio = dt / REFERENCE_DT
        self.vel *= p.player_friction_factor ** ratio
        self.ang_vel *= p.angular_friction_factor ** ratio
        self.vel[self.vel[:, 0] ** 2 + self.vel[:, 1] ** 2 < VELOCITY_EPS ** 2] = 0.0
        self.ang_vel[np.abs(self.ang_vel) < VELOCITY_EPS] = 0.0

        self.pos += dt * self.vel
        self.ori = wrap_angle(self.ori + dt * self.ang_vel)

    def _move_ball(self):
        self.ball_vel *= self._ball_friction
        speed = math.hypot(self.ball_vel[0], self.ball_vel[1])
        if speed > self.phys.ball_max_speed:
            self.ball_vel *= self.phys.ball_max_speed / speed
        elif speed < VELOCITY_EPS:
            self.ball_vel[:] = 0.0
        step = self.dt * self.ball_vel
        self.ball_pos += self._sweep(step) * step

    def _sweep(self, step) -> float:
        """Fraction of the ball's step travelled before it first meets a player (1 if none): a fast ball moves further
        than a player is wide in one step and would pass through. It stops just inside contact, so the collision
        pass resolves the hit."""
        f = self.ball_pos - self.pos
        reach = (self.dims.player_radius + self.dims.ball_radius) * (1 - 1e-4)
        a, b, c = step @ step, 2 * f @ step, (f ** 2).sum(-1) - reach ** 2
        disc = b ** 2 - 4 * a * c
        t = (-b - np.sqrt(np.maximum(disc, 0.0))) / max(2 * a, 1e-12)
        inside = (c <= 0) & (b < 0)  # already touching a player and moving into it: stay put
        hit = inside | ((c > 0) & (disc >= 0) & (t >= 0) & (t < 1))
        t = np.where(inside, 0.0, t)
        return float(t[hit].min()) if hit.any() else 1.0

    def _resolve_collisions(self) -> List[int]:
        """Iterative pairwise disc collisions with mass-weighted position correction and impulses."""
        pos = np.vstack([self.pos, self.ball_pos])
        vel = np.vstack([self.vel, self.ball_vel])
        n, ball = len(pos), len(pos) - 1
        touchers = set()

        for _ in range(COLLISION_ITERATIONS):
            delta = pos[:, None, :] - pos[None, :, :]
            dist2 = delta[..., 0] ** 2 + delta[..., 1] ** 2
            overlapping = np.argwhere(np.triu(dist2 < self._min_dist2, 1))
            if not len(overlapping):
                break
            for i, j in overlapping:
                dx, dy = pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]
                dist = math.hypot(dx, dy)
                min_dist = self.radius[i] + self.radius[j]
                if dist >= min_dist:  # separated by an earlier correction in this sweep
                    continue
                normal = np.array([dx / dist, dy / dist]) if dist > 1e-8 else np.array([1.0, 0.0])
                inv_i, inv_j = self.inv_mass[i], self.inv_mass[j]
                inv_sum = inv_i + inv_j
                correction = (min_dist - dist) / inv_sum
                pos[i] += normal * correction * inv_i
                pos[j] -= normal * correction * inv_j

                closing = (vel[i, 0] - vel[j, 0]) * normal[0] + (vel[i, 1] - vel[j, 1]) * normal[1]
                if closing < 0:
                    e = self.phys.restitution_player_ball if j == ball else self.phys.restitution_player_player
                    impulse = -(1 + e) * closing / inv_sum
                    vel[i] += impulse * inv_i * normal
                    vel[j] -= impulse * inv_j * normal
                if j == ball:
                    touchers.add(int(i))

        self.pos, self.vel = pos[:-1], vel[:-1]
        self.ball_pos, self.ball_vel = pos[-1].copy(), vel[-1].copy()
        return sorted(touchers)

    def _resolve_walls(self):
        r = self.dims.player_radius
        for axis, high in ((0, self.L), (1, self.W)):
            low_hit = self.pos[:, axis] < r
            high_hit = self.pos[:, axis] > high - r
            self.pos[low_hit, axis] = r
            self.pos[high_hit, axis] = high - r
            self.vel[low_hit & (self.vel[:, axis] < 0), axis] = 0.0
            self.vel[high_hit & (self.vel[:, axis] > 0), axis] = 0.0

        r, e = self.dims.ball_radius, self.phys.restitution_ball_wall
        x, y = self.ball_pos
        in_mouth = self.goal_min_y <= y <= self.goal_max_y
        if not in_mouth:
            if x < r:
                self.ball_pos[0], self.ball_vel[0] = r, abs(self.ball_vel[0]) * e
            elif x > self.L - r:
                self.ball_pos[0], self.ball_vel[0] = self.L - r, -abs(self.ball_vel[0]) * e
        if y < r:
            self.ball_pos[1], self.ball_vel[1] = r, abs(self.ball_vel[1]) * e
        elif y > self.W - r:
            self.ball_pos[1], self.ball_vel[1] = self.W - r, -abs(self.ball_vel[1]) * e

    def _goal(self) -> Optional[int]:
        x, y = self.ball_pos
        if self.goal_min_y <= y <= self.goal_max_y:
            if x < 0:
                return -1
            if x > self.L:
                return 1
        return None

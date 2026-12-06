"""Batched N-v-N matches as tensors: B games of the FootballEnv physics, rewards and observations stepped at once
(CPU or GPU). Same rules as env.engine.World + env.environment.FootballEnv (team 0 then team 1, team-frame
observations); tests/test_batched.py checks trajectories against the reference env in float64.

Arrays are (B, P, ...) with players in reference order. Episodes auto-reset inside step(); the final observation
of a finished episode is returned separately for truncation bootstrapping.
"""
import math

import numpy as np
import torch

from env.engine import COLLISION_ITERATIONS, REFERENCE_DT, VELOCITY_EPS
from env.environment import EXTRA_FEATURES, PLAYER_FEATURES
from env.utils import get_dimensions, get_physics, get_simulation

REWARDS = {"goal": 10.0, "ball_proximity": 1.0, "ball_progress": 5.0, "spacing": 0.0, "gamma": 1.0}
# Rule variants (defaults = the reference env). goal_width in m (None: reference); kick_noise: kick-angle std in rad at
# full power, scaling with power; kick_scale: kick impulse factor; out_of_bounds: the ball leaves over touchlines and
# goal lines (throw-in, corner, goal kick for the team that did not touch it last; the other team is pushed back to
# set_distance) instead of bouncing off walls. keeper_reach: extra contact and kick radius (m) for slots 0 and n
# ("hands"). stamina: strength s in (0, 1]; speed and acceleration scale 0.5 + 0.5 stamina, effort drains it and rest
# restores it (rates 0.05 s and 0.025 s per second), adds an own-stamina observation as the last feature (so bots and
# the entity net, which read the reference layout, are not compatible with it). trap: the ball loses its speed
# relative to a player on contact (receiving needs no kick). kick_lockout: seconds after a kick during which the other
# team cannot kick.
RULES = {"goal_width": None, "kick_noise": 0.0, "kick_scale": 1.0, "out_of_bounds": False, "set_distance": 5.0,
         "keeper_reach": 0.0, "stamina": 0.0, "trap": False, "kick_lockout": 0.0}


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class BatchedMatch:
    def __init__(self, team_size: int, num_envs: int, device="cpu", dtype=torch.float32, max_game_time: float = 40.0,
                 terminate_on_goal: bool = True, p_random: float = 0.5, reward_weights: dict = None,
                 team_proximity: bool = True, rules: dict = None):
        self.n, self.B, self.P = team_size, num_envs, 2 * team_size
        self.dev, self.dt_ = torch.device(device), dtype
        self.dims, self.phys = get_dimensions(self.P), get_physics(self.P)
        self.dt = get_simulation().dt
        self.max_time, self.terminate_on_goal, self.p_random = max_game_time, terminate_on_goal, p_random
        self.cfg = {**REWARDS, **(reward_weights or {})}
        self.team_proximity = team_proximity
        unknown = set(rules or {}) - set(RULES)
        assert not unknown, f"unknown rules {unknown}"
        self.rules = {**RULES, **(rules or {})}
        self.L, self.W = float(self.dims.stadium_length), float(self.dims.stadium_width)
        self.goal_width = float(self.rules["goal_width"] or self.dims.goal_width)
        self.goal_lo = (self.W - self.goal_width) / 2
        self.goal_hi = self.goal_lo + self.goal_width
        self.diag = math.hypot(self.L, self.W)
        self.base_obs_dim = PLAYER_FEATURES * self.P + EXTRA_FEATURES
        self.obs_dim = self.base_obs_dim + (self.rules["stamina"] > 0)
        self.e_ball = 0.0 if self.rules["trap"] else self.phys.restitution_player_ball

        P, t = self.P, lambda x, **k: torch.as_tensor(x, device=self.dev, **k)
        self.team = t(np.repeat([0, 1], team_size))
        self.radius = t([self.dims.player_radius] * P + [self.dims.ball_radius], dtype=dtype)
        self.inv_mass = t([1 / self.phys.player_mass] * P + [1 / self.phys.ball_mass], dtype=dtype)
        hands = t([self.rules["keeper_reach"] if i % team_size == 0 else 0.0 for i in range(P)], dtype=dtype)  # keepers: slot 0
        self.kick_dist = self.dims.player_radius + self.dims.ball_radius + self.phys.kick_reach + hands  # (P,)
        self.rsum = self.radius[:, None] + self.radius[None]  # contact distances; keepers reach further for the ball
        self.rsum[:P, P] += hands
        self.rsum[P, :P] += hands
        self.opponents = self.team[:, None] != self.team[None]
        self.mates = (self.team[:, None] == self.team[None]) & ~torch.eye(P, dtype=torch.bool, device=self.dev)
        order = [[i] + [j for j in range(P) if self.team[j] == self.team[i] and j != i]
                 + [j for j in range(P) if self.team[j] != self.team[i]] for i in range(P)]
        self.order = t(order)  # (P, P): observation slot -> player
        self.attack_goal = t([[self.L if k == 0 else 0.0, self.W / 2] for k in self.team.tolist()], dtype=dtype)
        r, c = self.dims.player_radius, lambda x: t(x, dtype=dtype)
        self.size, self.center, self.lo, self.hi = c([self.L, self.W]), c([self.L / 2, self.W / 2]), c([r, r]), c([self.L - r, self.W - r])
        offsets = (np.arange(team_size) - (team_size - 1) / 2) * 3.0
        self.kick_pos = c(np.stack([np.repeat([0.25 * self.L, 0.75 * self.L], team_size), self.W / 2 + np.tile(offsets, 2)], -1))
        self.kick_ori = c(np.repeat([0.0, math.pi], team_size))
        self.x_axis = c([1.0, 0.0])
        self.shaping = c([self.cfg["ball_proximity"], self.cfg["ball_progress"], self.cfg["spacing"]])  # update in place
        self.pairs = [(i, j) for i in range(P + 1) for j in range(i + 1, P + 1)]  # row-major, like np.argwhere(triu)

        z = lambda *s: torch.zeros(*s, device=self.dev, dtype=dtype)
        B = num_envs
        self.pos, self.vel, self.ori, self.ang = z(B, P, 2), z(B, P, 2), z(B, P), z(B, P)
        self.ball, self.bvel = z(B, 2), z(B, 2)
        self.last_kick, self.time = torch.full((B, P), -math.inf, device=self.dev, dtype=dtype), z(B)
        self.score = torch.zeros(B, 2, dtype=torch.long, device=self.dev)
        self.toucher = torch.full((B,), -1, dtype=torch.long, device=self.dev)
        self.potential = z(B, 3, P)
        self._stat_last = torch.full((B,), -1, dtype=torch.long, device=self.dev)
        self.passes, self.turnovers = (torch.zeros(B, 2, dtype=torch.long, device=self.dev) for _ in range(2))
        self.length = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.outs = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.stam = torch.ones(B, P, device=self.dev, dtype=dtype)

    # --- game flow (sync-free and fixed-shape, so a step can be captured in a CUDA graph) ---

    STATE = ("pos", "vel", "ori", "ang", "ball", "bvel", "last_kick", "time", "score", "toucher", "potential",
             "_stat_last", "passes", "turnovers", "length", "outs", "stam")

    def _in_place(self, fn, *args):
        """Run fn, then write the new state into the persistent buffers (a captured graph reads fixed addresses)."""
        bufs = {k: getattr(self, k) for k in self.STATE}
        out = fn(*args)
        for k, buf in bufs.items():
            buf.copy_(getattr(self, k))
            setattr(self, k, buf)
        return out

    def reset(self, mask=None):
        mask = torch.ones(self.B, dtype=torch.bool, device=self.dev) if mask is None else mask
        self._in_place(self._reset, mask)
        return self.observe()

    def _reset(self, m):
        self.time = torch.where(m, 0.0, self.time)
        self.score, self.passes, self.turnovers = (torch.where(m[:, None], 0, x) for x in (self.score, self.passes, self.turnovers))
        self._stat_last = torch.where(m, -1, self._stat_last)
        self.length = torch.where(m, 0, self.length)
        self.outs = torch.where(m, 0, self.outs)
        self.stam = torch.where(m[:, None], 1.0, self.stam)
        self._restart(m, self.p_random)  # a game starts from a kickoff or a random state; goals restart at kickoff

    def _restart(self, m, p_random=0.0, rebase=True):
        """New spawn where m (kickoff, or random with probability p_random); keeps time and score. After a goal
        (rebase=False) the potential stays 0, so shaping telescopes to zero between goals."""
        B, P, lo, hi = self.B, self.P, self.lo, self.hi
        rand = lambda *s: torch.rand(*s, device=self.dev, dtype=self.dt_)
        rnd = rand(B) < p_random
        pos = torch.where(rnd[:, None, None], lo + (hi - lo) * rand(B, P, 2), self.kick_pos)
        ori = torch.where(rnd[:, None], (2 * rand(B, P) - 1) * math.pi, self.kick_ori)
        ball = torch.where(rnd[:, None], lo + (hi - lo) * rand(B, 2), self.center)
        m1, m2 = m[:, None], m[:, None, None]
        self.pos, self.ori, self.ball = torch.where(m2, pos, self.pos), torch.where(m1, ori, self.ori), torch.where(m1, ball, self.ball)
        self.vel, self.bvel = torch.where(m2, 0.0, self.vel), torch.where(m1, 0.0, self.bvel)
        self.ang = torch.where(m1, 0.0, self.ang)
        self.last_kick = torch.where(m1, -math.inf, self.last_kick)
        self.toucher = torch.where(m, -1, self.toucher)
        if rebase:
            self.potential = torch.where(m2, self._potentials(), self.potential)

    def set_state(self, idx, pos, ori, ball, ball_vel=None):
        """Place games idx (eager mode; e.g. scenarios and tests)."""
        self.pos[idx], self.ori[idx], self.ball[idx] = pos, wrap(ori), ball
        self.vel[idx], self.ang[idx] = 0.0, 0.0
        self.bvel[idx] = 0.0 if ball_vel is None else ball_vel
        self.last_kick[idx] = -math.inf
        self.stam[idx] = 1.0
        self.toucher[idx] = -1
        self.potential[idx] = self._potentials()[idx]

    def capture(self):
        """Record step() as a CUDA graph: one launch per step instead of thousands of small kernels."""
        self._act = torch.zeros(self.B, self.P, 5, device=self.dev)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._in_place(self._step, self._act)
        torch.cuda.current_stream().wait_stream(side)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._out = self._in_place(self._step, self._act)
        self.reset()
        return self

    def step(self, actions):
        """actions (B, P, 5) -> obs (B,P,D), reward (B,P), terminated (B,), truncated (B,), info.
        info["done"] marks finished games, already reset in obs; info["final_obs"] and info["episode"] (score,
        passes, ...) hold their last observation and statistics (rows of unfinished games are meaningless)."""
        if getattr(self, "_graph", None) is None:
            out = self._in_place(self._step, actions)
        else:
            self._act.copy_(actions)
            self._graph.replay()
            out = [x.clone() for x in self._out[:-1]] + [{k: v.clone() for k, v in self._out[-1].items()}]
        obs, reward, term, trunc, final, goal, touch, episode = out
        return obs, reward, term, trunc, {"done": term | trunc, "final_obs": final, "goal": goal, "toucher": touch,
                                          "episode": episode}

    def _step(self, actions):
        c = actions.to(self.dt_).clamp(-1, 1)
        kicker = self._kick(c[..., 3], c[..., 4])
        self._move_players(c[..., 0], c[..., 1], c[..., 2])
        self._move_ball()
        first_toucher = self._collide()
        self._walls()
        goal = self._goal()
        self.time = self.time + self.dt

        touch = torch.where(kicker >= 0, kicker, first_toucher)
        self.toucher = torch.where(touch >= 0, touch, self.toucher)
        if self.rules["out_of_bounds"]:
            self._out_of_bounds(goal == 0)
        scored = goal != 0
        scorer = torch.where(goal > 0, 0, 1)
        reward = self._rewards(scored, scorer)
        term = scored & self.terminate_on_goal
        trunc = ~term & (self.time >= self.max_time - 0.5 * self.dt)  # float32 time drifts; steps are multiples of dt
        self.score = self.score + torch.nn.functional.one_hot(scorer, 2) * scored[:, None]
        self._restart(scored & ~term, rebase=False)
        self._update_stats()  # after the restart, like the reference stats (a goal clears the last toucher)

        done = term | trunc
        final = self.observe()
        episode = {"score": self.score.clone(), "passes": self.passes.sum(1), "turnovers": self.turnovers.sum(1),
                   "team_passes": self.passes.clone(), "length": self.length.clone(),
                   "outs": self.outs.clone()}
        self._reset(done)
        return self.observe(), reward, term, trunc, final, goal, touch, episode

    def _update_stats(self):
        t, last = self.toucher, self._stat_last
        change = (t >= 0) & (last >= 0) & (t != last)
        lt = torch.nn.functional.one_hot(self.team[last.clamp(min=0)], 2)
        same = (self.team[t.clamp(min=0)] == self.team[last.clamp(min=0)])[:, None]
        self.passes = self.passes + lt * (change[:, None] & same)
        self.turnovers = self.turnovers + lt * (change[:, None] & ~same)
        self._stat_last = torch.where(t >= 0, t, last)
        self.length = self.length + 1

    # --- physics (env.engine.World) ---

    def can_kick(self):
        d = self.pos - self.ball[:, None]
        ok = ((d ** 2).sum(-1) <= self.kick_dist ** 2) & (self.time[:, None] - self.last_kick >= self.phys.kick_cooldown)
        if self.rules["kick_lockout"] > 0:
            other = torch.where(self.opponents[None], self.last_kick[:, None, :], -math.inf).max(-1).values  # (B, P)
            ok = ok & (self.time[:, None] - other >= self.rules["kick_lockout"])
        return ok

    def _kick(self, power, angle):
        power = power.clamp(0, 1)
        kicking = self.can_kick() & (power > 0)
        any_k = kicking.any(1)
        direction = self.ori + angle * self.phys.kick_angle_range
        if self.rules["kick_noise"] > 0:
            direction = direction + self.rules["kick_noise"] * power * torch.randn_like(power)
        imp = (power * self.phys.player_max_kick_impulse * self.rules["kick_scale"])[..., None] * torch.stack([direction.cos(), direction.sin()], -1)
        k = kicking.to(self.dt_)
        mean = (imp * k[..., None]).sum(1) / k.sum(1, keepdim=True).clamp(min=1)
        self.bvel = torch.where(any_k[:, None], mean, self.bvel)
        self.last_kick = torch.where(kicking, self.time[:, None], self.last_kick)
        return torch.where(any_k, torch.where(kicking, power, -1.0).argmax(1), -1)

    def _move_players(self, forward, lateral, turn):
        p, dt, stamina = self.phys, self.dt, self.rules["stamina"]
        f = 0.5 + 0.5 * self.stam if stamina else 1.0
        acc, vmax = p.player_max_acceleration * f, p.player_max_speed * f
        forward = forward * torch.where(forward > 0, 1.0, p.player_back_ratio) * acc
        lateral = lateral * p.player_side_ratio * acc
        cos, sin = self.ori.cos(), self.ori.sin()
        vx = self.vel[..., 0] + dt * (cos * forward - sin * lateral)
        vy = self.vel[..., 1] + dt * (sin * forward + cos * lateral)
        self.ang = (self.ang + dt * turn * p.player_max_angular_acceleration).clamp(-p.player_max_angular_speed, p.player_max_angular_speed)
        v_fwd, v_lat = cos * vx + sin * vy, -sin * vx + cos * vy
        cap_fwd = torch.where(v_fwd >= 0, 1.0, p.player_back_ratio).to(self.dt_) * vmax  # scalar where() is float32
        excess = (v_fwd / cap_fwd) ** 2 + (v_lat / (p.player_side_ratio * vmax)) ** 2
        scale = excess.clamp(min=1.0).sqrt()
        ratio = dt / REFERENCE_DT
        vel = torch.stack([vx, vy], -1) / scale[..., None] * p.player_friction_factor ** ratio
        self.ang = self.ang * p.angular_friction_factor ** ratio
        self.vel = torch.where(((vel ** 2).sum(-1) < VELOCITY_EPS ** 2)[..., None], 0.0, vel)
        self.ang = torch.where(self.ang.abs() < VELOCITY_EPS, 0.0, self.ang)
        self.pos = self.pos + dt * self.vel
        self.ori = wrap(self.ori + dt * self.ang)
        if stamina:
            u = self.vel.norm(dim=-1) / p.player_max_speed
            self.stam = (self.stam + dt * stamina * (0.025 * (1 - u).clamp(min=0) ** 2 - 0.05 * u ** 2)).clamp(0.0, 1.0)

    def _move_ball(self):
        v = self.bvel * self.phys.ball_friction_factor ** (self.dt / REFERENCE_DT)
        speed = torch.hypot(v[:, 0], v[:, 1])[:, None]
        v = torch.where(speed > self.phys.ball_max_speed, v * self.phys.ball_max_speed / speed.clamp(min=1e-12), v)
        self.bvel = torch.where(speed < VELOCITY_EPS, 0.0, v)
        self.ball = self.ball + self.dt * self.bvel

    def _collide(self):
        """Sequential pairwise disc collisions, row-major pair order, as in World._resolve_collisions."""
        pos = torch.cat([self.pos, self.ball[:, None]], 1)
        vel = torch.cat([self.vel, self.bvel[:, None]], 1)
        ball, rsum, inv = self.P, self.rsum, self.inv_mass
        touched = torch.zeros(self.B, self.P + 1, dtype=torch.bool, device=self.dev)
        for _ in range(COLLISION_ITERATIONS):
            delta = pos[:, :, None] - pos[:, None]
            overlap = (delta ** 2).sum(-1) < rsum ** 2
            for i, j in self.pairs:
                dx, dy = pos[:, i, 0] - pos[:, j, 0], pos[:, i, 1] - pos[:, j, 1]
                dist = torch.hypot(dx, dy)
                min_dist = rsum[i, j]
                act = overlap[:, i, j] & (dist < min_dist)
                ok = dist > 1e-8
                safe = torch.where(ok, dist, 1.0)
                normal = torch.stack([torch.where(ok, dx / safe, 1.0), torch.where(ok, dy / safe, 0.0)], -1)
                inv_sum = inv[i] + inv[j]
                corr = ((min_dist - dist) / inv_sum * act)[:, None] * normal
                pos[:, i] += corr * inv[i]
                pos[:, j] -= corr * inv[j]
                closing = ((vel[:, i] - vel[:, j]) * normal).sum(-1)
                e = self.e_ball if j == ball else self.phys.restitution_player_player
                imp = (-(1 + e) * closing / inv_sum * (act & (closing < 0)))[:, None] * normal
                vel[:, i] += imp * inv[i]
                vel[:, j] -= imp * inv[j]
                if j == ball:
                    touched[:, i] |= act
        self.pos, self.vel, self.ball, self.bvel = pos[:, :-1], vel[:, :-1], pos[:, -1], vel[:, -1]
        t = touched[:, :-1]
        return torch.where(t.any(1), t.float().argmax(1), -1)

    def _walls(self):
        r = self.dims.player_radius
        pos, vel = self.pos.clone(), self.vel.clone()
        for axis, high in ((0, self.L), (1, self.W)):
            lo, hi = pos[..., axis] < r, pos[..., axis] > high - r
            pos[..., axis] = pos[..., axis].clamp(r, high - r)
            vel[..., axis] = torch.where((lo & (vel[..., axis] < 0)) | (hi & (vel[..., axis] > 0)), 0.0, vel[..., axis])
        self.pos, self.vel = pos, vel

        if self.rules["out_of_bounds"]:
            return
        r, e = self.dims.ball_radius, self.phys.restitution_ball_wall
        x, y, vx, vy = self.ball[:, 0], self.ball[:, 1], self.bvel[:, 0], self.bvel[:, 1]
        mouth = (y >= self.goal_lo) & (y <= self.goal_hi)
        left, right = ~mouth & (x < r), ~mouth & ~(x < r) & (x > self.L - r)
        x2 = torch.where(left, r, torch.where(right, self.L - r, x))
        vx2 = torch.where(left, vx.abs() * e, torch.where(right, -vx.abs() * e, vx))
        bottom, top = y < r, ~(y < r) & (y > self.W - r)
        y2 = torch.where(bottom, r, torch.where(top, self.W - r, y))
        vy2 = torch.where(bottom, vy.abs() * e, torch.where(top, -vy.abs() * e, vy))
        self.ball, self.bvel = torch.stack([x2, y2], -1), torch.stack([vx2, vy2], -1)

    def _out_of_bounds(self, live):
        """Restart where the ball left the pitch: a goal kick, corner or throw-in for the team that did not touch it last."""
        x, y, r = self.ball[:, 0], self.ball[:, 1], self.dims.ball_radius
        over_goal_line = live & ((x < 0) | (x > self.L))
        out = over_goal_line | (live & ((y < 0) | (y > self.W)))
        last = self.team[self.toucher.clamp(min=0)]
        last = torch.where(self.toucher >= 0, last, -1)
        defender = (x > self.L).long()  # team defending the goal line crossed (team 0 defends x = 0)
        corner = over_goal_line & (last == defender)
        corner_x, kick_x = torch.where(x < 0, r, self.L - r), torch.where(x < 0, 0.1 * self.L, 0.9 * self.L)
        corner_y = torch.where(y < self.W / 2, r, self.W - r)
        gx = torch.where(corner, corner_x, kick_x)
        gy = torch.where(corner, corner_y, torch.full_like(y, self.W / 2))
        tx, ty = x.clamp(r, self.L - r), y.clamp(r, self.W - r)
        ball = torch.stack([torch.where(over_goal_line, gx, tx), torch.where(over_goal_line, gy, ty)], -1)
        self.ball = torch.where(out[:, None], ball, self.ball)
        self.bvel = torch.where(out[:, None], 0.0, self.bvel)
        d = self.pos - self.ball[:, None]
        dist = d.norm(dim=-1)
        unit = torch.where((dist > 1e-6)[..., None], d / dist.clamp(min=1e-6)[..., None], self.x_axis)
        sd = self.rules["set_distance"]
        push = out[:, None] & (self.team[None] == last[:, None]) & (dist < sd)
        pushed = torch.maximum(torch.minimum(self.ball[:, None] + sd * unit, self.hi), self.lo)
        self.pos = torch.where(push[..., None], pushed, self.pos)
        self.outs = self.outs + out.long()

    def _goal(self):
        x, y = self.ball[:, 0], self.ball[:, 1]
        mouth = (y >= self.goal_lo) & (y <= self.goal_hi)
        return torch.where(mouth & (x < 0), -1, torch.where(mouth & (x > self.L), 1, 0))

    # --- rewards (FootballEnv._potentials / _rewards) ---

    def _potentials(self):
        """(B, 3, P) potentials: ball proximity, ball progress, spacing; weights in self.shaping (annealable)."""
        to_ball = (self.pos - self.ball[:, None]).pow(2).sum(-1).sqrt()
        if self.team_proximity:
            t0, t1 = to_ball[:, : self.n].min(1).values, to_ball[:, self.n :].min(1).values
            to_ball = torch.where(self.team == 0, t0[:, None], t1[:, None])
        ball_to_goal = (self.attack_goal - self.ball[:, None]).pow(2).sum(-1).sqrt()
        d = (self.pos[:, :, None] - self.pos[:, None]).pow(2).sum(-1).sqrt()
        crowd = ((1 - d / (0.1 * self.L)).clamp(min=0) * self.mates).sum(-1)
        return -self.shaping[:, None] * torch.stack([to_ball / self.diag, ball_to_goal / self.diag, crowd], 1)

    def _rewards(self, scored, scorer):
        cfg = self.cfg
        goal = torch.where(self.team == scorer[:, None], cfg["goal"], -cfg["goal"]) * scored[:, None]
        nxt = torch.where(scored[:, None, None], 0.0, self._potentials())
        shaping = cfg["gamma"] * nxt - self.potential
        self.potential = nxt
        self.last_components = {"goal": goal, "ball_proximity": shaping[:, 0], "ball_progress": shaping[:, 1], "spacing": shaping[:, 2]}
        return goal + shaping.sum(1)

    # --- observations (FootballEnv._team_frame / _agent_obs) ---

    def observe(self):
        """(B, P, D) observations in each player's team frame, clipped to [-1, 1]."""
        p, P, B = self.phys, self.P, self.B
        size = self.size
        frames = []
        for t in (0, 1):  # team 1 sees the pitch rotated by 180 degrees
            pos, vel, ori, ball, bvel = self.pos, self.vel, self.ori, self.ball, self.bvel
            if t == 1:
                pos, vel, ori, ball, bvel = size - pos, -vel, wrap(ori + math.pi), size - ball, -bvel
            feat = torch.cat([pos * (2 / size) - 1, vel / p.player_max_speed, ori.cos()[..., None], ori.sin()[..., None],
                              (self.ang / p.player_max_angular_speed)[..., None]], -1)
            frames.append((feat, pos, vel, ball, bvel))
        feat, pos, vel, ball, bvel = (torch.stack([f[k] for f in frames], 1) for k in range(5))  # (B, team, ...)
        me = torch.arange(P, device=self.dev)
        players = feat[:, self.team[:, None], self.order]  # (B, viewer, slot, F)
        pos, vel = pos[:, self.team, me], vel[:, self.team, me]  # own pos/vel in own frame (B, P, 2)
        ball, bvel = ball[:, self.team], bvel[:, self.team]
        cos, sin = players[:, :, 0, 4], players[:, :, 0, 5]

        def ego(tx, ty):
            dx, dy = tx - pos[..., 0], ty - pos[..., 1]
            fx, fy = cos * dx + sin * dy, -sin * dx + cos * dy
            dist = (fx * fx + fy * fy).sqrt()
            ok = dist > 1e-8
            safe = torch.where(ok, dist, 1.0)
            return [torch.where(ok, fx / safe, 1.0), torch.where(ok, fy / safe, 0.0), torch.where(ok, dist / self.diag, 0.0)]

        rvx, rvy = bvel[..., 0] - vel[..., 0], bvel[..., 1] - vel[..., 1]
        vmax = p.ball_max_speed
        extras = torch.stack([*ego(ball[..., 0], ball[..., 1]), (cos * rvx + sin * rvy) / vmax, (-sin * rvx + cos * rvy) / vmax,
                              *ego(self.L, self.W / 2), *ego(0.0, self.W / 2), self.can_kick().to(self.dt_),
                              (1.0 - self.time / self.max_time)[:, None].expand(B, P)], -1)
        out = [players.flatten(2), ball * (2 / size) - 1, bvel / vmax, extras]
        if self.rules["stamina"]:
            out.append(self.stam[..., None])
        return torch.cat(out, -1).clamp(-1, 1)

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
from env.environment import EXTRA_FEATURES, PLAYER_FEATURES, kickoff_positions
from env.rules import BASIC_RULES
from env.utils import get_dimensions, get_physics, get_simulation

REWARDS = {"goal": 10.0, "ball_proximity": 1.0, "ball_progress": 5.0, "spacing": 0.0, "gamma": 1.0, "keeper": 0.0, "pass": 0.0, "shot": 0.0,
           "possession": 0.0, "touch": 0.0}
# keeper: potential pulling slot 0 (n > 1) to 2 m in front of its goal on the goal-ball line, per 10 m (it also leaves the
# team ball-proximity term); pass: event reward to the passing team for a teammate receiving a kick that travelled 5 m.
# possession: team potential w * h * (0.5 + p), h = +1 while we have the ball (one of ours carries it, else we take the
# pending set piece, else we touched it last: a pass in flight stays ours), -1 while they do; p in [0, 1] is the ball's progress toward the carrier's attacking goal (zero-sum:
# losing or booting the ball away costs, winning it pays, holding it upfield is worth more). touch: event reward to a
# team each time a field player who has not touched the ball in the team's current possession receives a pass (a
# teammate's kick that travelled 5 m): at most one per field player and possession, which pays moving the ball among
# all players, not ping-pong. A possession ends when the other team touches the ball, and at goals and resets.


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
        unknown = set(rules or {}) - set(BASIC_RULES)
        assert not unknown, f"unknown rules {unknown}"
        self.rules = {**BASIC_RULES, **(rules or {})}  # env.rules
        self.act_dim = 5  # forward, lateral, turn, kick power, kick angle
        assert self.rules["out_of_bounds"] or not self.rules["kickoff"], "kickoff needs out_of_bounds (set-piece holds)"
        self.L, self.W = float(self.dims.stadium_length), float(self.dims.stadium_width)
        self.goal_width = float(self.rules["goal_width"] or self.dims.goal_width)
        self.goal_lo = (self.W - self.goal_width) / 2
        self.goal_hi = self.goal_lo + self.goal_width
        self.keeper_speed, self.keeper_claim = float(self.rules["keeper_speed"]), float(self.rules["keeper_claim"])
        self._dive, self._claim = self.keeper_speed != 1.0, self.keeper_claim > 0
        self._hands, self._anchor = bool(self.rules["keeper_hands"]), bool(self.rules["keeper_anchor"])
        self.diag = math.hypot(self.L, self.W)
        self.base_obs_dim = PLAYER_FEATURES * self.P + EXTRA_FEATURES
        self.obs_dim = self.base_obs_dim + self.rules["out_of_bounds"] + self.rules["control"] + (self.rules["stamina"] > 0)
        self.e_ball = self.phys.restitution_player_ball

        P, t = self.P, lambda x, **k: torch.as_tensor(x, device=self.dev, **k)
        self.team = t(np.repeat([0, 1], team_size))
        self.radius = t([self.dims.player_radius] * P + [self.dims.ball_radius], dtype=dtype)
        self.inv_mass = t([1 / self.phys.player_mass] * P + [1 / self.phys.ball_mass], dtype=dtype)
        hands = t([self.rules["keeper_reach"] if i % team_size == 0 else 0.0 for i in range(P)], dtype=dtype)  # keepers: slot 0
        self.hands = hands
        self.box_depth, self.box_half = self.dims.penalty_area_length, self.dims.penalty_area_width / 2
        self.kick_dist = self.dims.player_radius + self.dims.ball_radius + self.phys.kick_reach + torch.zeros_like(hands)  # (P,)
        self.rsum = self.radius[:, None] + self.radius[None]  # contact distances
        self.opponents = self.team[:, None] != self.team[None]
        self.mates = (self.team[:, None] == self.team[None]) & ~torch.eye(P, dtype=torch.bool, device=self.dev)
        order = [[i] + [j for j in range(P) if self.team[j] == self.team[i] and j != i]
                 + [j for j in range(P) if self.team[j] != self.team[i]] for i in range(P)]
        self.order = t(order)  # (P, P): observation slot -> player
        self.attack_goal = t([[self.L if k == 0 else 0.0, self.W / 2] for k in self.team.tolist()], dtype=dtype)
        r, c = self.dims.player_radius, lambda x: t(x, dtype=dtype)
        self.size, self.center, self.lo, self.hi = c([self.L, self.W]), c([self.L / 2, self.W / 2]), c([r, r]), c([self.L - r, self.W - r])
        self.kick_pos = c(kickoff_positions((team_size, team_size), self.L, self.W))
        self.kick_ori = c(np.repeat([0.0, math.pi], team_size))
        self.x_axis, self.y_axis = c([1.0, 0.0]), c([0.0, 1.0])
        self.shaping = c([self.cfg["ball_proximity"], self.cfg["ball_progress"], self.cfg["spacing"]])  # update in place
        self.events = c([self.cfg["keeper"], self.cfg["pass"], self.cfg["shot"], self.cfg["possession"], self.cfg["touch"]])  # update in place
        self.team2 = torch.arange(2, device=self.dev)
        self.keeper = (torch.arange(P, device=self.dev) % team_size == 0) & (team_size > 1)
        self.own_goal = t([[0.0 if k == 0 else self.L, self.W / 2] for k in self.team.tolist()], dtype=dtype)
        self.pairs = [(i, j) for i in range(P + 1) for j in range(i + 1, P + 1)]  # row-major, like np.argwhere(triu)
        keepers = self.keeper.tolist()
        self.keeper_pairs = {(i, j) for i, j in self.pairs if j < P and self.team[i] != self.team[j] and (keepers[i] or keepers[j])}

        z = lambda *s: torch.zeros(*s, device=self.dev, dtype=dtype)
        B = num_envs
        self.pos, self.vel, self.ori, self.ang = z(B, P, 2), z(B, P, 2), z(B, P), z(B, P)
        self.ball, self.bvel = z(B, 2), z(B, 2)
        self.last_kick, self.time = torch.full((B, P), -math.inf, device=self.dev, dtype=dtype), z(B)
        self.game_len = torch.full((B,), float(max_game_time), device=self.dev, dtype=dtype)  # per game; set in place
        self.score = torch.zeros(B, 2, dtype=torch.long, device=self.dev)
        self.toucher = torch.full((B,), -1, dtype=torch.long, device=self.dev)
        self.potential = z(B, 3, P)
        self._stat_last = torch.full((B,), -1, dtype=torch.long, device=self.dev)
        self.passes, self.turnovers = (torch.zeros(B, 2, dtype=torch.long, device=self.dev) for _ in range(2))
        self.length = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.outs = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.stam = torch.ones(B, P, device=self.dev, dtype=dtype)
        self.kpot, self.kicked, self.kick_from = z(B, P), torch.zeros(B, dtype=torch.bool, device=self.dev), z(B, 2)
        self.restart, self.restart_t = torch.full((B,), -1, dtype=torch.long, device=self.dev), z(B)  # team taking a set piece
        self.owner, self.own_t = torch.full((B,), -1, dtype=torch.long, device=self.dev), z(B)  # control: carrier, since when
        self.poss = torch.full((B,), -1, dtype=torch.long, device=self.dev)  # team of the current possession (touch reward)
        self.touched = torch.zeros(B, P, dtype=torch.bool, device=self.dev)  # players who touched the ball in it
        self.drills = False
        self.nan_resets = torch.zeros((), device=self.dev, dtype=torch.long)  # games reset for non-finite state (guard)
        self.seg_start, self.seg_cap = z(B), z(B)
        self.seg_task, self.seg_att = (torch.full((B,), -1, dtype=torch.long, device=self.dev) for _ in range(2))

    def enable_drills(self, bank, n_tasks):
        """Drill games (self.drill, set in place) restart from bank entry self.next_start (set in place) instead of a
        kickoff, at the game start, after a goal and when the drill's time cap runs out. Finished drills accumulate
        [count, attacker goals, defender goals] per task in self.task_stats. bank = env.scenarios.make_bank(...);
        call before capture()."""
        self.drills = True
        self.bank_pos, self.bank_ori, self.bank_ball, self.bank_vel, self.bank_att, self.bank_cap = bank
        self.bank_task = torch.arange(n_tasks, device=self.dev).repeat_interleave(len(self.bank_att) // n_tasks)
        self.drill = torch.zeros(self.B, dtype=torch.bool, device=self.dev)
        self.next_start = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.task_stats = torch.zeros(n_tasks, 3, device=self.dev, dtype=self.dt_)

    # --- game flow (sync-free and fixed-shape, so a step can be captured in a CUDA graph) ---

    STATE = ("pos", "vel", "ori", "ang", "ball", "bvel", "last_kick", "time", "score", "toucher", "potential",
             "_stat_last", "passes", "turnovers", "length", "outs", "stam", "restart", "restart_t", "kpot", "kicked", "kick_from",
             "owner", "own_t", "seg_start", "seg_cap", "seg_task", "seg_att", "poss", "touched")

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

    def _restart(self, m, p_random=0.0, rebase=True, taker=None):
        """New spawn where m (kickoff, or random with probability p_random); keeps time and score. After a goal
        (rebase=False) the potential stays 0, so shaping telescopes to zero between goals. taker (B,): the team kicking
        off under the kickoff rule (default: a random one)."""
        B, P, lo, hi = self.B, self.P, self.lo, self.hi
        self.poss, self.touched = torch.where(m, -1, self.poss), self.touched & ~m[:, None]
        rand = lambda *s: torch.rand(*s, device=self.dev, dtype=self.dt_)
        rnd = rand(B) < p_random
        pos = torch.where(rnd[:, None, None], lo + (hi - lo) * rand(B, P, 2), self.kick_pos)
        ori = torch.where(rnd[:, None], (2 * rand(B, P) - 1) * math.pi, self.kick_ori)
        ball = torch.where(rnd[:, None], lo + (hi - lo) * rand(B, 2), self.center)
        bvel = torch.zeros_like(ball)
        m1, m2 = m[:, None], m[:, None, None]
        kickoff = ~rnd & (~self.drill if self.drills else True)
        if self.rules["kickoff"]:
            team = (rand(B) < 0.5).long() if taker is None else taker
            sign = (1 - 2 * team).to(self.dt_)[:, None]  # +1: team 0 attacks +x
            f = int(self.n > 1)
            slot = torch.arange(P, device=self.dev)
            first, second = slot == (team * self.n + f)[:, None], (slot == (team * self.n + f + 1)[:, None]) & (self.n > 2)
            spot = self.center - (self.dims.player_radius + self.dims.ball_radius + 0.05) * sign * self.x_axis
            wait = self.center - 1.5 * sign * self.x_axis + 8.0 * self.y_axis
            pos = torch.where((kickoff[:, None] & first)[..., None], spot[:, None], pos)
            pos = torch.where((kickoff[:, None] & second)[..., None], wait[:, None], pos)
        if self.drills:
            k, d = self.next_start, self.drill
            pos, ori = torch.where(d[:, None, None], self.bank_pos[k], pos), torch.where(d[:, None], self.bank_ori[k], ori)
            ball, bvel = torch.where(d[:, None], self.bank_ball[k], ball), torch.where(d[:, None], self.bank_vel[k], bvel)
            self.seg_start = torch.where(m, self.time, self.seg_start)
            self.seg_cap = torch.where(m, self.bank_cap[k], self.seg_cap)
            self.seg_task = torch.where(m, torch.where(d, self.bank_task[k], -1), self.seg_task)
            self.seg_att = torch.where(m, self.bank_att[k], self.seg_att)
        self.pos, self.ori, self.ball = torch.where(m2, pos, self.pos), torch.where(m1, ori, self.ori), torch.where(m1, ball, self.ball)
        self.vel, self.bvel = torch.where(m2, 0.0, self.vel), torch.where(m1, bvel, self.bvel)
        self.ang = torch.where(m1, 0.0, self.ang)
        self.last_kick = torch.where(m1, -math.inf, self.last_kick)
        self.toucher = torch.where(m, -1, self.toucher)
        self.restart = torch.where(m, -1, self.restart)
        self.owner = torch.where(m, -1, self.owner)
        if self.rules["kickoff"]:
            self.restart = torch.where(m & kickoff, team, self.restart)
            self.restart_t = torch.where(m & kickoff, self.time, self.restart_t)
        self.kicked = self.kicked & ~m
        if rebase:
            self.potential = torch.where(m2, self._potentials(), self.potential)
            self.kpot = torch.where(m1, self._keeper_potential(), self.kpot)

    def set_state(self, idx, pos, ori, ball, ball_vel=None):
        """Place games idx (eager mode; e.g. scenarios and tests)."""
        self.pos[idx], self.ori[idx], self.ball[idx] = pos, wrap(ori), ball
        self.vel[idx], self.ang[idx] = 0.0, 0.0
        self.bvel[idx] = 0.0 if ball_vel is None else ball_vel
        self.last_kick[idx] = -math.inf
        self.stam[idx] = 1.0
        self.toucher[idx] = -1
        self.restart[idx] = -1
        self.owner[idx] = -1
        self.kicked[idx] = False
        self.kpot[idx] = self._keeper_potential()[idx]
        self.time[idx], self.length[idx], self.score[idx], self.passes[idx], self.turnovers[idx], self.outs[idx] = 0.0, 0, 0, 0, 0, 0
        self._stat_last[idx] = -1
        self.potential[idx] = self._potentials()[idx]

    def _drill_end(self, scored, scorer):
        seg = self.seg_task >= 0
        timeout = seg & ~scored & (self.time - self.seg_start >= self.seg_cap - 0.5 * self.dt)
        end = (seg & (scored | timeout)).to(self.dt_)
        att = (scored & (scorer == self.seg_att)).to(self.dt_)
        self.task_stats.index_add_(0, self.seg_task.clamp(min=0), torch.stack([end, att * end, (scored.to(self.dt_) - att) * end], 1))
        return timeout

    def capture(self, compile=False):
        """Record step() as a CUDA graph: one launch per step instead of thousands of small kernels. compile: fuse the
        step's kernels with torch.compile first (slow to build, faster to run)."""
        self._act = torch.zeros(self.B, self.P, self.act_dim, device=self.dev)
        step = torch.compile(self._step, dynamic=False) if compile else self._step
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._in_place(step, self._act)
        torch.cuda.current_stream().wait_stream(side)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._out = self._in_place(step, self._act)
        self.reset()
        return self

    def step(self, actions):
        """actions (B, P, act_dim) -> obs (B,P,D), reward (B,P), terminated (B,), truncated (B,), info.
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
        ball0 = self.ball
        kicker = self._kick(c[..., 3], c[..., 4])
        self._move_players(c[..., 0], c[..., 1], c[..., 2])
        self._move_ball()
        bvel_in = self.bvel
        first_toucher = self._collide()
        if self.rules["control"]:
            first_toucher = self._control(first_toucher, bvel_in)
        self._walls()
        goal = self._goal()
        self.time = self.time + self.dt

        touch = torch.where(kicker >= 0, kicker, first_toucher)
        passed = self._pass(touch, kicker, ball0)
        fresh = self._new_toucher(touch, passed)
        self.toucher = torch.where(touch >= 0, touch, self.toucher)
        if self.rules["out_of_bounds"]:
            self._hold(touch)
            self._out_of_bounds(goal == 0)
        scored = goal != 0
        scorer = torch.where(goal > 0, 0, 1)
        timeout = self._drill_end(scored, scorer) if self.drills else torch.zeros_like(scored)
        reward = self._rewards(scored, scorer, passed, scored | timeout, fresh)  # a goal or a drill timeout ends a segment: potential 0
        bad = ~(torch.isfinite(self.pos).all((1, 2)) & torch.isfinite(self.vel).all((1, 2)) & torch.isfinite(self.ball).all(1)
                & torch.isfinite(self.bvel).all(1) & torch.isfinite(reward).all(1))
        self.nan_resets += bad.sum()
        for k in ("pos", "vel", "ball", "bvel", "potential", "kpot"):
            setattr(self, k, torch.nan_to_num(getattr(self, k), 0.0, 0.0, 0.0))
        reward = torch.where(bad[:, None], 0.0, reward)
        scored = scored & ~bad
        term = scored & self.terminate_on_goal
        trunc = ~term & ((self.time >= self.game_len - 0.5 * self.dt) | bad)  # float32 time drifts; steps are multiples of dt
        self.score = self.score + torch.nn.functional.one_hot(scorer, 2) * scored[:, None]
        self._restart(scored & ~term, rebase=False, taker=1 - scorer)
        if self.drills:
            self._restart(timeout & ~scored & ~term, rebase=False)  # like a goal: the next segment's shaping starts from 0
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
        ok = ((d ** 2).sum(-1) <= self.kick_dist ** 2) & (self.time[:, None] - self.last_kick >= self.phys.kick_cooldown - 0.5 * self.dt)
        if self.rules["set_wait"] > 0:  # the restarting team waits before it may play the set piece
            wait = (self.restart >= 0) & (self.time - self.restart_t < self.rules["set_wait"] - 0.5 * self.dt)
            ok = ok & ~(wait[:, None] & (self.team[None] == self.restart[:, None]))
        return ok

    def _kick(self, power, angle):
        power = power.clamp(0, 1)
        kicking = self.can_kick() & (power > 0)
        if self.rules["control"]:
            kicking = self._tackle(kicking, power)
        any_k = kicking.any(1)
        direction = self.ori + angle * self.phys.kick_angle_range
        if self.rules["kick_noise"] > 0:
            direction = direction + self.rules["kick_noise"] * power ** self.rules["kick_noise_exp"] * torch.randn_like(power)
        imp = (power * self.phys.player_max_kick_impulse * self.rules["kick_scale"])[..., None] * torch.stack([direction.cos(), direction.sin()], -1)
        k = kicking.to(self.dt_)
        mean = (imp * k[..., None]).sum(1) / k.sum(1, keepdim=True).clamp(min=1)
        self.bvel = torch.where(any_k[:, None], mean, self.bvel)
        self.last_kick = torch.where(kicking, self.time[:, None], self.last_kick)
        if self.rules["control"]:
            self.owner = torch.where(any_k, -1, self.owner)
        return torch.where(any_k, torch.where(kicking, power, -1.0).argmax(1), -1)

    def _move_players(self, forward, lateral, turn):
        p, dt, stamina = self.phys, self.dt, self.rules["stamina"]
        f = 0.5 + 0.5 * self.stam if stamina else 1.0
        if self.rules["control"]:
            carrying = self._carrier() & ~self._in_hands() if self._hands else self._carrier()
            f = f * torch.where(carrying, self.rules["carry_speed"], 1.0)
        if self._dive:
            dive = self.keeper & self._in_box()
            if self.rules["dive_on_shot"]:
                dive = dive & self._shot_at()
            f = f * torch.where(dive, self.keeper_speed, 1.0)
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

    def _in_box(self):
        """(B, P) the player is inside its own penalty box."""
        x = torch.where(self.team == 0, self.pos[..., 0], self.L - self.pos[..., 0])
        return (x < self.box_depth) & ((self.pos[..., 1] - self.W / 2).abs() < self.box_half)

    def _carrier(self):
        """(B, P) the player holding the ball."""
        return torch.arange(self.P, device=self.dev) == self.owner[:, None]

    def _in_hands(self):
        """(B, P) the keeper holding the ball in its hands (keeper_hands): inside its own box, for at most hands_time."""
        fresh = (self.time - self.own_t < self.rules["hands_time"] - 0.5 * self.dt)[:, None]
        return self._carrier() & self.keeper & self._in_box() & fresh

    def _tackle(self, kicking, power):
        """Kicks on a held ball (see RULES): only the carrier's kick counts; if it does not kick, the strongest
        opponent's kick is a tackle that may win the ball. -> the kicks that move the ball."""
        held = (self.owner >= 0)[:, None]
        carrier = self._carrier()
        mine = self.team[None] == self.team[self.owner.clamp(min=0)][:, None]
        released = (kicking & carrier).any(1, keepdim=True)
        tries = held & kicking & ~mine & ~released & (self.time - self.own_t >= self.rules["control_immunity"] - 0.5 * self.dt)[:, None]
        if self._hands:
            tries = tries & ~self._in_hands().any(1, keepdim=True)
        k = torch.where(tries, power, -1.0).argmax(1, keepdim=True)
        tackler = tries & (torch.arange(self.P, device=self.dev) == k)
        heading = torch.stack([self.ori.cos(), self.ori.sin()], -1)
        carrier_pos = torch.gather(self.pos, 1, self.owner.clamp(min=0)[:, None, None].expand(-1, 1, 2))
        carrier_dir = torch.gather(heading, 1, self.owner.clamp(min=0)[:, None, None].expand(-1, 1, 2))
        rel = self.pos - carrier_pos
        behind = (rel * carrier_dir).sum(-1) < -0.5 * rel.norm(dim=-1)
        p = self.rules["tackle"] * torch.where(behind, 0.5, 1.0)
        won = tackler & (torch.rand_like(power) < p)
        got = won.any(1)
        self.owner = torch.where(got, won.to(torch.long).argmax(1), self.owner)
        self.own_t = torch.where(got, self.time, self.own_t)
        self.last_kick = torch.where(tackler & ~won, self.time[:, None] + self.rules["tackle_cooldown"] - self.phys.kick_cooldown, self.last_kick)
        self.last_kick = torch.where(won, self.time[:, None], self.last_kick)
        return kicking & ~(held & ~carrier)

    def _control(self, first_toucher, bvel_in):
        """Trap a loose ball (see RULES), then keep a held ball just in front of its carrier. A ball arriving too fast
        bounces off and cannot be trapped by that player for 0.3 s. -> toucher this step."""
        d = (self.pos - self.ball[:, None]).norm(dim=-1)
        rel = (bvel_in[:, None] - self.vel).norm(dim=-1)
        catch = self.keeper & self._in_box()
        ok = (d <= self.kick_dist) & ((rel <= self.rules["trap_speed"]) | catch) & (self.time[:, None] - self.last_kick >= 0.3)
        loose = (self.owner < 0)[:, None]
        hot = loose & (d <= self.kick_dist) & (rel > self.rules["trap_speed"]) & ~catch
        ok = ok & loose & (self.restart < 0)[:, None]
        trap = ok.any(1)
        self.owner = torch.where(trap, torch.where(ok, d, math.inf).argmin(1), self.owner)
        self.own_t = torch.where(trap, self.time, self.own_t)
        self.last_kick = torch.where(hot & ~ok, self.time[:, None], self.last_kick)
        open_ball = ~self._in_hands().any(1, keepdim=True) if self._hands else True  # not in a keeper's hands
        if self._claim:  # a keeper in its box smothers a ball an opponent carries within its reach
            theirs = (self.owner >= 0)[:, None] & (self.team[None] != self.team[self.owner.clamp(min=0)][:, None]) & open_ball
            near = catch & theirs & (d <= self.kick_dist + self.rules["keeper_reach"]) & (self.restart < 0)[:, None]
            claim = near & (torch.rand_like(d) < self.keeper_claim)
            got = claim.any(1)
            self.owner = torch.where(got, claim.to(torch.long).argmax(1), self.owner)
            self.own_t = torch.where(got, self.time, self.own_t)
        if self.rules["steal"] > 0:  # whoever reaches a carried ball can take it: opponents' bodies, keepers' hands
            held = (self.owner >= 0)[:, None]
            theirs = held & (self.team[None] != self.team[self.owner.clamp(min=0)][:, None]) & open_ball
            body = d <= self.dims.player_radius + self.dims.ball_radius + 0.1
            hands = catch & (d <= self.kick_dist + self.rules["keeper_reach"])
            settled = (self.time - self.own_t >= 0.3 - 0.5 * self.dt)[:, None]
            p = torch.where(hands, 1.0, self.rules["steal"])
            steal = theirs & (body | hands) & settled & (self.restart < 0)[:, None] & (torch.rand_like(d) < p)
            got = steal.any(1)
            self.owner = torch.where(got, torch.where(steal, d, math.inf).argmin(1), self.owner)
            self.own_t = torch.where(got, self.time, self.own_t)
        held = self.owner >= 0
        o = self.owner.clamp(min=0)[:, None]
        pos, ori = torch.gather(self.pos, 1, o[..., None].expand(-1, 1, 2))[:, 0], torch.gather(self.ori, 1, o)
        gap = self.dims.player_radius + self.dims.ball_radius + 0.05
        if self.rules["dribble_gap"] > 0:
            speed = torch.gather(self.vel, 1, o[..., None].expand(-1, 1, 2))[:, 0].norm(dim=-1, keepdim=True)
            extra = self.rules["dribble_gap"] * (speed / (self.phys.player_max_speed * self.rules["carry_speed"])).clamp(max=1.0)
            if self._hands:  # the ball stays in a keeper's hands
                extra = torch.where(self._in_hands().any(1, keepdim=True), 0.0, extra)
            gap = gap + extra
        front = pos + gap * torch.cat([ori.cos(), ori.sin()], -1)
        self.ball = torch.where(held[:, None], front, self.ball)
        self.bvel = torch.where(held[:, None], torch.gather(self.vel, 1, o[..., None].expand(-1, 1, 2))[:, 0], self.bvel)
        return torch.where(held, self.owner, first_toucher)

    def _move_ball(self):
        v = self.bvel * self.phys.ball_friction_factor ** (self.dt / REFERENCE_DT)
        speed = torch.hypot(v[:, 0], v[:, 1])[:, None]
        v = torch.where(speed > self.phys.ball_max_speed, v * self.phys.ball_max_speed / speed.clamp(min=1e-12), v)
        self.bvel = torch.where(speed < VELOCITY_EPS, 0.0, v)
        step = self.dt * self.bvel
        self.ball = self.ball + self._sweep(step) * step

    def _sweep(self, step):
        """(B, 1) fraction of the ball's step travelled before it first meets a player (1 if none): a fast ball moves
        further than a player is wide in one step and would pass through. It stops just inside contact, so _collide
        resolves the hit."""
        f = self.ball[:, None] - self.pos
        reach = self._contact()[..., : self.P, self.P] * (1 - 1e-4)
        a = (step ** 2).sum(-1)[:, None]
        b = 2 * (f * step[:, None]).sum(-1)
        c = (f ** 2).sum(-1) - reach ** 2
        disc = b ** 2 - 4 * a * c
        t = (-b - disc.clamp(min=0).sqrt()) / (2 * a).clamp(min=1e-12)
        inside = (c <= 0) & (b < 0)  # already touching a player and moving into it: stay put
        hit = inside | ((c > 0) & (disc >= 0) & (t >= 0) & (t < 1))
        t = torch.where(inside, 0.0, t)
        return torch.where(hit, t, 1.0).min(1).values[:, None]

    def _contact(self):
        """Contact distances, (P+1, P+1) or with keeper hands (B, P+1, P+1): a keeper inside its own box blocks the
        ball further out."""
        if not self.rules["keeper_reach"]:
            return self.rsum
        x = torch.where(self.team == 0, self.pos[..., 0], self.L - self.pos[..., 0])
        box = (x < self.box_depth) & ((self.pos[..., 1] - self.W / 2).abs() < self.box_half)
        ext = self.hands * box
        rs = self.rsum.expand(self.B, -1, -1).clone()
        rs[:, : self.P, self.P] += ext
        rs[:, self.P, : self.P] += ext
        return rs

    def _collide(self):
        """Sequential pairwise disc collisions, row-major pair order, as in World._resolve_collisions."""
        pos = torch.cat([self.pos, self.ball[:, None]], 1)
        vel = torch.cat([self.vel, self.bvel[:, None]], 1)
        ball, rsum, inv = self.P, self._contact(), self.inv_mass
        touched = torch.zeros(self.B, self.P + 1, dtype=torch.bool, device=self.dev)
        anchored = self.keeper & self._in_box() if self._anchor else None  # opponents bounce off a keeper in its box
        for _ in range(COLLISION_ITERATIONS):
            delta = pos[:, :, None] - pos[:, None]
            overlap = (delta ** 2).sum(-1) < rsum ** 2
            for i, j in self.pairs:
                dx, dy = pos[:, i, 0] - pos[:, j, 0], pos[:, i, 1] - pos[:, j, 1]
                dist = torch.hypot(dx, dy)
                min_dist = rsum[..., i, j]
                act = overlap[:, i, j] & (dist < min_dist)
                ok = dist > 1e-8
                safe = torch.where(ok, dist, 1.0)
                normal = torch.stack([torch.where(ok, dx / safe, 1.0), torch.where(ok, dy / safe, 0.0)], -1)
                inv_i, inv_j = inv[i], inv[j]
                if anchored is not None and (i, j) in self.keeper_pairs:
                    inv_i = torch.where(anchored[:, i], 0.0, inv_i)[:, None]
                    inv_j = torch.where(anchored[:, j], 0.0, inv_j)[:, None]
                inv_sum = (inv_i + inv_j).clamp(min=1e-9)  # two anchored keepers never touch
                corr = ((min_dist - dist)[:, None] / inv_sum * act[:, None]) * normal
                pos[:, i] += corr * inv_i
                pos[:, j] -= corr * inv_j
                closing = ((vel[:, i] - vel[:, j]) * normal).sum(-1)
                e = self.e_ball if j == ball else self.phys.restitution_player_player
                imp = (-(1 + e) * closing[:, None] / inv_sum * (act & (closing < 0))[:, None]) * normal
                vel[:, i] += imp * inv_i
                vel[:, j] -= imp * inv_j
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
        """Set piece where the ball left the pitch (see RULES): goal kick, corner or throw-in for the team that did not
        touch it last (an untouched ball: the team defending the nearer goal line)."""
        x, y, inset = self.ball[:, 0], self.ball[:, 1], 3.0
        over_goal_line = live & ((x < 0) | (x > self.L))
        out = over_goal_line | (live & ((y < 0) | (y > self.W)))
        near = (x > self.L / 2).long()  # team defending the nearer goal line (team 0 defends x = 0)
        taker_team = torch.where(self.toucher >= 0, 1 - self.team[self.toucher.clamp(min=0)], near)
        corner = over_goal_line & (taker_team != near)
        side = lambda c, lo, hi: torch.where(c, torch.full_like(x, lo), hi)  # scalar-only where() is float32
        side_x, side_y = side(x < self.L / 2, inset, self.L - inset), side(y < self.W / 2, inset, self.W - inset)
        kick_x = side(x < self.L / 2, 0.1 * self.L, 0.9 * self.L)
        bx = torch.where(corner, side_x, torch.where(over_goal_line, kick_x, x.clamp(inset, self.L - inset)))
        by = torch.where(corner, side_y, torch.where(over_goal_line, self.W / 2, side_y))
        ball = torch.stack([bx, by], -1)
        kick = over_goal_line & ~corner
        ix = torch.where(corner, self.L / 2 - bx, torch.where(kick, torch.sign(self.L / 2 - bx), 0.0))
        iy = torch.where(corner, self.W / 2 - by, torch.where(kick, 0.0, torch.sign(self.W / 2 - by)))
        inward = torch.stack([ix, iy], -1)
        inward = inward / inward.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        dist = torch.where(self.team[None] == taker_team[:, None], (self.pos - ball[:, None]).norm(dim=-1), math.inf)
        taker = out[:, None] & (torch.arange(self.P, device=self.dev) == dist.argmin(1, keepdim=True))  # (B, P)
        spot = ball - (self.dims.player_radius + self.dims.ball_radius + 0.5 * self.phys.kick_reach) * inward
        self.pos = torch.where(taker[..., None], spot[:, None], self.pos)
        self.ori = torch.where(taker, torch.atan2(inward[:, 1], inward[:, 0])[:, None], self.ori)
        self.vel, self.ang = torch.where(taker[..., None], 0.0, self.vel), torch.where(taker, 0.0, self.ang)
        if self.rules["set_shift"] > 0:
            moved = out[:, None] & ~taker
            to = self._set_targets(ball, taker, taker_team, corner, kick, ~over_goal_line)
            jog = self.pos + self.rules["set_shift"] * (to - self.pos) + 0.5 * torch.randn_like(self.pos)
            jog = torch.maximum(torch.minimum(jog, self.hi), self.lo)
            edge = torch.where(taker_team == 0, self.box_depth + 1, self.L - self.box_depth - 1)[:, None]  # goal kicks: clear the box
            x = torch.where(taker_team[:, None] == 0, jog[..., 0].maximum(edge), jog[..., 0].minimum(edge))
            defender = (kick[:, None] & (self.team[None] != taker_team[:, None]))[..., None]
            jog = torch.where(defender, torch.stack([x, jog[..., 1]], -1), jog)
            self.pos = torch.where(moved[..., None], jog, self.pos)
            self.vel = torch.where(moved[..., None], 0.0, self.vel)
        self.ball = torch.where(out[:, None], ball, self.ball)
        self.bvel = torch.where(out[:, None], 0.0, self.bvel)
        self.restart = torch.where(out, taker_team, self.restart)
        self.owner = torch.where(out, -1, self.owner)
        self.restart_t = torch.where(out, self.time, self.restart_t)
        self.outs = self.outs + out.long()
        self._push()

    def _set_targets(self, ball, taker, taker_team, corner, goal_kick, throw_in):
        """(B, P, 2) role spots at a set piece, built in the restarting team's attacking frame (u from its own goal line,
        mirrored back for team 1). Keepers: 2 m out on the goal-ball line. Defenders: 2 m goal-side of their nearest
        attacker (outside the box at a goal kick). Attackers: box spots at a corner (nearest free spot, slot order), a
        short option up the line plus a shift to the ball side at a throw-in, a wide spread in their own half at a goal
        kick."""
        L, W, n = self.L, self.W, self.n
        flip = (taker_team == 1)[:, None, None]
        frame = lambda p: torch.where(flip, torch.stack([L - p[..., 0], W - p[..., 1]], -1), p)  # involution
        pos, b = frame(self.pos), frame(ball[:, None])  # (B, P, 2), (B, 1, 2)
        att = self.team[None] == taker_team[:, None]  # (B, P)
        outfield = ~self.keeper[None] & ~taker
        unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        c = lambda x, y: x * self.x_axis + y * self.y_axis  # no host-to-device copy inside a captured graph
        home, away = c(0.0, W / 2), c(L, W / 2)  # the restarting team's goal, the goal it attacks
        keeper = torch.where(att[..., None], home + 2 * unit(b - home), away + 2 * unit(b - away))

        side = torch.sign(b[..., 1] - W / 2)[..., None]  # (B, 1, 1): the ball's half of the width
        gw, ps, bd = self.goal_width / 2, self.dims.penalty_spot_distance, self.box_depth
        spots = torch.stack(torch.broadcast_tensors(  # (B, 5, 2): near post, penalty spot, far post, wide edges of the box
            away + c(-2, 0) + side * c(0, 0.6 * gw), away + c(-ps, 0), away + c(-3, 0) - side * c(0, 0.6 * gw),
            away + c(-bd - 1, 0) - side * c(0, 0.3 * W), away + c(-bd + 2, 0) + side * c(0, 0.3 * W)), 2)[:, 0]
        corner_to = pos.clone()
        free = torch.ones(spots.shape[:2], dtype=torch.bool, device=self.dev)
        for i in range(self.P):  # greedy unique assignment in slot order (P is small)
            who = att[:, i] & outfield[:, i]
            dist = torch.where(free, (spots - pos[:, i : i + 1]).norm(dim=-1), math.inf)
            k = dist.argmin(1)
            corner_to[:, i] = torch.where(who[:, None], spots[torch.arange(len(ball), device=self.dev), k], corner_to[:, i])
            free = free & ~(who[:, None] & (torch.arange(spots.shape[1], device=self.dev) == k[:, None]))

        lane = torch.where(outfield & att, (pos - b).norm(dim=-1), math.inf)
        support = torch.arange(self.P, device=self.dev) == lane.argmin(1, keepdim=True)  # nearest outfielder comes short
        short = b + c(6.0, 0) - side * c(0, 3.0)
        shifted = torch.stack([pos[..., 0], pos[..., 1] + 0.4 * (b[..., 1] - pos[..., 1])], -1)
        throw_to = torch.where(support[..., None], short.expand_as(pos), shifted)
        lanes = (torch.arange(self.P, device=self.dev) % n) / n * W  # (P,): slot i of a team takes width lane i / n
        spread = torch.stack(torch.broadcast_tensors(pos[..., 0].clamp(0.25 * L, 0.4 * L), lanes), -1)

        typed = lambda cn, th, gk: torch.where(corner[:, None, None], cn, torch.where(throw_in[:, None, None], th, gk))
        attack = typed(corner_to, throw_to, spread)

        # defenders mark where the attackers are heading (greedy unique, slot order); spare ones guard the ball-goal line
        arrive = pos + self.rules["set_shift"] * (attack - pos)
        free = att & outfield  # (B, P) attackers still unmarked
        rows = torch.arange(len(ball), device=self.dev)
        zone = away + 0.4 * (b - away)
        defend = zone.expand_as(pos).clone()
        for i in range(self.P):
            who = ~att[:, i] & ~self.keeper[i]
            d = torch.where(free, (arrive - pos[:, i : i + 1]).norm(dim=-1), math.inf)
            k = d.argmin(1)
            some = free.any(1) & who
            target = arrive[rows, k]
            defend[:, i] = torch.where(some[:, None], target + 2 * unit(away - target), defend[:, i])
            free = free & ~(some[:, None] & (torch.arange(self.P, device=self.dev) == k[:, None]))
        out_of_box = torch.stack([defend[..., 0].clamp(min=self.box_depth + 2), defend[..., 1]], -1)
        defend = torch.where(goal_kick[:, None, None], out_of_box, defend)
        to = torch.where(self.keeper[None, :, None], keeper, torch.where(att[..., None], attack, defend))
        return frame(to)

    def _hold(self, touch):
        """End a set piece once the restarting team touches the ball or restart_hold passes, else keep the other
        team set_distance from the ball."""
        taken = (touch >= 0) & (self.team[touch.clamp(min=0)] == self.restart)
        expired = self.time - self.restart_t >= self.rules["restart_hold"] - 0.5 * self.dt
        self.restart = torch.where(taken | expired, -1, self.restart)
        self._push()

    def _push(self):
        d = self.pos - self.ball[:, None]
        dist = d.norm(dim=-1)
        unit = torch.where((dist > 1e-6)[..., None], d / dist.clamp(min=1e-6)[..., None], self.x_axis)
        sd = self.rules["set_distance"]
        push = (self.restart[:, None] >= 0) & (self.team[None] != self.restart[:, None]) & (dist < sd)
        to, ball = self.ball[:, None] + sd * unit, self.ball[:, None]
        to = torch.where((to > self.hi) | (to < self.lo), 2 * ball - to, to)  # reflect off the lines, keeping set_distance
        pushed = torch.maximum(torch.minimum(to, self.hi), self.lo)
        self.pos = torch.where(push[..., None], pushed, self.pos)
        self.vel = torch.where(push[..., None], 0.0, self.vel)

    def _goal(self):
        x, y = self.ball[:, 0], self.ball[:, 1]
        mouth = (y >= self.goal_lo) & (y <= self.goal_hi)
        return torch.where(mouth & (x < 0), -1, torch.where(mouth & (x > self.L), 1, 0))

    # --- rewards (FootballEnv._potentials / _rewards) ---

    def _pass(self, touch, kicker, ball0):
        """(B,) passing team (-1 if none): a teammate receives a ball the previous toucher kicked 5 m or more away."""
        prev = self._stat_last
        recv = (touch >= 0) & (prev >= 0) & (touch != prev)
        same = self.team[touch.clamp(min=0)] == self.team[prev.clamp(min=0)]
        far = (self.ball - self.kick_from).norm(dim=-1) >= 5.0
        passed = torch.where(recv & same & self.kicked & far, self.team[prev.clamp(min=0)], -1)
        self.kick_from = torch.where((kicker >= 0)[:, None], ball0, self.kick_from)
        self.kicked = (kicker >= 0) | (self.kicked & ~recv)
        return passed

    def _new_toucher(self, touch, passed):
        """(B,) bool: the pass receiver `touch` is a field player new to his team's current possession."""
        t = touch.clamp(min=0)
        hit = touch >= 0
        turn = hit & (self.team[t] != self.poss)
        self.poss = torch.where(turn, self.team[t], self.poss)
        self.touched = self.touched & ~turn[:, None]
        me = torch.nn.functional.one_hot(t, self.P).bool() & hit[:, None]
        new = (passed >= 0) & ~(self.touched & me).any(1) & ~self.keeper[t]
        self.touched = self.touched | me
        return new

    def _possession(self):
        """(B, P): +-(0.5 + the ball's progress toward the possessing team's goal), signed by team. The possessing team
        carries the ball, else takes the pending set piece, else touched it last (a pass in flight stays ours)."""
        last = self.team[self.toucher.clamp(min=0)]
        side = torch.where(self.owner >= 0, self.team[self.owner.clamp(min=0)], torch.where(self.restart >= 0, self.restart, last))
        held = (self.owner >= 0) | (self.restart >= 0) | (self.toucher >= 0)
        prog = torch.where(side == 0, self.ball[:, 0], self.L - self.ball[:, 0]) / self.L
        v = torch.where(held, 0.5 + prog, 0.0)
        return torch.where(self.team[None] == side[:, None], v[:, None], -v[:, None])

    def _keeper_potential(self):
        """(B, P): minus the keeper's distance (per 10 m, capped at 2) to 2 m in front of its goal towards the ball."""
        d = self.ball[:, None] - self.own_goal
        spot = self.own_goal + 2.0 * d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        keeper = -self.events[0] * self.keeper * ((self.pos - spot).norm(dim=-1) / 10.0).clamp(max=2.0)
        out = keeper + self.events[2] * self._on_target()
        if self.cfg["possession"]:
            out = out + self.events[3] * self._possession()
        return out

    def _on_target(self):
        """(B, P): +1 for the team whose attacked goal the rolling ball reaches between the posts, -1 for the other team
        (a potential: the reward of a shot is given back if it is saved or misses)."""
        f = self.phys.ball_friction_factor ** (self.dt / REFERENCE_DT)
        reach = self.bvel.norm(dim=-1) * self.dt / (1 - f)
        vx = self.bvel[:, 0]
        right = self._heading(self.L - self.ball[:, 0], vx, reach)
        left = self._heading(self.ball[:, 0], -vx, reach)
        s = right.to(self.dt_) - left.to(self.dt_)
        return torch.where(self.team == 0, s[:, None], -s[:, None])

    def _shot_at(self):
        """(B, P): a loose ball is rolling on target into this player's own goal (a shot to save)."""
        f = self.phys.ball_friction_factor ** (self.dt / REFERENCE_DT)
        reach = self.bvel.norm(dim=-1) * self.dt / (1 - f)
        loose = self.owner < 0
        at0 = loose & self._heading(self.ball[:, 0], -self.bvel[:, 0], reach)  # into team 0's goal (x = 0)
        at1 = loose & self._heading(self.L - self.ball[:, 0], self.bvel[:, 0], reach)
        return torch.where(self.team == 0, at0[:, None], at1[:, None])

    def _heading(self, dx, vx, reach):
        t = dx / vx.clamp(min=1e-6)
        y = self.ball[:, 1] + self.bvel[:, 1] * t
        return (vx > 0.5) & (dx * self.bvel.norm(dim=-1) <= reach * vx) & (y > self.goal_lo) & (y < self.goal_hi)

    def _potentials(self):
        """(B, 3, P) potentials: ball proximity, ball progress, spacing; weights in self.shaping (annealable)."""
        to_ball = (self.pos - self.ball[:, None]).pow(2).sum(-1).sqrt()
        if self.cfg["keeper"] and self.n > 1:  # the keeper leaves the chase
            to_ball = torch.where(self.keeper, math.inf, to_ball)
        if self.team_proximity:
            t0, t1 = to_ball[:, : self.n].min(1).values, to_ball[:, self.n :].min(1).values
            to_ball = torch.where(self.team == 0, t0[:, None], t1[:, None])
        ball_to_goal = (self.attack_goal - self.ball[:, None]).pow(2).sum(-1).sqrt()
        d = (self.pos[:, :, None] - self.pos[:, None]).pow(2).sum(-1).sqrt()
        crowd = ((1 - d / (0.1 * self.L)).clamp(min=0) * self.mates).sum(-1)
        return -self.shaping[:, None] * torch.stack([to_ball / self.diag, ball_to_goal / self.diag, crowd], 1)

    def _rewards(self, scored, scorer, passed, end, fresh=None):
        """Goal reward plus potential-based shaping F = gamma * phi(s') - phi(s), with phi = 0 at segment ends (goals,
        drill timeouts). With shaping gamma equal to the learner's discount this leaves the optimal policies (and the Nash
        equilibria of the game) unchanged; event rewards (pass) are not potential-based and do change them."""
        cfg = self.cfg
        goal = torch.where(self.team == scorer[:, None], cfg["goal"], -cfg["goal"]) * scored[:, None]
        nxt = torch.where(end[:, None, None], 0.0, self._potentials())
        shaping = cfg["gamma"] * nxt - self.potential
        self.potential = nxt
        reward = goal + shaping.sum(1)
        self.last_components = {"goal": goal, "ball_proximity": shaping[:, 0], "ball_progress": shaping[:, 1], "spacing": shaping[:, 2]}
        if cfg["keeper"] or cfg["pass"] or cfg["shot"] or cfg["possession"] or cfg["touch"]:
            knxt = torch.where(end[:, None], 0.0, self._keeper_potential())
            keeper, self.kpot = cfg["gamma"] * knxt - self.kpot, knxt
            pas = self.events[1] * (self.team[None] == passed[:, None])
            reward = reward + keeper + pas
            self.last_components.update(keeper=keeper, pass_=pas)
            if cfg["touch"] and fresh is not None:
                tch = self.events[4] * (fresh[:, None] & (self.team[None] == passed[:, None]))
                reward = reward + tch
                self.last_components.update(touch=tch)
        return reward

    # --- observations (FootballEnv._team_frame / _agent_obs) ---

    def mirror_signs(self):
        """(obs_dim,), (act_dim,) sign flips under the pitch's left-right (y) mirror, a symmetry of the game."""
        player, ball = [1, -1, 1, -1, 1, -1, -1], [1, -1, 1, -1]
        extras = [1, -1, 1, 1, -1, 1, -1, 1, 1, -1, 1, 1, 1]  # ego ball (3), relative ball velocity (2), 2 ego goals, kick, time
        obs = player * self.P + ball + extras + [1] * self.rules["out_of_bounds"] + [1] * self.rules["control"]
        obs += [1] * (self.rules["stamina"] > 0)
        assert len(obs) == self.obs_dim
        act = [1, -1, -1, 1, -1]
        return torch.tensor(obs, dtype=self.dt_, device=self.dev), torch.tensor(act, dtype=self.dt_, device=self.dev)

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
                              (1.0 - self.time / self.game_len)[:, None].expand(B, P)], -1)
        out = [players.flatten(2), ball * (2 / size) - 1, bvel / vmax, extras]
        if self.rules["out_of_bounds"]:
            mine = self.restart[:, None] == self.team[None]
            out.append(torch.where(self.restart[:, None] < 0, 0.0, torch.where(mine, 1.0, -1.0)).to(self.dt_)[..., None])
        if self.rules["control"]:
            ours = self.team[self.owner.clamp(min=0)][:, None] == self.team[None]
            flag = torch.where(self._carrier(), 1.0, torch.where(ours, 0.5, -1.0))
            out.append(torch.where((self.owner >= 0)[:, None], flag, 0.0).to(self.dt_)[..., None])
        if self.rules["stamina"]:
            out.append(self.stam[..., None])
        return torch.cat(out, -1).clamp(-1, 1)

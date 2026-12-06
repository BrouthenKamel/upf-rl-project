"""Batched team policies on the GPU: obs (N, n, D) of one team's players (team frame, player order) -> actions (N, n, 5).

`scripted_team` reproduces gameai.scripted_team.make_scripted_team; the other styles are training-only opponents.
"""
import math

import torch

from env.environment import PLAYER_FEATURES

HALF_PI = math.pi / 2


def _rot(obs, v):
    """World -> body frame of each player."""
    c, s = obs[..., 4], obs[..., 5]
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def _drive(bm, obs, target_b, face_b, speed=1.0, gain=1.5):
    """Move command toward a body-frame target and turn command toward a body-frame direction (+ its bearing)."""
    move = speed * (gain * target_b - _rot(obs, obs[..., 2:4] * bm.phys.player_max_speed)).clamp(-1, 1)
    err = torch.atan2(face_b[..., 1], face_b[..., 0])
    turn = (2 * err - 0.5 * obs[..., 6] * math.pi).clamp(-1, 1)
    return move, turn, err


def _act(move, turn, kick, angle):
    return torch.cat([move, turn[..., None], kick[..., None], angle[..., None]], -1)


def _can_kick(obs):
    return obs[..., -2] > 0.5


def _kick_angle(vec_b):
    return (torch.atan2(vec_b[..., 1], vec_b[..., 0]) / HALF_PI).clamp(-1, 1)


def _clear(obs, power=1.0):
    return torch.where(_can_kick(obs), power, -1.0), _kick_angle(-obs[..., -5:-3])


def _keeper(bm, obs, speed=1.0, stand_off=2.5, rush_radius=6.0):
    """env.opponents.keeper_policy on obs (N, D)."""
    ball_b, goal_b = obs[:, -13:-11] * obs[:, -11:-10] * bm.diag, obs[:, -5:-3] * obs[:, -3:-2] * bm.diag
    goal_to_ball = ball_b - goal_b
    reach = goal_to_ball.norm(dim=-1, keepdim=True)
    guard = goal_b + goal_to_ball / reach.clamp(min=1e-6) * (0.5 * reach).clamp(max=stand_off)
    move, turn, _ = _drive(bm, obs, torch.where(reach < rush_radius, ball_b, guard), obs[:, -13:-11], speed)
    return _act(move, turn, *_clear(obs))


class _View:
    """World-frame positions of the team (N, n, 2), the ball (N, 1, 2) and the field-player index of each player."""
    def __init__(self, bm, obs):
        n, size = bm.n, torch.tensor([bm.L, bm.W], device=bm.dev, dtype=obs.dtype)
        self.size, self.n, self.f0 = size, n, int(n > 1)
        self.pos = (obs[:, 0, : n * PLAYER_FEATURES].reshape(-1, n, PLAYER_FEATURES)[..., :2] + 1) / 2 * size
        o = bm.P * PLAYER_FEATURES
        self.ball = ((obs[:, :1, o : o + 2] + 1) / 2 * size)
        self.field = torch.arange(n, device=bm.dev) - self.f0  # -1 for the keeper
        self.nf = n - self.f0
        d = (self.pos[:, self.f0 :] - self.ball).norm(dim=-1)
        self.chaser = d.argmin(1)  # field index of the field player closest to the ball
        self.is_chaser = self.field == self.chaser[:, None]


def _approach(pos, ball, aim):
    """Target that gets behind the ball (relative to aim) and then pushes through it."""
    behind, d = ball - 1.2 * aim, pos - ball
    perp = torch.stack([-aim[..., 1], aim[..., 0]], -1)
    side = torch.where(aim[..., 0] * d[..., 1] - aim[..., 1] * d[..., 0] >= 0, 1.0, -1.0)
    go_around = ((pos - behind).norm(dim=-1) > 1.0) & ((d * aim).sum(-1) > -0.3)
    return torch.where(go_around[..., None], behind + side[..., None] * perp, ball + 0.5 * aim)


def _xy(x, y):
    return torch.stack(torch.broadcast_tensors(x, y), -1)


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def _with_keeper(bm, obs, speed, act):
    if bm.n > 1:
        act[:, 0] = _keeper(bm, obs[:, 0], speed)
    return act


def scripted_team(bm, shoot_range=0.45, dribble_power=0.35, speed=1.0):
    def policy(obs):
        v = _View(bm, obs)
        goal = torch.stack([obs.new_tensor(bm.L), obs.new_tensor(bm.W / 2)])
        aim = _unit(goal - v.ball)
        lane = v.field - (v.field > v.chaser[:, None]).long()
        support = _xy((v.ball[..., 0] - 0.15 * bm.L).clamp(0.15 * bm.L, 0.8 * bm.L), bm.W * (lane + 1) / v.nf)
        target = torch.where(v.is_chaser[..., None], _approach(v.pos, v.ball, aim), support)
        face = torch.where(v.is_chaser[..., None], aim, v.ball - v.pos)
        move, turn, err = _drive(bm, obs, _rot(obs, target - v.pos), _rot(obs, face), speed)
        shoot = (goal - v.ball).norm(dim=-1) < shoot_range * bm.L
        kick = torch.where(_can_kick(obs) & (err.abs() < HALF_PI) & v.is_chaser, torch.where(shoot, 1.0, dribble_power), -1.0)
        angle = torch.where(v.is_chaser, (err / HALF_PI).clamp(-1, 1), 0.0)
        return _with_keeper(bm, obs, speed, _act(move, turn, kick, angle))
    return policy


def rusher_team(bm):
    """Everybody chases the ball and drives it at the opponent goal at full power."""
    def policy(obs):
        ball_b = obs[..., -13:-11] * obs[..., -11:-10] * bm.diag
        move, turn, _ = _drive(bm, obs, ball_b, obs[..., -13:-11], gain=3.0)
        return _act(move, turn, torch.where(_can_kick(obs), 1.0, -1.0), _kick_angle(obs[..., -8:-6]))
    return policy


def wall_team(bm, line=0.4, spread=0.18):
    """Keeper plus field players holding a line between ball and own goal (never past midfield), clearing hard."""
    def policy(obs):
        v = _View(bm, obs)
        reachable = ((v.pos - v.ball).norm(dim=-1) < 4.0) & (v.ball[..., 0] < 0.5 * bm.L)
        y = bm.W / 2 + 0.5 * (v.ball[..., 1] - bm.W / 2) + (v.field - (v.nf - 1) / 2) * spread * bm.W
        x = (0.4 * v.ball[..., 0] + 0.1 * bm.L).clamp(0.1 * bm.L, line * bm.L).expand_as(y)
        hold = _xy(x, y.clamp(2.0, bm.W - 2.0))
        target = torch.where(reachable[..., None], v.ball, hold)
        move, turn, _ = _drive(bm, obs, _rot(obs, target - v.pos), _rot(obs, v.ball - v.pos), gain=2.0)
        return _with_keeper(bm, obs, 1.0, _act(move, turn, torch.where(_can_kick(obs), 1.0, -1.0), _kick_angle(obs[..., -8:-6])))
    return policy


def passer_team(bm, shoot_range=0.45, pass_power=0.6, dribble_power=0.35):
    """The player closest to the ball passes to the most advanced teammate if ahead of the ball, else shoots or
    dribbles; the others hold formation spots that shift with the ball."""
    def policy(obs):
        v = _View(bm, obs)
        goal = torch.stack([obs.new_tensor(bm.L), obs.new_tensor(bm.W / 2)])
        receivers = torch.where((v.field >= 0) & ~v.is_chaser, v.pos[..., 0], -1e9)  # the chaser's teammates
        best = receivers.argmax(1)
        mate = v.pos[torch.arange(len(obs), device=obs.device), best][:, None]
        passing = (receivers.gather(1, best[:, None]) > v.ball[..., 0] + 2.0)[..., None]
        aim = _unit(torch.where(passing, mate, goal) - v.ball)
        spot_x = (0.25 * bm.L + 0.5 * v.ball[..., 0] + torch.where(v.field % 2 == 0, 0.1, -0.1) * bm.L).clamp(0.15 * bm.L, 0.85 * bm.L)
        spot = _xy(spot_x, bm.W * (v.field + 1) / (v.nf + 1))
        target = torch.where(v.is_chaser[..., None], _approach(v.pos, v.ball, aim), spot)
        face = torch.where(v.is_chaser[..., None], aim, v.ball - v.pos)
        move, turn, err = _drive(bm, obs, _rot(obs, target - v.pos), _rot(obs, face))
        shoot = (goal - v.ball).norm(dim=-1) < shoot_range * bm.L
        power = torch.where(passing[..., 0], pass_power, torch.where(shoot, 1.0, dribble_power))
        kick = torch.where(_can_kick(obs) & (err.abs() < HALF_PI) & v.is_chaser, power, -1.0)
        angle = torch.where(v.is_chaser, (err / HALF_PI).clamp(-1, 1), 0.0)
        return _with_keeper(bm, obs, 1.0, _act(move, turn, kick, angle))
    return policy


def _reference_obs(factory):
    """Bots read the reference observation layout from the end: drop features appended by rule variants (stamina)."""
    def build(bm, **knobs):
        policy = factory(bm, **knobs)
        return policy if bm.obs_dim == bm.base_obs_dim else (lambda obs: policy(obs[..., : bm.base_obs_dim]))
    return build


BOTS = {name: _reference_obs(f) for name, f in
        {"scripted": scripted_team, "rusher": rusher_team, "wall": wall_team, "passer": passer_team}.items()}

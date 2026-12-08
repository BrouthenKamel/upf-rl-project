"""Batched team policies on the GPU: obs (N, n, D) of one team's players (team frame, player order) -> actions (N, n, 5).

`scripted_team` reproduces gameai.scripted_team.make_scripted_team; `tactical_team` is a second held-out evaluator;
the other styles are training-only opponents, each built to punish one habit (presser: dribbling into players, bus: long
shots, possession: ball-chasing).
"""
import math

import torch

from env.environment import PLAYER_FEATURES

HALF_PI = math.pi / 2


def _const(ref, *v):
    """A constant on ref's device built by fill kernels (no host copy, so bots can be captured in CUDA graphs)."""
    t = [ref.new_full((), float(x)) for x in v]
    return t[0] if len(t) == 1 else torch.stack(t)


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
        n, size = bm.n, _const(obs, bm.L, bm.W)
        self.size, self.n, self.f0 = size, n, int(n > 1)
        self.pos = (obs[:, 0, : n * PLAYER_FEATURES].reshape(-1, n, PLAYER_FEATURES)[..., :2] + 1) / 2 * size
        o = bm.P * PLAYER_FEATURES
        self.opp = (obs[:, 0, n * PLAYER_FEATURES : o].reshape(-1, n, PLAYER_FEATURES)[..., :2] + 1) / 2 * size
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
        goal = _const(obs, bm.L, bm.W / 2)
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
        goal = _const(obs, bm.L, bm.W / 2)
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


def _seg_gap(a, b, p):
    """(N, m) clearance of segments a -> b (N, m, 2) from the nearest point of p (N, k, 2)."""
    ab, ap = (b - a)[:, :, None], p[:, None] - a[:, :, None]
    t = ((ap * ab).sum(-1) / ab.pow(2).sum(-1).clamp(min=1e-6)).clamp(0, 1)
    return (ap - t[..., None] * ab).norm(dim=-1).min(-1).values


def _power_for(bm, dist, pace=1.4):
    """Kick power that rolls the ball pace * dist before it stops (friction and the kick-scale rule known)."""
    f = bm.phys.ball_friction_factor ** (bm.dt / 0.1)
    reach = bm.phys.player_max_kick_impulse * bm.rules["kick_scale"] * bm.dt / (1 - f)
    return (pace * dist / reach).clamp(0.25, 1.0)


def _on_ball(bm, obs, v, chaser, aim_to, power, off_target, speed=1.0):
    """The chaser (N, n) gets behind the ball and kicks it toward aim_to (N, 1, 2) with power (N, 1); the others move
    to off_target (N, n, 2) facing the ball. Slot 0 keeps goal."""
    aim = _unit(aim_to - v.ball)
    target = torch.where(chaser[..., None], _approach(v.pos, v.ball, aim), off_target)
    face = torch.where(chaser[..., None], aim, v.ball - v.pos)
    move, turn, err = _drive(bm, obs, _rot(obs, target - v.pos), _rot(obs, face), speed)
    kick = torch.where(_can_kick(obs) & (err.abs() < HALF_PI) & chaser, power.expand_as(chaser), -1.0)
    angle = torch.where(chaser, (err / HALF_PI).clamp(-1, 1), 0.0)
    return _with_keeper(bm, obs, speed, _act(move, turn, kick, angle))


def _choose(bm, v, chaser, shoot_range, min_gap=2.5, advance=0.3):
    """Carrier decision: shoot at the open side of the goal inside shoot_range, else pass to the most open teammate
    (lane clearance + advance * gain toward goal) if its lane is clear, else dribble at goal. -> aim (N, 1, 2), power (N, 1)."""
    N, dev = len(v.pos), v.pos.device
    goal = _const(v.pos, bm.L, bm.W / 2)
    keeper_y = v.opp[:, :1, 1]
    post = (bm.W / 2 + torch.where(keeper_y > bm.W / 2, -0.35, 0.35) * bm.goal_width)
    shot = _xy(_const(v.pos, bm.L), post)
    gap = _seg_gap(v.ball.expand_as(v.pos), v.pos, v.opp)  # (N, n)
    gain = v.pos[..., 0] - v.ball[..., 0]
    mate_ok = (v.field >= 0) & ~chaser & (gap > min_gap) & (gain > -10.0)
    score = torch.where(mate_ok, gap + advance * gain, -1e9)
    best = score.argmax(1)
    mate = v.pos[torch.arange(N, device=dev), best][:, None]
    passing = score.max(1, keepdim=True).values > -1e9
    shooting = (goal - v.ball).norm(dim=-1) < shoot_range * bm.L
    aim = torch.where(shooting[..., None], shot, torch.where(passing[..., None], mate, goal.expand_as(v.ball)))
    dist = (aim - v.ball).norm(dim=-1)
    power = torch.where(shooting, _power_for(bm, dist, 2.5), torch.where(passing, _power_for(bm, dist), 0.35))
    return aim, power


def _decide(bm, v, carrier, shoot_range, min_gap, advance, pressure, cross_x=None):
    """Carrier decision under the control rule. -> aim (N, 1, 2), power (N, 1), release (N, 1): shoot inside
    shoot_range; pass to the best open teammate when an opponent is within `pressure` m (or, with cross_x, once past
    cross_x: a cross to the teammate furthest forward); otherwise keep the ball."""
    aim, power = _choose(bm, v, carrier, shoot_range, min_gap, advance)
    goal = _const(v.pos, bm.L, bm.W / 2)
    shooting = (goal - v.ball).norm(dim=-1) < shoot_range * bm.L
    passing = (aim - goal).norm(dim=-1) > 1e-3
    pressed = (v.opp - v.ball).norm(dim=-1).min(1, keepdim=True).values < pressure
    release = shooting | (passing & pressed)
    if cross_x is not None:
        deep = v.ball[..., 0] > cross_x * bm.L
        fwd = torch.where((v.field >= 0) & ~carrier, v.pos[..., 0], -1e9).argmax(1)
        target = v.pos[torch.arange(len(v.pos), device=v.pos.device), fwd][:, None]
        cross = deep & ~shooting
        aim = torch.where(cross[..., None], target, aim)
        power = torch.where(cross, _power_for(bm, (target - v.ball).norm(dim=-1), 1.2), power)
        release = release | cross
    return aim, power, release


def _held(bm, obs):
    """(N, n) the player has the ball at its feet: close and straight ahead (the control rule's carry spot)."""
    return (obs[..., -11] * bm.diag < 1.7) & (obs[..., -13] > 0.9)


def _style(bm, shoot_range=0.3, pressure=4.0, min_gap=2.0, advance=0.3, ahead=0.1, press=1, shape="mid",
           outlet=False, cross_x=None, carry_to=None):
    """A control-aware team: the carrier keeps the ball until _decide releases it, runs at goal (or at carry_to(v));
    the others support it; without the ball the `press` nearest players close the ball down and tackle, the rest
    hold `shape`: "mark" (goal-side of an opponent), "low" (a line at the box edge) or "mid" (a compact block between
    ball and goal). outlet: the most advanced player stays high as a target for long balls."""
    def policy(obs):
        v = _View(bm, obs)
        N, dev = len(obs), obs.device
        held = _held(bm, obs) & (v.field >= 0)
        ours = held.any(1, keepdim=True)
        theirs = ~ours & ((v.opp - v.ball).norm(dim=-1).min(1, keepdim=True).values < 2.0)
        d = torch.where(v.field >= 0, (v.pos - v.ball).norm(dim=-1), math.inf)
        rank = d.argsort(1).argsort(1)
        chase = (v.field >= 0) & ~ours & (rank < torch.where(theirs, press, 1))
        carrier = held & (rank == 0)

        aim, power, release = _decide(bm, v, carrier, shoot_range, min_gap, advance, pressure, cross_x)
        goal = _const(v.pos, bm.L, bm.W / 2)
        run = carry_to(v) if carry_to else goal.expand_as(v.ball)
        own = _const(v.pos, 0.0, bm.W / 2)
        if shape == "mark":
            hold = v.opp[:, torch.arange(bm.n, device=dev).clamp(min=1)] + 1.5 * _unit(own - v.opp[:, torch.arange(bm.n, device=dev).clamp(min=1)])
        elif shape == "low":
            y = bm.W / 2 + 0.35 * (v.ball[..., 1] - bm.W / 2) + (v.field - (v.nf - 1) / 2) * (bm.goal_width + 4) / max(v.nf, 1)
            hold = _xy(_const(v.pos, bm.box_depth + 1.0), y.clamp(2.0, bm.W - 2.0))
        else:
            x = (v.ball[..., 0] - 0.2 * bm.L).clamp(0.15 * bm.L, 0.5 * bm.L)
            y = v.ball[..., 1] * 0.5 + bm.W / 4 + (v.field - (v.nf - 1) / 2) * 0.18 * bm.W
            hold = _xy(x, y.clamp(2.0, bm.W - 2.0))
        support = _support(bm, v, ahead)
        if outlet:
            high = v.field == v.nf - 1
            support = torch.where(high[..., None], _xy(_const(v.pos, 0.65 * bm.L), v.ball[..., 1].clamp(0.3 * bm.W, 0.7 * bm.W)), support)
            hold = torch.where(high[..., None], support, hold)
        off = torch.where(ours[..., None], support, hold)

        aim_c = torch.where(release[..., None], aim, run)
        play = chase & ~theirs  # a loose ball; one in reach that cannot be trapped (a set piece, or too fast) is played on
        aim_l, power_l = _choose(bm, v, play, shoot_range, min_gap, advance)
        to_l = _unit(aim_l - v.ball)
        target = torch.where(carrier[..., None], v.ball + 3.0 * _unit(aim_c - v.ball),
                             torch.where(play[..., None], _approach(v.pos, v.ball, to_l), torch.where(chase[..., None], v.ball, off)))
        face = torch.where(carrier[..., None], aim_c - v.ball, torch.where(play[..., None], to_l, v.ball - v.pos))
        move, turn, err = _drive(bm, obs, _rot(obs, target - v.pos), _rot(obs, face))
        kick = torch.where(carrier & release & (err.abs() < 0.35), power.expand_as(carrier),
                           torch.where(chase & theirs & _can_kick(obs), 1.0,
                                       torch.where(play & _can_kick(obs) & (err.abs() < HALF_PI), power_l.expand_as(play), -1.0)))
        angle = torch.where(carrier | play, (err / HALF_PI).clamp(-1, 1), 0.0)
        return _with_keeper(bm, obs, 1.0, _act(move, turn, kick, angle))
    return policy


def tiki_team(bm):
    """Possession: patient short passing as soon as anyone closes in, support close to the ball, shots from close."""
    return _style(bm, shoot_range=0.22, pressure=5.0, min_gap=1.5, advance=0.15, ahead=0.04, press=1, shape="mid")


def press_team(bm):
    """High press: two players hunt the ball and the rest mark; once it is won, quick forward passes and early shots."""
    return _style(bm, shoot_range=0.35, pressure=3.0, min_gap=2.5, advance=0.8, ahead=0.15, press=2, shape="mark")


def block_team(bm):
    """Low block and counter: a line at the box edge, one striker left high; won balls go long to the striker."""
    return _style(bm, shoot_range=0.3, pressure=6.0, min_gap=2.0, advance=1.5, ahead=0.2, press=1, shape="low", outlet=True)


def wing_team(bm):
    """Wing play: the carrier runs down the nearer flank and crosses to the furthest-forward teammate in the box."""
    def flank(v):
        side = torch.where(v.ball[..., 1] > bm.W / 2, bm.W - 4.0, 4.0)
        return _xy((v.ball[..., 0] + 10.0).clamp(max=0.85 * bm.L), side)
    return _style(bm, shoot_range=0.25, pressure=2.5, min_gap=2.0, advance=0.6, ahead=0.18, press=1, shape="mid",
                  cross_x=0.72, carry_to=flank)


def _support(bm, v, ahead=0.12, push=4.0):
    """Off-ball spots: lanes across the width, ahead of the ball, nudged away from the nearest opponent."""
    x = (v.ball[..., 0] + ahead * bm.L + torch.where(v.field % 2 == 0, 0.08, -0.08) * bm.L).clamp(0.15 * bm.L, 0.85 * bm.L)
    spot = _xy(x, bm.W * (v.field + 1) / (v.nf + 1))
    away = spot[:, :, None] - v.opp[:, None]
    d = away.norm(dim=-1)
    near = torch.gather(away, 2, d.argmin(-1)[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
    nudge = _unit(near) * (push - d.min(-1).values).clamp(min=0)[..., None]
    return torch.minimum((spot + nudge).clamp(min=2.0), v.size - 2.0)


def _ours(v):
    """(N, 1) whether one of ours is closer to the ball than any opponent."""
    return (v.pos - v.ball).norm(dim=-1).min(1, keepdim=True).values < (v.opp - v.ball).norm(dim=-1).min(1, keepdim=True).values


def presser_team(bm, gap=1.5):
    """Man-marking: the chaser presses the ball, each other field player sits goal-side of one opponent (greedy unique
    assignment); on the ball it passes to the most open teammate."""
    def policy(obs):
        v = _View(bm, obs)
        chaser = v.is_chaser & (v.field >= 0)
        own = _const(v.pos, 0.0, bm.W / 2)
        free = torch.ones(v.opp.shape[:2], dtype=torch.bool, device=obs.device)
        free[:, 0] = bm.n == 1  # leave their keeper alone
        free = free & ((v.opp - v.ball).norm(dim=-1) > 1.0)  # the chaser takes the ball carrier
        mark = v.pos.clone()
        for i in range(v.f0, bm.n):
            d = torch.where(free, (v.opp - v.pos[:, i : i + 1]).norm(dim=-1), math.inf)
            k = d.argmin(1)
            o = v.opp[torch.arange(len(obs), device=obs.device), k]
            mark[:, i] = o + gap * _unit(own - o)
            free = free & ~(~chaser[:, i : i + 1] & (torch.arange(bm.n, device=obs.device) == k[:, None]))
        aim, power = _choose(bm, v, chaser, 0.3)
        off = torch.where(_ours(v)[..., None], _support(bm, v), mark)
        return _on_ball(bm, obs, v, chaser, aim, power, off)
    return policy


def bus_team(bm, engage=8.0):
    """Low block: field players hold a line at the edge of the own box across the goal, shifting with the ball; one
    steps out only for a ball close to the line or inside the box, and clears it wide and long."""
    def policy(obs):
        v = _View(bm, obs)
        line = bm.box_depth + 1.0
        y = bm.W / 2 + 0.35 * (v.ball[..., 1] - bm.W / 2) + (v.field - (v.nf - 1) / 2) * (bm.goal_width + 4) / max(v.nf, 1)
        hold = _xy(_const(v.pos, line), y.clamp(2.0, bm.W - 2.0))
        near = (v.pos - v.ball).norm(dim=-1)
        chaser = v.is_chaser & (v.field >= 0) & ((near < engage) | (v.ball[..., 0] < line)).expand_as(v.is_chaser)
        wide = _xy(v.ball[..., 0] + 0.4 * bm.L, torch.where(v.ball[..., 1] > bm.W / 2, bm.W - 3.0, 3.0))
        return _on_ball(bm, obs, v, chaser, wide, v.ball.new_ones(len(obs), 1), hold)
    return policy


def possession_team(bm):
    """Keeps the ball: short passes to the most open teammate, support runs into space, shots only from close range."""
    def policy(obs):
        v = _View(bm, obs)
        chaser = v.is_chaser & (v.field >= 0)
        aim, power = _choose(bm, v, chaser, 0.25, min_gap=2.0, advance=0.15)
        return _on_ball(bm, obs, v, chaser, aim, power, _support(bm, v, ahead=0.05))
    return policy


def tactical_team(bm):
    """Held-out evaluator with roles: keeper, one defender holding depth between ball and goal (it only engages in the
    own half), attackers who make runs into space ahead of the ball, pass to a more open teammate further forward and
    shoot at the open side of the goal inside 0.3 L."""
    def policy(obs):
        v = _View(bm, obs)
        defender = (v.field == 0) & (v.nf > 1)
        d = torch.where((v.field >= 0) & ~(defender & (v.ball[..., 0] > 0.45 * bm.L)), (v.pos - v.ball).norm(dim=-1), math.inf)
        chaser = torch.arange(bm.n, device=obs.device) == d.argmin(1, keepdim=True)
        aim, power = _choose(bm, v, chaser, 0.3, advance=0.5)
        own = _const(v.pos, 0.0, bm.W / 2)
        depth = own + _unit(v.ball - own) * ((v.ball - own).norm(dim=-1, keepdim=True) * 0.45).clamp(0.15 * bm.L, 0.4 * bm.L)
        off = torch.where(defender[..., None], depth, _support(bm, v, ahead=0.15))
        return _on_ball(bm, obs, v, chaser, aim, power, off)
    return policy


TRAIN_BOTS = ("rusher", "wall", "passer", "presser", "bus", "possession", "tiki", "press", "block", "wing",
              "pro_possession", "pro_direct", "pro_counter", "pro_press")  # scripted and tactical are held out


def _reference_obs(factory):
    """Bots read the reference observation layout from the end: drop features appended by rule variants (stamina)."""
    def build(bm, **knobs):
        policy = factory(bm, **knobs)
        return policy if bm.obs_dim == bm.base_obs_dim else (lambda obs: policy(obs[..., : bm.base_obs_dim]))
    return build


BOTS = {name: _reference_obs(f) for name, f in
        {"scripted": scripted_team, "rusher": rusher_team, "wall": wall_team, "passer": passer_team,
         "presser": presser_team, "bus": bus_team, "possession": possession_team, "tactical": tactical_team,
         "tiki": tiki_team, "press": press_team, "block": block_team, "wing": wing_team}.items()}


def _register_strong():
    from gameai import strong_bots  # imports this module's helpers, so registered after they exist
    BOTS.update({"pro_possession": strong_bots.pro_possession_team, "pro_direct": strong_bots.pro_direct_team,
                 "pro_counter": strong_bots.pro_counter_team, "pro_press": strong_bots.pro_press_team})


_register_strong()

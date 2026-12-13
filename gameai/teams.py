"""The scripted teams: one decision core on the GPU, four playing styles (STYLES), written for the standard rules.

Every step each player is an "actor" candidate: the ball carrier (or whoever may touch a loose ball) scores a shot, a pass
to each teammate, a clearance and a dribble in expected-value terms and takes the best. Without the ball a team attacks
(carrier plus spaced, open supporters, one runner behind the line) or defends (one presser, the others mark the most
dangerous opponents goal-side, block the shooting lane and cover the pass lane); the keeper holds the goal-ball line,
comes out for carriers entering the box and distributes. Pure tensor code (CUDA-graph safe); rules are read from match.
"""
import math
from dataclasses import dataclass
from math import gcd

import torch

from env.environment import PLAYER_FEATURES
from gameai.tensor_ops import const, drive, kick_angle, segment_gap, to_body, unit, xy

RUN_UP = 0.95  # fraction of top speed assumed for opponents racing to a point


@dataclass(frozen=True)
class Style:
    shoot: float = 0.2  # chance of scoring needed to shoot
    prog: float = 1.0  # value of ground gained toward the goal (x / L)
    safety: float = 1.0  # cost weight of a lost ball
    switch: float = 0.0  # bonus for passes across the pitch
    fear: float = 0.5  # how much a nearby opponent discourages dribbling
    carry: float = 6.0  # dribble look-ahead (m)
    line: tuple = (0.2, 0.5)  # defenders stay behind x = line[0] L + line[1] ball_x
    press_dist: float = 0.0  # presser stands this far goal-side of the carrier (0: goes for the tackle)
    mark_dist: float = 1.8
    lane_cover: float = 5.0  # danger given to covering the pass lane (-1: off)
    outlet: int = 0  # a player that stays up front while the ball is in our half
    depth: tuple = (-0.1, 0.2)  # attacking depths relative to the ball (fractions of L), back to front
    run_ahead: float = 3.0  # the runner stands this far beyond the last defender
    square: float = 1.5  # pass instead of shooting when a teammate's chance is this much better (0: never)
    near_pass: float = 0.0  # extra value for passing when an opponent is close
    centre: float = 0.2  # value of central positions near the goal
    threat: float = 1.0  # weight of the chance to score from a position in its value


def _cdf(z):
    return 0.5 * (1 + torch.erf(z * 0.7071))


def _seg_dist(a, b, p):
    """Distance of point p (..., 2) from segment a -> b (..., 2)."""
    ab, ap = b - a, p - a
    t = ((ap * ab).sum(-1) / ab.pow(2).sum(-1).clamp(min=1e-6)).clamp(0, 1)
    return (ap - t[..., None] * ab).norm(dim=-1)


class Scene:
    """Team-frame world read from the first player's observation (slots are in team order) and per-player flags."""
    def __init__(self, match, obs):
        P, n, base = match.P, match.n, match.base_obs_dim
        row, size = obs[:, 0], const(obs, match.L, match.W)
        f = row[:, : P * PLAYER_FEATURES].reshape(-1, P, PLAYER_FEATURES)
        pos, vel = (f[..., :2] + 1) / 2 * size, f[..., 2:4] * match.phys.player_max_speed
        self.pos, self.opp, self.vel, self.ovel, self.size = pos[:, :n], pos[:, n:], vel[:, :n], vel[:, n:], size
        o = P * PLAYER_FEATURES
        self.ball, self.bvel = (row[:, o : o + 2] + 1) / 2 * size, row[:, o + 2 : o + 4] * match.phys.ball_max_speed
        self.restart, self.flag, self.can = row[:, base], obs[..., base + 1], obs[..., base - 2] > 0.5


# logistic xG over [log p_in, keeper's distance from the shot line (<= 6 m), shot length / 10 m, blocker distance from
# the line (<= 4 m), nearest opponent (<= 6 m), keeper off its line (<= 10 m), |offset from the centre line| / 10 m],
# fitted to 32k scripted-team shots under an earlier calibration with a stronger keeper (goal rate by distance band
# within 0.01 of the observed one); the rules' xg_shift adapts it to the current finishing
XG_W = (-3.468, 0.189, 1.075, -2.427, 0.5, -0.091, 0.113, -0.68)


def shot_chance(match, S, pts, power=0.85, calibrated=True):
    """Chance of scoring with a shot from pts (N, m, 2) and the point to aim at (N, m, 2): the goal-mouth point where
    kick noise, the keeper and outfield blockers leave the best chance. calibrated: shifted by the rules' xg_shift."""
    ty = match.W / 2 + const(pts, -0.4, -0.2, 0.0, 0.2, 0.4) * match.goal_width
    tgt = xy(const(pts, match.L), ty)  # (5, 2)
    a, b = pts[:, :, None], tgt
    d = (b - a).norm(dim=-1).clamp(min=1.0)
    sig = d * (match.rules["kick_noise"] * power ** match.rules["kick_noise_exp"] + 0.02)
    p_in = _cdf((match.goal_hi - ty) / sig) - _cdf((match.goal_lo - ty) / sig)
    keep = _seg_dist(a, b, S.opp[:, None, None, 0]).clamp(max=6.0)
    blk = _seg_dist(a[..., None, :], b[..., None, :], S.opp[:, None, None, 1:]).amin(-1).clamp(max=4.0)
    near = (S.opp[:, None] - pts[:, :, None]).norm(dim=-1).amin(-1, keepdim=True).clamp(max=6.0)
    off_line = (match.L - S.opp[:, 0, 0]).clamp(max=10.0)[:, None, None]
    wide = (pts[..., 1:2] - match.W / 2).abs() / 10.0
    w = XG_W
    shift = match.rules.get("xg_shift", 0.0) if calibrated else 0.0
    chance = torch.sigmoid(shift + w[0] + w[1] * p_in.clamp(min=1e-4).log() + w[2] * keep + w[3] * d / 10.0 + w[4] * blk
                           + w[5] * near + w[6] * off_line + w[7] * wide)
    best = chance.argmax(-1)
    return chance.max(-1).values, tgt[best]


def _value(match, S, st, pts, with_xg=False):
    """Worth of holding the ball at pts (N, m, 2): ground gained, centrality near goal, and the chance to score."""
    x = pts[..., 0] / match.L
    centre = 1 - (pts[..., 1] - match.W / 2).abs() / (match.W / 2)
    xg = shot_chance(match, S, pts)[0]
    v = st.prog * x + st.centre * centre * x * x + st.threat * xg
    return (v, xg) if with_xg else v


def pass_options(match, S):
    """Pass i -> j for all pairs: success chance (lane, interception race, kick noise), receiving point, power, the
    receiver's room, validity. The power is the lowest that delivers the ball at a speed a receiver can trap."""
    p, N, n = match.phys, len(S.pos), match.n
    f = p.ball_friction_factor ** (match.dt / 0.1)
    drag, top = (1 - f) / match.dt, p.player_max_kick_impulse * match.rules["kick_scale"]
    a = S.pos[:, :, None]
    lead = S.pos[:, None] + S.vel[:, None] * (0.04 * (S.pos[:, None] - a).norm(dim=-1))[..., None]
    e = torch.minimum(lead.clamp(min=2.0), S.size - 2.0)
    ab = e - a
    D = ab.norm(dim=-1).clamp(min=0.5)
    v0 = (8.0 + drag * D).clamp(max=top)
    s = const(S.pos, 0.2, 0.4, 0.6, 0.8, 1.0)
    x = s * D[..., None]
    tb = x / (0.5 * (v0[..., None] + (v0[..., None] - drag * x).clamp(min=2.0)))
    t_rec = (e - S.pos[:, None]).norm(dim=-1) / p.player_max_speed
    tb = torch.cat([tb[..., :-1], torch.maximum(tb[..., -1:], t_rec[..., None])], -1)
    pts = a[:, :, :, None] + s[:, None] * ab[..., None, :]
    gap = (S.opp[:, None, None, None] - pts[..., None, :]).norm(dim=-1)
    margin = ((gap - 1.2).clamp(min=0) / (RUN_UP * p.player_max_speed) + 0.1 - tb[..., None]).amin((-2, -1))
    power = v0 / top
    sig = D * (match.rules["kick_noise"] * power ** match.rules["kick_noise_exp"] + 0.02)
    chance = torch.sigmoid((margin - 0.3) * 4.0) * torch.erf(2.0 / (1.414 * sig))
    room = (S.opp[:, None, None] - e[..., None, :]).norm(dim=-1).amin(-1)
    idx = torch.arange(n, device=S.pos.device)
    valid = (idx[None, :] != idx[:, None]) & (idx[None, :] >= 1) & (D >= 3.0)
    return chance, e, power, room, valid


def _decide(match, S, st, can_dribble):
    """Each player's best way to part with or keep the ball. -> release (N, n), aim (N, n, 2), power (N, n), run (N, n, 2)
    where the player dribbles if it does not release, sure (N, n): the chance the chosen pass arrives (0 otherwise)."""
    N, n, dev = len(S.pos), match.n, S.pos.device
    pos, W, L = S.pos, match.W, match.L
    inf = torch.finfo(pos.dtype).max
    near = (S.opp[:, None] - pos[:, :, None]).norm(dim=-1).amin(-1)
    loss = st.safety * (0.15 + 0.35 * (1 - pos[..., 0] / L))
    xg, shot_aim = shot_chance(match, S, pos)

    chance, e, power, room, valid = pass_options(match, S)
    v_e, xg_e = (t.reshape(N, n, n) for t in _value(match, S, st, e.reshape(N, -1, 2), with_xg=True))
    cross = (e[..., 1] - pos[..., None, 1]).abs() / W
    s_pass = chance * (v_e + 0.25 * room.clamp(max=8.0) / 8.0 + st.switch * cross) - (1 - chance) * loss[..., None]
    s_pass = s_pass + st.near_pass * torch.sigmoid((4.0 - near) * 1.5)[..., None] * chance
    s_pass = torch.where(valid, s_pass, -inf)

    top = match.phys.player_max_kick_impulse * match.rules["kick_scale"]
    drag = (1 - match.phys.ball_friction_factor ** (match.dt / 0.1)) / match.dt
    c_aim = xy((pos[..., 0] + 22.0).clamp(max=L - 8.0), torch.where(pos[..., 1] > W / 2, W - 6.0, 6.0))
    c_pow = ((5.0 + drag * (c_aim - pos).norm(dim=-1)) / top).clamp(max=1.0)
    s_clear = 0.5 * _value(match, S, st, c_aim) - 0.5 * loss - 0.1

    heading = torch.atan2(W / 2 - pos[..., 1], L - pos[..., 0])
    offs = const(pos, *[math.radians(d) for d in (-100, -60, -30, 0, 30, 60, 100)])
    ang = heading[..., None] + offs
    end = pos[:, :, None] + st.carry * torch.stack([ang.cos(), ang.sin()], -1)
    end = torch.minimum(end.clamp(min=2.0), S.size - 2.0)
    pred = S.opp + 0.5 * S.ovel
    start = pos[:, :, None].expand_as(end)
    free = segment_gap(start.reshape(N, -1, 2), end.reshape(N, -1, 2), pred).reshape(N, n, -1)
    close = (pred[:, None, None] - end[..., None, :]).norm(dim=-1).amin(-1)
    s_end = (_value(match, S, st, end.reshape(N, -1, 2)).reshape(N, n, -1) + 0.3 * free.clamp(max=5.0) / 5.0
             - 0.5 * torch.sigmoid((3.5 - close) * 1.2) - 0.03 * offs.abs())
    best_end = s_end.argmax(-1)
    run = torch.gather(end, 2, best_end[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
    s_drib = s_end.max(-1).values - st.fear * torch.sigmoid((3.5 - near) * 1.5)
    s_drib = torch.where(can_dribble, s_drib, -inf)

    options = torch.cat([s_pass, s_clear[..., None], s_drib[..., None]], -1)
    pick = options.argmax(-1)
    aims = torch.cat([e, c_aim[:, :, None], run[:, :, None]], 2)
    powers = torch.cat([power, c_pow[..., None], power[..., :1]], -1)
    aim = torch.gather(aims, 2, pick[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
    pw = torch.gather(powers, 2, pick[..., None])[..., 0]
    release = pick < n + 1
    sure = torch.gather(torch.cat([chance, torch.zeros_like(chance[..., :2])], -1), 2, pick[..., None])[..., 0]

    best_pass = (chance * xg_e).masked_fill(~valid, 0.0).amax(-1)  # a teammate's chance beats ours: square it
    thr = st.shoot * (1 - 0.4 * torch.sigmoid((4.0 - near) * 1.5))
    shoot = (xg >= thr) & ~(xg * st.square < best_pass * (st.square > 0))
    return release | shoot, torch.where(shoot[..., None], shot_aim, aim), torch.where(shoot, 0.85, pw), run, sure


def arrival(match, S, pos):
    """Time for players at pos (N, k, 2) to reach the ball where it will be, and that point."""
    vmax = match.phys.player_max_speed
    tau = ((S.ball[:, None] - pos).norm(dim=-1) / vmax).clamp(max=1.5)
    pred = S.ball[:, None] + S.bvel[:, None] * (tau * (1 - 0.25 * tau))[..., None]
    return (pred - pos).norm(dim=-1) / vmax + 0.1, pred


def _lanes(nf):
    m = next(k for k in range((nf + 1) // 2, nf + 2) if gcd(k, nf) == 1)
    return [(f * m) % nf for f in range(nf)]


def _support_spots(match, S, st, actor_pos, runner):
    """Where each player wants to be when we attack: its lane and depth, nudged within 5 m to the spot that is open,
    has a free pass lane from the ball, is valuable, apart from teammates and near its current place."""
    N, n, dev = len(S.pos), match.n, S.pos.device
    nf, L, W = n - 1, match.L, match.W
    fi = torch.arange(n, device=dev) - 1
    lanes = const(S.pos, *_lanes(nf))[fi.clamp(min=0)] if nf > 1 else torch.zeros(n, device=dev)
    lo, hi = st.depth
    off = lo + (hi - lo) * fi.clamp(min=0) / max(nf - 1, 1)
    ax = S.ball[:, None, 0] + off * L
    last = S.opp[:, 1:, 0].amax(1, keepdim=True)
    ax = torch.where(runner, torch.maximum(ax, last + st.run_ahead), ax).clamp(0.12 * L, L - 5.0)
    ay = ((lanes + 0.5) / nf * W + 0.25 * (S.ball[:, None, 1] - W / 2)).clamp(3.0, W - 3.0)
    step = const(S.pos, -5.0, 0.0, 5.0)
    grid = xy(step[:, None], step[None, :]).reshape(-1, 2)
    cand = torch.minimum(xy(ax, ay)[:, :, None] + grid, S.size - 2.0).clamp(min=2.0)  # (N, n, K, 2)
    K = cand.shape[2]
    pred = S.opp + 0.5 * S.ovel
    room = (pred[:, None, None] - cand[..., None, :]).norm(dim=-1).amin(-1).clamp(max=8.0) / 8.0
    ball = S.ball[:, None, None].expand_as(cand)
    lane = segment_gap(ball.reshape(N, -1, 2), cand.reshape(N, -1, 2), pred).reshape(N, n, K).clamp(max=5.0) / 5.0
    val = _value(match, S, st, cand.reshape(N, -1, 2)).reshape(N, n, K)
    mates = (cand[:, :, :, None] - S.pos[:, None, None]).norm(dim=-1)
    mates = mates.masked_fill(torch.eye(n, dtype=torch.bool, device=dev)[None, :, None], 1e3)
    apart = (mates.amin(-1) / 5.0).clamp(max=1.0)
    dist = (cand - S.pos[:, :, None]).norm(dim=-1)
    carry = (ball - cand).norm(dim=-1)
    score = room + lane + val + 0.5 * apart - 0.02 * dist - 0.4 * ((carry - 12.0).abs() / 12.0).clamp(max=1.0)
    best = score.argmax(-1)
    return torch.gather(cand, 2, best[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]


def _defend_spots(match, S, st, free, theirs_has):
    """Targets for the players in `free` (N, n) when defending: greedy assignment of the nearest free player to the
    most dangerous threat: the shooting lane block, the pass-lane cover and goal-side marks of opponents."""
    N, n, L, W = len(S.pos), match.n, match.L, match.W
    own = const(S.pos, 0.0, W / 2)
    q = S.opp + 0.8 * S.ovel  # runners are marked where they are heading
    d_ball = (S.opp - S.ball[:, None]).norm(dim=-1)
    danger = (1 - q[..., 0] / L) + 0.3 * (1 - (q[..., 1] - W / 2).abs() / (W / 2)) + 0.4 * (1 - d_ball / L)
    danger = danger.masked_fill(torch.arange(n, device=S.pos.device) == 0, -1e3)
    carrier = d_ball.argmin(1)
    danger = torch.where(theirs_has[:, None] & (torch.arange(n, device=S.pos.device) == carrier[:, None]), -1e3, danger)
    toward = unit(0.7 * unit(own - q) + 0.3 * unit(S.ball[:, None] - q))
    cap = (st.line[0] * L + st.line[1] * S.ball[:, 0])[:, None]
    mark = q + st.mark_dist * toward
    mark = xy(torch.minimum(mark[..., 0], cap).clamp(min=3.0), mark[..., 1].clamp(2.0, W - 2.0))

    to_goal = own - S.ball
    gd = to_goal.norm(dim=-1, keepdim=True)
    block = S.ball + 0.6 * S.bvel + unit(to_goal) * (0.35 * gd).clamp(3.0, 7.0)
    block_on = theirs_has & (gd[:, 0] < 0.45 * L)
    best = danger.argmax(1)
    top = torch.gather(q, 1, best[:, None, None].expand(-1, 1, 2))[:, 0]
    lane = S.ball + 0.45 * (top - S.ball)
    lane_on = (st.lane_cover > 0) & (danger.amax(1) > -1e2)
    spots = torch.cat([mark, block[:, None], lane[:, None]], 1)
    rank = torch.cat([danger, torch.where(block_on, 10.0, -1e3)[:, None], torch.where(lane_on, st.lane_cover, -1e3)[:, None]], 1)
    order = rank.argsort(1, descending=True)
    out, free = S.pos.clone(), free.clone()
    for r in range(n - 1):
        t = torch.gather(spots, 1, order[:, r, None, None].expand(-1, 1, 2))
        d = (S.pos - t).norm(dim=-1).masked_fill(~free, math.inf)
        j = d.argmin(1)
        hit = (torch.arange(n, device=S.pos.device) == j[:, None]) & free.any(1, keepdim=True)
        out = torch.where(hit[..., None], t, out)
        free = free & ~hit
    return out


def _keeper_spot(match, S, theirs_has):
    """Goal-ball line, further out the further the ball is; at the ball for a carrier or loose ball in our box."""
    own = const(S.pos, 0.0, match.W / 2)
    to_ball = S.ball - own
    d = to_ball.norm(dim=-1, keepdim=True)
    guard = own + unit(to_ball) * (0.4 * d - 1.0).clamp(1.2, 8.0)
    in_box = (S.ball[:, 0] < match.box_depth + 1.0) & ((S.ball[:, 1] - match.W / 2).abs() < match.box_half)
    mine = (S.ball - S.pos[:, 0]).norm(dim=-1)
    t_opp = ((S.opp - S.ball[:, None]).norm(dim=-1) / match.phys.player_max_speed).amin(1)
    claim = in_box & (mine / (match.phys.player_max_speed * match.keeper_speed) < t_opp + 0.3)
    if match.keeper_claim > 0:  # a keeper that can smother a carried ball rushes a carrier entering its box
        claim = claim | (in_box & theirs_has)
    return torch.where(claim[:, None], S.ball, guard)


def _team(match, st):
    assert match.n > 1 and match.rules["control"] and match.rules["out_of_bounds"], "scripted teams play 2+ a side with ball control and set pieces"
    n = match.n

    def policy(obs):
        S, dev = Scene(match, obs), obs.device
        N = len(obs)
        idx = torch.arange(n, device=dev)
        field = idx >= 1
        top = S.flag.amax(1)
        ours_has, theirs_has = top > 0.7, top < -0.7
        loose = ~(ours_has | theirs_has)
        carrier = S.flag > 0.7

        t_us, pred_us = arrival(match, S, S.pos)
        t_us = t_us.masked_fill(~field, math.inf)
        t_them = arrival(match, S, S.opp)[0].amin(1)
        attack = ours_has | (loose & ((t_us.amin(1) < t_them + 0.2) | (S.restart > 0)) & (S.restart >= 0))
        outlet = (idx == n - 1) & (st.outlet > 0) & ~attack[:, None] & (S.ball[:, None, 0] < 0.55 * match.L) & (n > 2)
        chaser = (idx == t_us.masked_fill(outlet, math.inf).argmin(1, keepdim=True)) & field

        rel = (S.bvel[:, None] - S.vel).norm(dim=-1)
        in_box = (S.pos[..., 0] < match.box_depth) & ((S.pos[..., 1] - match.W / 2).abs() < match.box_half)
        fast = (rel > match.rules["trap_speed"] - 1.0) & ~(~field & in_box)
        touch = S.can & loose[:, None] & ((S.restart[:, None] > 0) | fast)
        actor = carrier | touch
        release, aim, power, run, sure = _decide(match, S, st, carrier & field)
        if match.rules["keeper_hands"]:  # the ball in our keeper's hands: walk it to a safe pass, release at the box edge
            hands = carrier & ~field & in_box
            edge = (S.pos[..., 0] > match.box_depth - 5.0) | ((S.pos[..., 1] - match.W / 2).abs() > match.box_half - 3.0)
            hold = hands & (sure < 0.7) & ~edge
            release = release & ~hold
            near_opp = torch.gather(S.opp, 1, (S.opp[:, None] - S.pos[:, :, None]).norm(dim=-1).argmin(-1)[..., None].expand(-1, -1, 2))
            walk = S.pos + 3.0 * unit(aim - S.pos) + 2.0 * unit(S.pos - near_opp) + const(S.pos, 4.0, 0.0)  # always toward the edge
            lo, hi = const(S.pos, 1.0, match.W / 2 - match.box_half + 1.0), const(S.pos, match.box_depth - 1.0, match.W / 2 + match.box_half - 1.0)
            run = torch.where(hold[..., None], torch.maximum(torch.minimum(walk, hi), lo), run)

        spots = _support_spots(match, S, st, S.ball, (idx == n - 1) & (n > 2))
        free_def = field & ~chaser & ~outlet & ~attack[:, None]
        marks = _defend_spots(match, S, st, free_def, theirs_has)
        up = xy(const(S.pos, 0.6 * match.L), (match.W - S.ball[:, None, 1]).clamp(0.2 * match.W, 0.8 * match.W).expand(N, n))
        d_ball = (S.opp - S.ball[:, None]).norm(dim=-1).amin(1)
        carry_pt = S.ball[:, None] + 0.9 * S.bvel[:, None]  # meet a carrier ahead instead of trailing it
        press = carry_pt + st.press_dist * unit(const(S.pos, 0.0, match.W / 2) - carry_pt)
        press = torch.where(theirs_has[:, None, None], press, pred_us)

        target = torch.where(attack[:, None, None], spots, marks)
        target = torch.where(outlet[..., None], up, target)
        target = torch.where((chaser & ~ours_has[:, None])[..., None], torch.where(attack[:, None, None], pred_us, press), target)
        target = torch.where((carrier & field)[..., None], torch.where(release[..., None], S.pos, run), target)
        target = torch.where((carrier & ~field)[..., None], S.pos, target)
        target = torch.where(touch[..., None], pred_us, target)
        keeper_t = _keeper_spot(match, S, theirs_has)
        target = torch.where(~field[..., None], keeper_t[:, None], target)
        if match.rules["keeper_hands"]:
            target = torch.where(hold[..., None], run, target)

        to_t = target - S.pos
        face = torch.where(carrier[..., None] & ~release[..., None], run - S.pos,
                           torch.where(actor[..., None], aim - S.ball[:, None],
                                       torch.where((to_t.norm(dim=-1) > 2.5)[..., None], to_t, S.ball[:, None] - S.pos)))
        move, turn, _ = drive(match, obs, to_body(obs, to_t), to_body(obs, face))
        kb = to_body(obs, aim - S.ball[:, None])
        ang = torch.atan2(kb[..., 1], kb[..., 0])
        go = actor & release & S.can & (ang.abs() < 1.45)
        tackle = S.can & theirs_has[:, None]
        kick = torch.where(go, power, torch.where(tackle, 0.3, -1.0))
        kangle = torch.where(go, kick_angle(kb), kick_angle(to_body(obs, S.ball[:, None] - S.pos)))
        return torch.cat([move, turn[..., None], kick[..., None], kangle[..., None]], -1)
    return policy


STYLES = {
    "possession": Style(shoot=0.06, prog=0.6, safety=1.6, switch=0.15, fear=0.8, line=(0.25, 0.45), press_dist=1.0,
                        depth=(-0.12, 0.15), square=1.5, near_pass=0.3),
    "direct": Style(shoot=0.025, prog=1.8, safety=0.7, fear=0.4, line=(0.3, 0.5), press_dist=0.5, outlet=1,
                    depth=(-0.05, 0.3), run_ahead=4.0, square=0.0),
    "counter": Style(shoot=0.03, prog=1.5, safety=1.0, fear=0.5, line=(0.08, 0.3), press_dist=3.0, mark_dist=1.5,
                     outlet=1, depth=(-0.1, 0.25), square=0.0),
    "press": Style(shoot=0.03, prog=1.4, safety=0.8, fear=0.4, line=(0.35, 0.6), press_dist=0.0, lane_cover=8.0,
                   depth=(-0.05, 0.25), square=0.0),
}
SCRIPTED_TEAMS = tuple(STYLES)


def make_team(match, style: str, **knobs):
    """The scripted team `style` (a key of STYLES, knobs overriding its Style fields) playing on match."""
    return _team(match, Style(**{**STYLES[style].__dict__, **knobs}))


def team_factory(style: str, **knobs):
    """make_team waiting for its match: play_games and the trainer build it on the match they run."""
    def factory(match):
        return make_team(match, style, **knobs)
    factory.needs_match = True
    return factory

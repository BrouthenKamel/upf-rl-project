"""Football drills: randomized start states for BatchedMatch (team 0 attacks +x; half the samples are mirrored so team 1
attacks). Each generator returns pos (N,P,2), ori (N,P), ball (N,2), ball_vel (N,2); slot 0 of a team is its keeper.
make_bank stacks them into the tensors BatchedMatch.enable_drills replays at restarts."""
import math

import torch

# name -> drill time cap (s)
TASKS = {"shot_1v1": 6.0, "counter_2v1": 10.0, "final_third": 8.0, "keeper_shot": 3.0, "build_up": 12.0, "pass_2v1": 8.0}


def _u(N, a, b, g, dev):
    return a + (b - a) * torch.rand(N, generator=g, device=dev)


class _Layout:
    def __init__(self, match, N, g):
        self.match, self.N, self.g, self.dev, self.n = match, N, g, match.dev, match.n
        self.L, self.W = match.L, match.W
        self.pos = torch.zeros(N, match.P, 2, device=self.dev)
        self.ori = torch.zeros(N, match.P, device=self.dev)
        self.u = lambda a, b: _u(N, a, b, g, self.dev)
        n = self.n
        # attacking keeper at home, defending keeper on its line; outfielders filled in by the scenario
        self.put(0, self.u(0.04, 0.1) * self.L, self.W / 2 + self.u(-4, 4))
        self.put(n, self.L - self.u(1.0, 3.5), self.W / 2 + self.u(-3, 3), math.pi)

    def put(self, i, x, y, ori=0.0):
        self.pos[:, i, 0], self.pos[:, i, 1] = x, y
        self.ori[:, i] = ori if torch.is_tensor(ori) else torch.full((self.N,), ori, device=self.dev)

    def rest(self, team, slots, x0, x1, y0=None, y1=None):
        for i in slots:
            j = i + team * self.n
            self.put(j, self.u(x0, x1) * self.L, self.u(y0 or 0.1, y1 or 0.9) * self.W, 0.0 if team == 0 else math.pi)

    def carrier(self, x, y):
        """Slot 1 of team 0 with the ball 1.3 m in front, facing the goal."""
        face = torch.atan2(self.W / 2 - y, self.L - x)
        self.put(1, x, y, face)
        return torch.stack([x + 1.3 * face.cos(), y + 1.3 * face.sin()], -1)


def shot_1v1(match, N, g):
    s = _Layout(match, N, g)
    ball = s.carrier(s.u(0.6, 0.85) * s.L, s.u(0.2, 0.8) * s.W)
    s.rest(0, range(2, s.n), 0.35, 0.6)
    s.rest(1, range(1, s.n), 0.25, 0.5)  # beaten defenders, behind the play
    return s, ball, torch.zeros(N, 2, device=s.dev)


def counter_2v1(match, N, g):
    s = _Layout(match, N, g)
    x, y = s.u(0.5, 0.65) * s.L, s.u(0.25, 0.75) * s.W
    ball = s.carrier(x, y)
    if s.n > 2:
        side = torch.where(y < s.W / 2, 1.0, -1.0)
        s.put(2, x + s.u(-3, 4), (y + side * s.u(8, 15)).clamp(2, s.W - 2))
    s.put(s.n + 1, x + s.u(7, 14), 0.5 * y + 0.25 * s.W + s.u(-3, 3), math.pi)  # the one defender, goal side
    s.rest(0, range(3, s.n), 0.3, 0.5)
    s.rest(1, range(2, s.n), 0.2, 0.4)
    return s, ball, torch.zeros(N, 2, device=s.dev)


def final_third(match, N, g):
    s = _Layout(match, N, g)
    x, y = s.u(0.62, 0.82) * s.L, s.u(0.15, 0.85) * s.W
    ball = s.carrier(x, y)
    s.rest(0, range(2, s.n), 0.55, 0.9)
    for i in range(1, s.n):  # defenders goal side of the ball
        s.put(s.n + i, x + (s.L - 3 - x) * s.u(0.2, 0.9), s.u(0.25, 0.75) * s.W, math.pi)
    return s, ball, torch.zeros(N, 2, device=s.dev)


def keeper_shot(match, N, g):
    s = _Layout(match, N, g)
    ball = torch.stack([s.u(0.62, 0.85) * s.L, s.u(0.25, 0.75) * s.W], -1)
    aim = torch.stack([torch.full((N,), s.L, device=s.dev), s.u(match.goal_lo - 1, match.goal_hi + 1)], -1)
    d = aim - ball
    vel = d / d.norm(dim=-1, keepdim=True) * s.u(12, 24)[:, None]
    face = torch.atan2(d[:, 1], d[:, 0])
    s.put(1, ball[:, 0] - 1.5 * face.cos(), ball[:, 1] - 1.5 * face.sin(), face)  # the shooter, just struck it
    s.rest(0, range(2, s.n), 0.5, 0.8)
    s.rest(1, range(1, s.n), 0.6, 0.92)
    return s, ball, vel


def build_up(match, N, g):
    s = _Layout(match, N, g)
    x, y = s.u(0.04, 0.12) * s.L, s.u(0.35, 0.65) * s.W
    s.put(0, x, y, 0.0)
    ball = torch.stack([x + 1.3, y], -1)
    s.rest(0, range(1, s.n), 0.15, 0.4, 0.1, 0.9)
    s.rest(1, range(1, s.n), 0.2, 0.45, 0.25, 0.75)  # pressing
    return s, ball, torch.zeros(N, 2, device=s.dev)


def pass_2v1(match, N, g):
    """Only a pass scores: the carrier, 22-28 m out, has a defender square in front blocking the shot and the dribble;
    a free teammate stands 12-16 m from goal, 4-8 m off centre (about 1v1 with the keeper once it receives). Everyone else is behind
    the play, at the far end."""
    s = _Layout(match, N, g)
    x, y = s.L - s.u(22, 28), s.u(0.3, 0.7) * s.W
    ball = s.carrier(x, y)
    face = s.ori[:, 1]
    d = s.u(3, 5)
    s.put(s.n + 1, x + d * face.cos(), y + d * face.sin(), math.pi)  # the defender, goal side
    if s.n > 2:  # 2v2 has no outfield teammate: the drill is then a blocked 1v1
        side = torch.where(y < s.W / 2, 1.0, -1.0)
        s.put(2, s.L - s.u(12, 16), (s.W / 2 + side * s.u(4, 8)).clamp(3, s.W - 3))  # free, inside-left/right of goal
    s.rest(0, range(3, s.n), 0.05, 0.2)
    s.rest(1, range(2, s.n), 0.05, 0.2)
    return s, ball, torch.zeros(N, 2, device=s.dev)


GENERATORS = {"shot_1v1": shot_1v1, "counter_2v1": counter_2v1, "final_third": final_third,
              "keeper_shot": keeper_shot, "build_up": build_up, "pass_2v1": pass_2v1}


def generate(match, name, N, g=None):
    """N samples of drill `name`: (pos, ori, ball, ball_vel, attacking team)."""
    s, ball, vel = GENERATORS[name](match, N, g)
    pos, ori, n = s.pos, s.ori, match.n
    perm = torch.argsort(torch.rand(N, n - 1, generator=g, device=match.dev), 1) + 1  # outfield slots of each team shuffled
    for t in (0, 1):
        idx = torch.cat([torch.zeros(N, 1, dtype=torch.long, device=match.dev), perm], 1) + t * n
        base = t * n + torch.arange(n, device=match.dev)
        pos[:, base], ori[:, base] = pos.gather(1, idx[..., None].expand(-1, -1, 2)), ori.gather(1, idx)
    flip = torch.rand(N, generator=g, device=match.dev) < 0.5  # team 1 attacks: x mirror and team swap
    swap = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(match.dev)
    mpos = pos[:, swap] * torch.tensor([-1.0, 1.0], device=match.dev) + torch.tensor([match.L, 0.0], device=match.dev)
    f2, f1 = flip[:, None, None], flip[:, None]
    pos = torch.where(f2, mpos, pos)
    ori = torch.where(f1, math.pi - ori[:, swap], ori)
    ball = torch.where(f1, ball * torch.tensor([-1.0, 1.0], device=match.dev) + torch.tensor([match.L, 0.0], device=match.dev), ball)
    vel = torch.where(f1, vel * torch.tensor([-1.0, 1.0], device=match.dev), vel)
    r = match.dims.player_radius
    pos = torch.stack([pos[..., 0].clamp(r, match.L - r), pos[..., 1].clamp(r, match.W - r)], -1)
    ball = torch.stack([ball[:, 0].clamp(1, match.L - 1), ball[:, 1].clamp(1, match.W - 1)], -1)
    return pos, torch.remainder(ori + math.pi, 2 * math.pi) - math.pi, ball, vel, flip.long()


def make_bank(match, names, per_task, g=None):
    """Concatenated samples of every task, task-major: entry k belongs to task k // per_task."""
    out = [generate(match, name, per_task, g) for name in names]
    pos, ori, ball, vel, att = (torch.cat(x) for x in zip(*out))
    cap = torch.tensor([TASKS[name] for name in names], device=match.dev).repeat_interleave(per_task)
    return pos, ori, ball, vel, att, cap

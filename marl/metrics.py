"""Streaming football behaviour metrics for one side of B batched games (computed on the device, one update per step).

spread: mean pairwise distance between all our players (m). guard: share of steps with one of ours within 0.15 L of
our goal. role_r2: share of our positional variance explained by player slot (0: interchangeable players).
pass_att / pass_ok: kicked balls that travel >= 5 m before the next touch / those next touched by a teammate.
full_power: share of our kicks at power >= 0.95. possession: share of steps whose last toucher is ours. ball_dist: our
closest player to the ball (m). shots: our kicks whose straight-line ball path enters the opponent goal mouth.
"""
import torch

PASS_MIN = 5.0


class FootballMetrics:
    def __init__(self, bm, ours):
        """ours (B,) long: the world team index of the measured side in each game."""
        B, n, dev = bm.B, bm.n, bm.dev
        self.bm, self.ours, self.steps = bm, ours, 0
        self.mine = ours[:, None] * n + torch.arange(n, device=dev)  # (B, n)
        self.own_goal = torch.stack([torch.where(ours == 0, 0.0, bm.L), torch.full_like(ours, bm.W / 2, dtype=torch.float)], -1)
        z = lambda *s: torch.zeros(*s, device=dev)
        self.sum = {k: z(B) for k in ("spread", "guard", "possession", "ball_dist", "shots", "pass_att", "pass_ok", "kicks", "full_power")}
        self.pos_sum, self.pos_sq = z(B, n, 2), z(B, n)
        self.owner = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.owner_kick = torch.zeros(B, dtype=torch.bool, device=dev)
        self.owner_ball = z(B, 2)

    def update(self, ball_prev, kicked, power, info):
        """After bm.step: ball_prev (B, 2) ball before the step, kicked (B, P) bool, power (B, P) kick action."""
        bm, s, ours = self.bm, self.sum, self.ours
        pos = torch.gather(bm.pos, 1, self.mine[..., None].expand(-1, -1, 2))
        n = pos.shape[1]
        if n > 1:
            s["spread"] += torch.cdist(pos, pos).sum((1, 2)) / (n * (n - 1))
        s["guard"] += ((pos - self.own_goal[:, None]).norm(dim=-1) < 0.15 * bm.L).any(1).float()
        self.pos_sum += pos
        self.pos_sq += pos.pow(2).sum(-1)
        team_of = lambda p: bm.team[p.clamp(min=0)]
        t = bm.toucher
        s["possession"] += ((t >= 0) & (team_of(t) == ours)).float()
        s["ball_dist"] += (pos - bm.ball[:, None]).norm(dim=-1).min(1).values
        mine_k = kicked & (bm.team[None] == ours[:, None])
        s["kicks"] += mine_k.sum(1)
        s["full_power"] += (mine_k & (power >= 0.95)).sum(1)
        vx, vy = bm.bvel[:, 0], bm.bvel[:, 1]
        dx = torch.where(ours == 0, bm.L - bm.ball[:, 0], -bm.ball[:, 0])
        y = bm.ball[:, 1] + vy * dx / torch.where(vx == 0, 1e-6, vx)
        s["shots"] += (mine_k.any(1) & (dx * vx > 0) & (y > bm.goal_lo) & (y < bm.goal_hi)).float()

        touch, goal = info["toucher"], info["goal"] != 0
        change = (touch >= 0) & (self.owner >= 0) & (touch != self.owner)
        attempt = change & self.owner_kick & ((ball_prev - self.owner_ball).norm(dim=-1) >= PASS_MIN) & (team_of(self.owner) == ours)
        s["pass_att"] += attempt.float()
        s["pass_ok"] += (attempt & (team_of(touch) == ours)).float()
        new = touch >= 0
        self.owner_kick = torch.where(new, torch.gather(kicked, 1, touch.clamp(min=0)[:, None])[:, 0], self.owner_kick)
        self.owner_ball = torch.where(new[:, None], ball_prev, self.owner_ball)
        self.owner = torch.where(goal, -1, torch.where(new, touch, self.owner))
        self.steps += 1

    def result(self) -> dict:
        s, T, L = self.sum, max(self.steps, 1), self.bm.L
        mu = self.pos_sum / T  # (B, n, 2) per-slot mean position
        total = self.pos_sq.mean(1) / T - mu.mean(1).pow(2).sum(-1)
        between = (mu - mu.mean(1, keepdim=True)).pow(2).sum(-1).mean(1)
        att = s["pass_att"].sum()
        return {"spread": (s["spread"] / T).mean().item(), "spread_L": (s["spread"] / T / L).mean().item(),
                "guard": (s["guard"] / T).mean().item(), "role_r2": (between / total.clamp(min=1e-9)).mean().item(),
                "pass_att": s["pass_att"].mean().item(), "pass_ok": s["pass_ok"].mean().item(),
                "pass_success": (s["pass_ok"].sum() / att.clamp(min=1)).item(),
                "full_power": (s["full_power"].sum() / s["kicks"].sum().clamp(min=1)).item(),
                "possession": (s["possession"] / T).mean().item(), "ball_dist": (s["ball_dist"] / T).mean().item(),
                "shots": s["shots"].mean().item()}

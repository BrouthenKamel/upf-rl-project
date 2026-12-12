"""Streaming football behaviour metrics for one side of B batched games (computed on the device, one update per step).

spread: mean pairwise distance between all our players (m). guard: share of steps with one of ours within 0.15 L of
our goal. role_r2: share of our positional variance explained by player slot (0: interchangeable players).
pass_att / pass_ok: kicked balls that travel >= 5 m before the next touch / those next touched by a teammate.
full_power: share of our kicks at power >= 0.95. possession: share of steps whose last toucher is ours. ball_dist: our
closest player to the ball (m). shots: our kicks whose straight-line ball path enters the opponent goal mouth.
shot_dist / goal_dist: mean distance to the goal line of those shots / of our last kick before each of our goals (m).
fwd_pass: completed passes that also moved the ball 5 m or more toward the opponent goal. control: share of steps one of
ours carries the ball (control rule). carries: our spells of carrying the ball for 0.5 s or more, per game.
Attack funnel (per game): f3_in / box_in: entries of the ball into the attacking third / box (11.5 m deep, 28 m wide,
real proportions) while ours has it; near_shots: shots from 12 m or closer; lost_own / lost_mid / lost_f3: possessions
lost to the opponent, by the third the ball was in. shots_b{0,1,2} / goals_b{0,1,2}: shots and goals (by the distance of
our last kick) within 12 m, 12-20 m and beyond 20 m of the goal line (about 17 / 29 m on a full-size pitch).
Sharing: touch_balance: entropy of the field players' shares of our touches (a new toucher counts once), normalized to
[0, 1] (1: all touch equally); touchers: distinct players per possession of ours (spells between the other team's
touches); box_shot_share: share of shots from within 12 m (the box depth).
"""
import torch

PASS_MIN = 5.0
BANDS = (12.0, 20.0)


class FootballMetrics:
    def __init__(self, match, ours):
        """ours (B,) long: the world team index of the measured side in each game."""
        B, n, dev = match.B, match.n, match.dev
        self.match, self.ours, self.steps = match, ours, 0
        self.mine = ours[:, None] * n + torch.arange(n, device=dev)  # (B, n)
        self.own_goal = torch.stack([torch.where(ours == 0, 0.0, match.L), torch.full_like(ours, match.W / 2, dtype=torch.float)], -1)
        z = lambda *s: torch.zeros(*s, device=dev)
        self.sum = {k: z(B) for k in ("spread", "guard", "possession", "ball_dist", "shots", "pass_att", "pass_ok", "kicks", "full_power",
                                         "shot_d", "goals", "goal_d", "fwd_pass", "control", "carries",
                                         "f3_in", "box_in", "near_shots", "lost_own", "lost_mid", "lost_f3",
                                         "shots_b0", "shots_b1", "shots_b2", "goals_b0", "goals_b1", "goals_b2")}
        self.zone = torch.zeros(B, dtype=torch.long, device=dev)
        self.spell = z(B)
        self.kick_dx = z(B)
        self.pos_sum, self.pos_sq = z(B, n, 2), z(B, n)
        self.owner = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.owner_kick = torch.zeros(B, dtype=torch.bool, device=dev)
        self.owner_ball = z(B, 2)
        self.carrier = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.touches = z(B, n)
        self.spell_mask = torch.zeros(B, n, dtype=torch.bool, device=dev)
        self.poss_n, self.poss_touchers = z(B), z(B)

    def update(self, ball_prev, kicked, power, info):
        """After match.step: ball_prev (B, 2) ball before the step, kicked (B, P) bool, power (B, P) kick action."""
        match, s, ours = self.match, self.sum, self.ours
        pos = torch.gather(match.pos, 1, self.mine[..., None].expand(-1, -1, 2))
        n = pos.shape[1]
        if n > 1:
            s["spread"] += torch.cdist(pos, pos).sum((1, 2)) / (n * (n - 1))
        s["guard"] += ((pos - self.own_goal[:, None]).norm(dim=-1) < 0.15 * match.L).any(1).float()
        self.pos_sum += pos
        self.pos_sq += pos.pow(2).sum(-1)
        team_of = lambda p: match.team[p.clamp(min=0)]
        t = match.toucher
        s["possession"] += ((t >= 0) & (team_of(t) == ours)).float()
        s["ball_dist"] += (pos - match.ball[:, None]).norm(dim=-1).min(1).values
        held = (match.owner >= 0) & (team_of(match.owner) == ours)
        s["control"] += held.float()
        self.spell = torch.where(held & (match.owner == self.carrier), self.spell + 1, held.float())
        self.carrier = match.owner.clone()
        s["carries"] += (self.spell == 5).float()
        mine_k = kicked & (match.team[None] == ours[:, None])
        s["kicks"] += mine_k.sum(1)
        s["full_power"] += (mine_k & (power >= 0.95)).sum(1)
        vx, vy = match.bvel[:, 0], match.bvel[:, 1]
        dx = torch.where(ours == 0, match.L - match.ball[:, 0], -match.ball[:, 0])
        y = match.ball[:, 1] + vy * dx / torch.where(vx == 0, 1e-6, vx)
        shot = mine_k.any(1) & (dx * vx > 0) & (y > match.goal_lo) & (y < match.goal_hi)
        s["shots"] += shot.float()
        s["shot_d"] += torch.where(shot, dx.abs(), 0.0)
        s["near_shots"] += (shot & (dx.abs() <= 12)).float()
        self.kick_dx = torch.where(mine_k.any(1), dx.abs(), self.kick_dx)
        ours_ball = (t >= 0) & (team_of(t) == ours)
        third = match.L / 3
        box = (dx.abs() <= 0.157 * match.L) & ((match.ball[:, 1] - match.W / 2).abs() <= 0.296 * match.W)
        zone = torch.where(box, 3, torch.where(dx.abs() <= third, 2, torch.where(dx.abs() <= 2 * third, 1, 0)))
        zone = torch.where(ours_ball, zone, 0)
        s["f3_in"] += ((zone >= 2) & (self.zone < 2)).float()
        s["box_in"] += ((zone == 3) & (self.zone < 3)).float()
        self.zone = zone
        scored = info["goal"] == torch.where(ours == 0, 1, -1)
        s["goals"] += scored.float()
        s["goal_d"] += torch.where(scored, self.kick_dx, 0.0)
        band = lambda d: (d > BANDS[0]).long() + (d > BANDS[1]).long()
        for b in range(3):
            s[f"shots_b{b}"] += (shot & (band(dx.abs()) == b)).float()
            s[f"goals_b{b}"] += (scored & (band(self.kick_dx) == b)).float()

        touch, goal = info["toucher"], info["goal"] != 0
        change = (touch >= 0) & (self.owner >= 0) & (touch != self.owner)
        attempt = change & self.owner_kick & ((ball_prev - self.owner_ball).norm(dim=-1) >= PASS_MIN) & (team_of(self.owner) == ours)
        s["pass_att"] += attempt.float()
        ok = attempt & (team_of(touch) == ours)
        s["pass_ok"] += ok.float()
        gain = (ball_prev - self.owner_ball)[:, 0] * torch.where(ours == 0, 1.0, -1.0)
        s["fwd_pass"] += (ok & (gain >= PASS_MIN)).float()
        lost = (touch >= 0) & (self.owner >= 0) & (team_of(self.owner) == ours) & (team_of(touch) != ours)
        dprev = torch.where(ours == 0, match.L - ball_prev[:, 0], ball_prev[:, 0])
        s["lost_f3"] += (lost & (dprev <= match.L / 3)).float()
        s["lost_mid"] += (lost & (dprev > match.L / 3) & (dprev <= 2 * match.L / 3)).float()
        s["lost_own"] += (lost & (dprev > 2 * match.L / 3)).float()
        new = touch >= 0
        slot = (touch - ours * n).clamp(0, n - 1)
        mine_t = new & (team_of(touch) == ours)
        first = mine_t & (touch != self.owner)
        self.touches += torch.nn.functional.one_hot(slot, n) * first[:, None]
        end = (new & ~mine_t) | goal
        open_ = self.spell_mask.any(1)
        self.poss_n += (end & open_).float()
        self.poss_touchers += torch.where(end & open_, self.spell_mask.sum(1).float(), 0.0)
        self.spell_mask = self.spell_mask & ~end[:, None] | (torch.nn.functional.one_hot(slot, n).bool() & mine_t[:, None])
        self.owner_kick = torch.where(new, torch.gather(kicked, 1, touch.clamp(min=0)[:, None])[:, 0], self.owner_kick)
        self.owner_ball = torch.where(new[:, None], ball_prev, self.owner_ball)
        self.owner = torch.where(goal, -1, torch.where(new, touch, self.owner))
        self.steps += 1

    def result(self) -> dict:
        s, T, L = self.sum, max(self.steps, 1), self.match.L
        mu = self.pos_sum / T  # (B, n, 2) per-slot mean position
        total = self.pos_sq.mean(1) / T - mu.mean(1).pow(2).sum(-1)
        between = (mu - mu.mean(1, keepdim=True)).pow(2).sum(-1).mean(1)
        att = s["pass_att"].sum()
        f = self.touches[:, 1:] if self.touches.shape[1] > 2 else self.touches
        share = f / f.sum(1, keepdim=True).clamp(min=1)
        ent = -(share * share.clamp(min=1e-9).log()).sum(1) / max(torch.tensor(float(f.shape[1])).log().item(), 1e-9)
        played = f.sum(1) > 0
        return {"spread": (s["spread"] / T).mean().item(), "spread_L": (s["spread"] / T / L).mean().item(),
                "guard": (s["guard"] / T).mean().item(), "role_r2": (between / total.clamp(min=1e-9)).mean().item(),
                "pass_att": s["pass_att"].mean().item(), "pass_ok": s["pass_ok"].mean().item(),
                "pass_success": (s["pass_ok"].sum() / att.clamp(min=1)).item(),
                "full_power": (s["full_power"].sum() / s["kicks"].sum().clamp(min=1)).item(),
                "possession": (s["possession"] / T).mean().item(), "ball_dist": (s["ball_dist"] / T).mean().item(),
                "shots": s["shots"].mean().item(), "fwd_pass": s["fwd_pass"].mean().item(),
                "control": (s["control"] / T).mean().item(), "carries": s["carries"].mean().item(),
                "shot_dist": (s["shot_d"].sum() / s["shots"].sum().clamp(min=1)).item(),
                "goal_dist": (s["goal_d"].sum() / s["goals"].sum().clamp(min=1)).item(),
                "touch_balance": (ent[played].mean() if played.any() else ent.new_zeros(())).item(),
                "touchers": (self.poss_touchers.sum() / self.poss_n.sum().clamp(min=1)).item(),
                "box_shot_share": (s["near_shots"].sum() / s["shots"].sum().clamp(min=1)).item(),
                **{k: s[k].mean().item() for k in ("f3_in", "box_in", "near_shots", "lost_own", "lost_mid", "lost_f3",
                                                    "shots_b0", "shots_b1", "shots_b2", "goals_b0", "goals_b1", "goals_b2")}}

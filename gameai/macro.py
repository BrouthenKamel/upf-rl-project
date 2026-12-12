"""High-level action space: each player picks a football action, a controller turns it into the low-level command.

A high-level action is [choice, tx, ty] per player (team frame, attacking +x):
    0 MOVE      run to own position + REACH * (tx, ty), facing the ball; tackle a held ball in reach
    1 GET_BALL  run to where the ball can be met (interception point)
    2 DRIBBLE   carrier: carry towards (tx, ty) at full speed; anyone else: GET_BALL
    3 SHOOT     ball in reach: kick at the best aim point of the goal (shot="learned": at the goal-mouth point ty and the
                power tx chooses; shot="residual": the best point moved by ty, power 0.85 + 0.15 tx); else GET_BALL
    4 + m       PASS to the m-th teammate of the player's observation (self first, then teammates in team order): ball
                in reach: kick to the teammate's receiving point at a trappable speed; else GET_BALL
The pass choices number n - 1, read by a pointer over teammates (marl.nets.HighNet), so the action space follows the
team size. The controller reads observations only (like the pro bots) and is CUDA-graph safe. A player not kicking
tackles any opponent's held ball in reach.
"""
import torch

from gameai.batched_bots import _const, _drive, _kick_angle, _rot, _unit, _xy
from gameai.strong_bots import _Scene, _eta, _passes, _xg

FIXED = ("move", "get_ball", "dribble", "shoot")
REACH = 15.0
SHOT_POWER = 0.85


def n_choices(n):
    return len(FIXED) + n - 1


def pass_target(choice, n):
    """(N, n) choice -> team slot of the teammate passed to (the m-th mate of player i skips i itself)."""
    m = (choice - len(FIXED)).clamp(min=0, max=n - 2)
    i = torch.arange(n, device=choice.device)
    return m + (m >= i).long()


def geo_features(bm, obs):
    """(N, n, D) team observations -> (N, n, n + 2) what the pro bots weigh, from geometry alone: own shot chance from
    where the player stands, its pass chance to each teammate (the observation's mate order), nearest opponent (/10 m,
    <= 2) and its time to the ball (s, <= 3). Invariant under the left-right mirror."""
    S, n = _Scene(bm, obs), obs.shape[-2]
    xg = _xg(bm, S, S.pos, calibrated=False)[0]  # fixed across rule sets (the bots' calibration is theirs)
    chance, _, _, _, valid = _passes(bm, S)
    m = torch.arange(n - 1, device=obs.device)
    mates = m[None] + (m[None] >= torch.arange(n, device=obs.device)[:, None]).long()  # (n, n - 1) slots
    p = (chance * valid).gather(2, mates[None].expand(len(obs), -1, -1))
    near = (S.opp[:, None] - S.pos[:, :, None]).norm(dim=-1).amin(-1) / 10.0
    eta = _eta(bm, S, S.pos)[0]
    return torch.cat([xg[..., None], p, near.clamp(max=2.0)[..., None], eta.clamp(max=3.0)[..., None]], -1)


GEO_DIM = lambda n: n + 2


def controller_for(bm, ck):
    """The controller a high-level checkpoint was trained with."""
    return controller(bm, ck.get("shot", "scripted"))


def controller(bm, shot="scripted"):
    """shot: "scripted" (the bots' aim at power SHOT_POWER), "learned" (aim and power from (tx, ty)) or "residual"."""
    n = bm.n
    learned, residual = shot == "learned", shot == "residual"

    def act(obs, high):
        """obs (N, n, D) one team's observations, high (N, n, 3) -> low-level actions (N, n, 5)."""
        S = _Scene(bm, obs)
        c = high[..., 0].round().long().clamp(0, n_choices(n) - 1)
        t = high[..., 1:3].clamp(-1, 1)
        _, meet = _eta(bm, S, S.pos)
        carrier = S.flag > 0.7
        theirs = (S.flag.amax(1) < -0.7)[:, None]

        if learned:  # ty in [-1, 1] across the goal mouth (post to post), tx in [-1, 1] -> power 0.55..1
            shot_aim = _xy(_const(obs, bm.L), bm.W / 2 + t[..., 1] * bm.goal_width / 2)
            shot_pow = 0.775 + 0.225 * t[..., 0]
        else:
            shot_aim = _xg(bm, S, S.ball[:, None], SHOT_POWER)[1].expand(-1, n, -1)
            shot_pow = _const(obs, SHOT_POWER)
            if residual:  # the policy corrects the scripted shot: ty moves the aim (<= a quarter mouth), tx the power
                shot_aim = shot_aim + _xy(torch.zeros_like(t[..., 1]), t[..., 1] * bm.goal_width / 4)
                shot_pow = (shot_pow + 0.15 * t[..., 0]).clamp(0.5, 1.0)
        _, recv, power, _, _ = _passes(bm, S)  # (N, i, j, 2), (N, i, j)
        k = pass_target(c, n)
        pass_aim = torch.gather(recv, 2, k[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        pass_pow = torch.gather(power, 2, k[..., None])[..., 0]

        passing = c >= len(FIXED)
        kick_wanted = (c == 3) | passing
        aim = torch.where(passing[..., None], pass_aim, shot_aim)
        kpow = torch.where(passing, pass_pow, shot_pow)

        chase = ((c == 1) | ((c == 2) & ~carrier) | (kick_wanted & ~S.can))[..., None]
        target = torch.where(chase, meet, S.pos + REACH * t)  # MOVE (and the carrier's dribble direction)
        dribble = ((c == 2) & carrier)[..., None]
        target = torch.where(dribble, S.pos + 6.0 * _unit(t + 1e-6), target)
        target = torch.where((kick_wanted & S.can)[..., None], S.pos, target)  # stand and strike
        face = torch.where(dribble, target - S.pos,
                           torch.where((kick_wanted & S.can)[..., None], aim - S.ball[:, None], S.ball[:, None] - S.pos))
        move, turn, _ = _drive(bm, obs, _rot(obs, target - S.pos), _rot(obs, face))

        kb = _rot(obs, aim - S.ball[:, None])
        go = kick_wanted & S.can & (torch.atan2(kb[..., 1], kb[..., 0]).abs() < 1.45)
        tackle = S.can & theirs & ~kick_wanted
        kick = torch.where(go, kpow, torch.where(tackle, _const(obs, 0.3), _const(obs, -1.0)))
        kangle = torch.where(go, _kick_angle(kb), _kick_angle(_rot(obs, S.ball[:, None] - S.pos)))
        return torch.cat([move, turn[..., None], kick[..., None], kangle[..., None]], -1)
    return act


def scripted(bm, mode, finish=8.0):
    """Scripted high-level teams for the drill check. With the ball: 'shoot' shoots at once; 'dribble' carries to `finish` m
    from goal, then shoots; 'pass' passes to a teammate at least 3 m further forward if there is one, else as 'dribble'.
    Without it, everyone goes for the ball."""
    ctrl, n = controller(bm), bm.n

    def act(obs):
        S = _Scene(bm, obs)
        N, dev = len(obs), obs.device
        idx = torch.arange(n, device=dev)
        has = S.can | (S.flag > 0.7)
        far = (bm.L - S.pos[..., 0]) > finish
        to_goal = _unit(_xy(_const(obs, bm.L), _const(obs, bm.W / 2)) - S.pos)
        c = torch.full((N, n), 1, device=dev)  # GET_BALL
        if mode == "shoot":
            c = torch.where(has, 3, c)
        else:
            c = torch.where(has, torch.where(far, 2, 3), c)
        if mode == "pass":
            fwd = S.pos[..., 0].masked_fill(idx == 0, -1e9)[:, None].expand(N, n, n).clone()  # not the keeper
            fwd[:, idx, idx] = -1e9  # not oneself
            best, k = fwd.max(-1)
            m = k - (k > idx).long()  # its index among the player's teammates
            c = torch.where(has & far & (best > S.pos[..., 0] + 3.0), len(FIXED) + m, c)
        return ctrl(obs, torch.cat([c[..., None].float(), to_goal], -1))
    return act

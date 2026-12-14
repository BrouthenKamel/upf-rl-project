"""Macro-actions: each player picks a football action, and this controller turns it into the motor command.

A macro-action is [choice, tx, ty] per player (team frame, attacking +x):
    0 MOVE      run to own position + REACH * (tx, ty), facing the ball; tackle a held ball in reach
    1 GET_BALL  run to where the ball can be met (interception point)
    2 DRIBBLE   carrier: carry towards (tx, ty) at full speed; anyone else: GET_BALL
    3 SHOOT     ball in reach: kick at the best aim point of the goal (shot="learned": at the goal-mouth point ty and the
                power tx chooses; shot="residual": the best point moved by ty, power 0.85 + 0.15 tx); else GET_BALL
    4 + m       PASS to the m-th teammate of the player's observation (self first, then teammates in team order): ball
                in reach: kick to the teammate's receiving point at a trappable speed; else GET_BALL
The pass choices number n - 1, read by a pointer over teammates (marl.nets.MacroNet), so the action space follows the
team size. The controller reads observations only (like the scripted teams) and is CUDA-graph safe. A player not kicking
tackles any opponent's held ball in reach.
"""
import torch

from gameai.tensor_ops import const, drive, kick_angle, to_body, unit, xy
from gameai.teams import Scene, arrival, pass_options, shot_chance

CHOICES = ("move", "get_ball", "dribble", "shoot")
REACH = 15.0
SHOT_POWER = 0.85


def n_choices(n):
    return len(CHOICES) + n - 1


def pass_target(choice, n):
    """(N, n) choice -> team slot of the teammate passed to (the m-th mate of player i skips i itself)."""
    m = (choice - len(CHOICES)).clamp(min=0, max=n - 2)
    i = torch.arange(n, device=choice.device)
    return m + (m >= i).long()


def controller_for(match, checkpoint):
    """The controller a macro-action checkpoint was trained with."""
    return controller(match, checkpoint["shot"])


def controller(match, shot="scripted"):
    """shot: "scripted" (the scripted teams' aim at power SHOT_POWER), "learned" (aim and power from (tx, ty)) or
    "residual" (the scripted aim and power, corrected by (tx, ty))."""
    n = match.n
    learned, residual = shot == "learned", shot == "residual"

    def act(obs, macro):
        """obs (N, n, D) one team's observations, macro (N, n, 3) -> motor actions (N, n, 5)."""
        S = Scene(match, obs)
        c = macro[..., 0].round().long().clamp(0, n_choices(n) - 1)
        t = macro[..., 1:3].clamp(-1, 1)
        _, meet = arrival(match, S, S.pos)
        carrier = S.flag > 0.7
        theirs = (S.flag.amax(1) < -0.7)[:, None]

        if learned:  # ty in [-1, 1] across the goal mouth (post to post), tx in [-1, 1] -> power 0.55..1
            shot_aim = xy(const(obs, match.L), match.W / 2 + t[..., 1] * match.goal_width / 2)
            shot_pow = 0.775 + 0.225 * t[..., 0]
        else:
            shot_aim = shot_chance(match, S, S.ball[:, None], SHOT_POWER)[1].expand(-1, n, -1)
            shot_pow = const(obs, SHOT_POWER)
            if residual:  # the policy corrects the scripted shot: ty moves the aim (<= a quarter mouth), tx the power
                shot_aim = shot_aim + xy(torch.zeros_like(t[..., 1]), t[..., 1] * match.goal_width / 4)
                shot_pow = (shot_pow + 0.15 * t[..., 0]).clamp(0.5, 1.0)
        _, recv, power, _, _ = pass_options(match, S)  # (N, i, j, 2), (N, i, j)
        k = pass_target(c, n)
        pass_aim = torch.gather(recv, 2, k[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        pass_pow = torch.gather(power, 2, k[..., None])[..., 0]

        passing = c >= len(CHOICES)
        kick_wanted = (c == 3) | passing
        aim = torch.where(passing[..., None], pass_aim, shot_aim)
        kpow = torch.where(passing, pass_pow, shot_pow)

        chase = ((c == 1) | ((c == 2) & ~carrier) | (kick_wanted & ~S.can))[..., None]
        target = torch.where(chase, meet, S.pos + REACH * t)  # MOVE (and the carrier's dribble direction)
        dribble = ((c == 2) & carrier)[..., None]
        target = torch.where(dribble, S.pos + 6.0 * unit(t + 1e-6), target)
        target = torch.where((kick_wanted & S.can)[..., None], S.pos, target)  # stand and strike
        face = torch.where(dribble, target - S.pos,
                           torch.where((kick_wanted & S.can)[..., None], aim - S.ball[:, None], S.ball[:, None] - S.pos))
        move, turn, _ = drive(match, obs, to_body(obs, target - S.pos), to_body(obs, face))

        kb = to_body(obs, aim - S.ball[:, None])
        go = kick_wanted & S.can & (torch.atan2(kb[..., 1], kb[..., 0]).abs() < 1.45)
        tackle = S.can & theirs & ~kick_wanted
        kick = torch.where(go, kpow, torch.where(tackle, const(obs, 0.3), const(obs, -1.0)))
        kangle = torch.where(go, kick_angle(kb), kick_angle(to_body(obs, S.ball[:, None] - S.pos)))
        return torch.cat([move, turn[..., None], kick[..., None], kangle[..., None]], -1)
    return act

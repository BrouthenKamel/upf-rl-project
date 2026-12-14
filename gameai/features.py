"""Geometry features: what the scripted teams weigh before acting, computed for every player as extra policy input."""
import torch

from gameai.teams import Scene, arrival, pass_options, shot_chance


def geometry_features(match, obs):
    """(N, n, D) team observations -> (N, n, n + 2) what the scripted teams weigh, from geometry alone: own shot chance from
    where the player stands, its pass chance to each teammate (the observation's mate order), nearest opponent (/10 m,
    <= 2) and its time to the ball (s, <= 3). Invariant under the left-right mirror."""
    S, n = Scene(match, obs), obs.shape[-2]
    xg = shot_chance(match, S, S.pos, calibrated=False)[0]  # fixed across rule sets (the scripted teams' calibration is theirs)
    chance, _, _, _, valid = pass_options(match, S)
    m = torch.arange(n - 1, device=obs.device)
    mates = m[None] + (m[None] >= torch.arange(n, device=obs.device)[:, None]).long()  # (n, n - 1) slots
    p = (chance * valid).gather(2, mates[None].expand(len(obs), -1, -1))
    near = (S.opp[:, None] - S.pos[:, :, None]).norm(dim=-1).amin(-1) / 10.0
    eta = arrival(match, S, S.pos)[0]
    return torch.cat([xg[..., None], p, near.clamp(max=2.0)[..., None], eta.clamp(max=3.0)[..., None]], -1)


def geometry_dim(team_size: int) -> int:
    """Features per player: shot chance, a pass chance per teammate, nearest opponent, time to the ball."""
    return team_size + 2

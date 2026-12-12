"""The final game-AI opponents on the GPU: four tactical styles of one decision core (gameai/strong_bots.py), registered
in BOTS, and the tensor helpers they share. A team policy maps obs (N, n, D) of one team's players (team frame, player
order) to actions (N, n, 5).
"""
import math

import torch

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


def _kick_angle(vec_b):
    return (torch.atan2(vec_b[..., 1], vec_b[..., 0]) / HALF_PI).clamp(-1, 1)


def _xy(x, y):
    return torch.stack(torch.broadcast_tensors(x, y), -1)


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def _seg_gap(a, b, p):
    """(N, m) clearance of segments a -> b (N, m, 2) from the nearest point of p (N, k, 2)."""
    ab, ap = (b - a)[:, :, None], p[:, None] - a[:, :, None]
    t = ((ap * ab).sum(-1) / ab.pow(2).sum(-1).clamp(min=1e-6)).clamp(0, 1)
    return (ap - t[..., None] * ab).norm(dim=-1).min(-1).values


BOTS = {}
TRAIN_BOTS = ("pro_possession", "pro_direct", "pro_counter", "pro_press")


def _register():
    from gameai import strong_bots  # imports this module's helpers, so registered after they exist
    BOTS.update({name: getattr(strong_bots, f"{name}_team") for name in TRAIN_BOTS})  # they ignore trailing features (stamina)
    BOTS["pro_shooter"] = strong_bots.pro_shooter_team  # a training opponent, not in the eval set


_register()

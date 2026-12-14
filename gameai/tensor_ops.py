"""Tensor helpers shared by the scripted teams and the macro-action controller. All are pure tensor code (CUDA-graph
safe); obs is (N, n, D), one team's observations in its own frame and player order."""
import math

import torch

HALF_PI = math.pi / 2


def const(ref, *v):
    """A constant on ref's device built by fill kernels (no host copy, so teams can be captured in CUDA graphs)."""
    t = [ref.new_full((), float(x)) for x in v]
    return t[0] if len(t) == 1 else torch.stack(t)


def to_body(obs, v):
    """World -> body frame of each player."""
    c, s = obs[..., 4], obs[..., 5]
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def drive(match, obs, target_b, face_b, speed=1.0, gain=1.5):
    """Move command toward a body-frame target and turn command toward a body-frame direction (+ its bearing)."""
    move = speed * (gain * target_b - to_body(obs, obs[..., 2:4] * match.phys.player_max_speed)).clamp(-1, 1)
    err = torch.atan2(face_b[..., 1], face_b[..., 0])
    turn = (2 * err - 0.5 * obs[..., 6] * math.pi).clamp(-1, 1)
    return move, turn, err


def kick_angle(vec_b):
    return (torch.atan2(vec_b[..., 1], vec_b[..., 0]) / HALF_PI).clamp(-1, 1)


def xy(x, y):
    return torch.stack(torch.broadcast_tensors(x, y), -1)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def segment_gap(a, b, p):
    """(N, m) clearance of segments a -> b (N, m, 2) from the nearest point of p (N, k, 2)."""
    ab, ap = (b - a)[:, :, None], p[:, None] - a[:, :, None]
    t = ((ap * ab).sum(-1) / ab.pow(2).sum(-1).clamp(min=1e-6)).clamp(0, 1)
    return (ap - t[..., None] * ab).norm(dim=-1).min(-1).values

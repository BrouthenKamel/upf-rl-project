"""Minimal test-only team: everybody chases the ball and drives it at the opponent goal at full power (goals and
restarts happen, so env tests exercise them). Batched obs (N, n, D) in the reference layout -> actions (N, n, 5)."""
import torch

from gameai.tensor_ops import drive, kick_angle


def rusher(match):
    def policy(obs):
        obs = obs[..., : match.base_obs_dim]  # reference layout: features are read from its end
        ball_b = obs[..., -13:-11] * obs[..., -11:-10] * match.diag
        move, turn, _ = drive(match, obs, ball_b, obs[..., -13:-11], gain=3.0)
        kick = torch.where(obs[..., -2] > 0.5, 1.0, -1.0)
        return torch.cat([move, turn[..., None], kick[..., None], kick_angle(obs[..., -8:-6])[..., None]], -1)
    return policy

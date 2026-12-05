"""Policy networks and their input encodings.

mlp:     flat observation, normalised by running statistics, plus a one-hot player index (fixed team size).
entity:  tokens for self, each teammate, each opponent and the ball, a transformer layer over them, then pooled
         per group. The same weights play any team size; the player index is a learned embedding (up to MAX_PLAYERS).
"""
import numpy as np
import torch
import torch.nn as nn

from env.environment import EXTRA_FEATURES, PLAYER_FEATURES
from rl.ppo.train import layer, mlp

MAX_PLAYERS = 11


class Attention(nn.Module):
    """Pre-norm self-attention + feed-forward block over a handful of tokens (einsum: no kernel grid limits)."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.Tanh(), nn.Linear(2 * width, width))

    def forward(self, h):
        B, N, W = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(B, N, 3, self.heads, W // self.heads).unbind(2)
        att = torch.einsum("bnhd,bmhd->bhnm", q, k).mul(q.shape[-1] ** -0.5).softmax(-1)
        h = h + self.out(torch.einsum("bhnm,bmhd->bnhd", att, v).reshape(B, N, W))
        return h + self.ff(self.norm2(h))


class EntityNet(nn.Module):
    def __init__(self, out_dim: int, width: int = 64, heads: int = 4, layers: int = 1, out_std: float = 0.01):
        super().__init__()
        self.embed = nn.Sequential(layer(PLAYER_FEATURES + 3 + 4, width), nn.Tanh(), layer(width, width))
        self.index = nn.Embedding(MAX_PLAYERS, width)
        nn.init.normal_(self.index.weight, std=0.1)
        self.extra = nn.Sequential(layer(EXTRA_FEATURES - 4, width), nn.Tanh())  # EXTRA_FEATURES counts the ball
        self.blocks = nn.ModuleList(Attention(width, heads) for _ in range(layers))
        self.head = mlp(5 * width, [256], out_dim, out_std)

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):  # memory-bound: bf16 is ~3x faster
            return self._forward(x).float()

    def _forward(self, x):
        lead, D = x.shape[:-1], x.shape[-1] - MAX_PLAYERS
        n = (D - EXTRA_FEATURES) // (2 * PLAYER_FEATURES)
        x = x.reshape(-1, x.shape[-1])
        obs, slot = x[:, :D], x[:, D:].argmax(-1)
        players = obs[:, : 2 * n * PLAYER_FEATURES].reshape(-1, 2 * n, PLAYER_FEATURES)  # self, mates, opponents
        ball = obs[:, 2 * n * PLAYER_FEATURES : 2 * n * PLAYER_FEATURES + 4]
        extras = obs[:, 2 * n * PLAYER_FEATURES + 4 :]
        tokens = torch.cat([players, torch.cat([ball, torch.zeros_like(ball[:, :3])], -1)[:, None]], 1)
        rel = tokens[..., :2] - players[:, :1, :2]
        kind = torch.tensor([0] + [1] * (n - 1) + [2] * n + [3], device=x.device)
        onehot = nn.functional.one_hot(kind, 4).to(x.dtype).expand(len(x), -1, -1)
        h = self.embed(torch.cat([tokens, rel, rel.norm(dim=-1, keepdim=True), onehot], -1))
        h = torch.cat([h[:, :1] + self.index(slot)[:, None], h[:, 1:]], 1)
        for block in self.blocks:
            h = block(h)
        mates = h[:, 1:n].mean(1) if n > 1 else torch.zeros_like(h[:, 0])
        pooled = torch.cat([h[:, 0], mates, h[:, n : 2 * n].mean(1), h[:, -1], self.extra(extras)], -1)
        return self.head(pooled).reshape(*lead, -1)


class EntityAgent(nn.Module):
    def __init__(self, act_dim: int, log_std_init: float, **net):
        super().__init__()
        self.actor, self.critic = EntityNet(act_dim, **net), EntityNet(1, out_std=1.0, **net)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def dist(self, obs):
        mean = self.actor(obs)
        return torch.distributions.Normal(mean, self.log_std.clamp(-5, 1).exp().expand_as(mean))

    def act(self, obs):
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1), self.value(obs)


def build_actor(ckpt: dict) -> nn.Module:
    if ckpt.get("arch") == "entity":
        net = EntityNet(ckpt["act_dim"], **ckpt["net"])
    else:
        net = mlp(ckpt["obs_dim"], ckpt["hidden"], ckpt["act_dim"], 0.01)
    net.load_state_dict(ckpt["actor"])
    return net.eval()


def encoder(ckpt: dict, device="cpu"):
    """Raw team observations (..., n, D) -> network input, as the checkpoint was trained."""
    if ckpt.get("arch") == "entity":
        def enc(obs):
            n = obs.shape[-2]
            return torch.cat([obs, torch.eye(n, MAX_PLAYERS, device=obs.device).expand(*obs.shape[:-1], MAX_PLAYERS)], -1)
        return enc
    t = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device)
    mean, std = t(ckpt["obs_rms"]["mean"]), t(np.sqrt(ckpt["obs_rms"]["var"] + 1e-8))

    def enc(obs):
        x = ((obs - mean) / std).clamp(-10, 10)
        if ckpt.get("agent_ids"):
            n = obs.shape[-2]
            x = torch.cat([x, torch.eye(n, device=obs.device).expand(*obs.shape[:-1], n)], -1)
        return x
    return enc

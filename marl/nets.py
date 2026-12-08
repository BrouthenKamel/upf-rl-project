"""Policy networks and their input encodings.

mlp:     flat observation, normalised by running statistics, plus a one-hot player index (fixed team size).
mirror:  any net made exactly left-right symmetric: f(x) = (g(x) + S g(Mx)) / 2, M and S the sign flips of the
         pitch mirror on the (normalised) input and the output.
grid:    the mlp plus a small CNN over the pitch rasterised (team frame) into teammate, opponent, self and ball cells.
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


class Mirror(nn.Module):
    def __init__(self, net: nn.Module, din: int, dout: int):
        super().__init__()
        self.net = net
        self.register_buffer("in_sign", torch.ones(din))
        self.register_buffer("in_shift", torch.zeros(din))  # normalised inputs: M x = sign * x + shift
        self.register_buffer("out_sign", torch.ones(dout))

    def forward(self, x):
        return 0.5 * (self.net(x) + self.out_sign * self.net(self.in_sign * x + self.in_shift))


class GridNet(nn.Module):
    """The mlp on the flat input, plus a CNN over a GH x GW raster of the players and the ball (team frame, read from
    the first 2n player blocks and the ball of the observation) with coordinate channels."""
    GH, GW = 10, 16

    def __init__(self, din: int, team_size: int, hidden, out_dim: int, out_std: float):
        super().__init__()
        self.n = team_size
        self.conv = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                                  nn.Flatten(), layer(32 * (self.GH // 2) * (self.GW // 2), 128), nn.Tanh())
        self.trunk = mlp(din + 128, hidden, out_dim, out_std)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, self.GH), torch.linspace(-1, 1, self.GW), indexing="ij")
        self.register_buffer("coords", torch.stack([xs, ys]))
        self.register_buffer("raw_mean", torch.zeros(din))
        self.register_buffer("raw_std", torch.ones(din))  # undo the input normalisation to read positions

    def forward(self, x):
        lead, n, F = x.shape[:-1], self.n, PLAYER_FEATURES
        flat = x.reshape(-1, x.shape[-1])
        raw = flat * self.raw_std + self.raw_mean
        pts = torch.cat([raw[:, : 2 * n * F].reshape(-1, 2 * n, F)[..., :2], raw[:, None, 2 * n * F : 2 * n * F + 2]], 1)
        cx = ((pts[..., 0] + 1) / 2 * self.GW).long().clamp(0, self.GW - 1)
        cy = ((pts[..., 1] + 1) / 2 * self.GH).long().clamp(0, self.GH - 1)
        kind = torch.tensor([0] + [1] * (n - 1) + [2] * n + [3], device=x.device)  # self, mates, opponents, ball
        img = torch.zeros(len(flat), 4, self.GH * self.GW, device=x.device, dtype=flat.dtype)
        img.view(len(flat), -1).index_put_((torch.arange(len(flat), device=x.device)[:, None], kind * self.GH * self.GW + cy * self.GW + cx),
                                           torch.ones_like(cx, dtype=flat.dtype), accumulate=True)
        img = torch.cat([img.view(-1, 4, self.GH, self.GW), self.coords.expand(len(flat), -1, -1, -1)], 1)
        return self.trunk(torch.cat([flat, self.conv(img)], -1)).reshape(*lead, -1)


class EntityNet(nn.Module):
    def __init__(self, out_dim: int, width: int = 64, heads: int = 4, layers: int = 1, out_std: float = 0.01,
                 extra_dim: int = EXTRA_FEATURES - 4):
        super().__init__()
        self.embed = nn.Sequential(layer(PLAYER_FEATURES + 3 + 4, width), nn.Tanh(), layer(width, width))
        self.index = nn.Embedding(MAX_PLAYERS, width)
        nn.init.normal_(self.index.weight, std=0.1)
        self.extra = nn.Sequential(layer(extra_dim, width), nn.Tanh())  # extras after the ball, rule features included
        self.blocks = nn.ModuleList(Attention(width, heads) for _ in range(layers))
        self.head = mlp(5 * width, [256], out_dim, out_std)

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):  # memory-bound: bf16 is ~3x faster
            return self._forward(x).float()

    def _forward(self, x):
        lead, D = x.shape[:-1], x.shape[-1] - MAX_PLAYERS
        n = (D - 4 - self.extra[0].in_features) // (2 * PLAYER_FEATURES)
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
    elif ckpt.get("arch") == "grid":
        net = GridNet(ckpt["obs_dim"], ckpt["team_size"], ckpt["hidden"], ckpt["act_dim"], 0.01)
    else:
        net = mlp(ckpt["obs_dim"], ckpt["hidden"], ckpt["act_dim"], 0.01)
    if ckpt.get("mirror"):
        net = Mirror(net, ckpt["obs_dim"], ckpt["act_dim"])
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


# hybrid kick: the actor outputs [forward, lateral, turn, kick logit, kick power, kick angle]; the kick is a Bernoulli
# decision (a parameterized action, Hausknecht & Stone 2016), power and angle Gaussians that only matter when it kicks.
# Kick terms are masked out of the likelihood when the player cannot kick (Huang & Ontanon 2020): an action component
# without effect adds only zero-mean noise to the policy gradient.
HYBRID_DIM = 6


def hybrid_out_sign(flip_act):
    """Mirror output signs of the hybrid head from the env action's (5,): logit and power are invariant."""
    one = flip_act[:1] * 0 + 1
    return torch.cat([flip_act[:3], one, one, flip_act[4:5]])


def hybrid_sample(dist):
    """(..., 6) sample: Gaussian move and kick parameters, Bernoulli(sigmoid(logit)) kick decision in slot 3."""
    a = dist.sample()
    k = torch.bernoulli(torch.sigmoid(dist.mean[..., 3]))
    return torch.cat([a[..., :3], k[..., None], a[..., 4:]], -1)


def hybrid_log_prob(dist, act, mask):
    """log pi(act): move terms always; kick decision where mask (the player can kick), power and angle where it kicked."""
    lp = dist.log_prob(act)
    logit, k = dist.mean[..., 3], act[..., 3]
    lk = k * nn.functional.logsigmoid(logit) + (1 - k) * nn.functional.logsigmoid(-logit)
    return lp[..., :3].sum(-1) + mask * (lk + k * (lp[..., 4] + lp[..., 5]))


def hybrid_to_env(act):
    """(..., 6) -> env action (..., 5): power where it kicks (at least a touch), -1 (no kick) otherwise."""
    power = torch.where(act[..., 3] > 0.5, act[..., 4].clamp(0.05, 1.0), -1.0)
    return torch.cat([act[..., :3], power[..., None], act[..., 5:6]], -1).clamp(-1, 1)

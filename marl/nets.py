"""Policy networks and their input encodings.

mlp:     flat observation, normalised by running statistics, plus a one-hot player index (fixed team size).
mirror:  any net made exactly left-right symmetric: f(x) = (g(x) + S g(Mx)) / 2, M and S the sign flips of the
         pitch mirror on the (normalised) input and the output.
entity:  tokens for self, each teammate, each opponent and the ball, a transformer layer over them, then pooled
         per group. The same weights play any team size; the player index is a learned embedding (up to MAX_PLAYERS).
"""
import numpy as np
import torch
import torch.nn as nn

from env.environment import EXTRA_FEATURES, PLAYER_FEATURES
from gameai.features import geometry_features
from rl.common.nets import layer, tanh_mlp as mlp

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
        kind = torch.cat([x.new_zeros(1), x.new_ones(n - 1), x.new_full((n,), 2), x.new_full((1,), 3)]).long()  # graph-safe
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


def motor_command(a: torch.Tensor) -> torch.Tensor:
    """Kick-trigger actions (..., 6) [forward, lateral, turn, trigger, kick angle, power] -> the game's (..., 5): the
    ball is kicked when the trigger is positive, at power (a5 + 1) / 2, so keeping the ball does not pull the power down."""
    a = a.clamp(-1, 1)
    power = torch.where(a[..., 3] > 0, ((a[..., 5] + 1) / 2).clamp(min=0.05), -1.0)
    return torch.stack([a[..., 0], a[..., 1], a[..., 2], power, a[..., 4]], -1)


def direction_heads(checkpoint: dict) -> int:
    """Direction means of a macro-action actor: one per directed choice (move, dribble, shoot) or one shared."""
    return 3 if checkpoint["per_choice_directions"] else 1


def build_actor(ckpt: dict) -> nn.Module:
    if ckpt["actions"] == "macro":
        net = MacroNet(ckpt["obs_dim"], ckpt["hidden"], ckpt["team_size"], heads=direction_heads(ckpt))
    elif ckpt["arch"] == "entity":
        net = EntityNet(ckpt["act_dim"], **ckpt["net"])
    else:
        net = mlp(ckpt["obs_dim"], ckpt["hidden"], ckpt["act_dim"], 0.01)
    if ckpt["mirror"]:
        net = Mirror(net, ckpt["obs_dim"], ckpt["out_dim"])
    net.load_state_dict(ckpt["actor"])
    return net.eval()


def widen(sd: dict, old: int, new: int) -> dict:
    """A state dict with its input grown from old to new features: zero weight columns for them, mirror sign +1."""
    out = {}
    for k, v in sd.items():
        if v.dim() == 2 and v.shape[1] == old:
            v = torch.cat([v, v.new_zeros(v.shape[0], new - old)], 1)
        elif k.endswith(("in_sign", "in_shift")) and v.shape == (old,):
            v = torch.cat([v, (v.new_ones if k.endswith("in_sign") else v.new_zeros)(new - old)])
        out[k] = v
    return out


def encoder(ckpt: dict, device="cpu", match=None):
    """Raw team observations (..., n, D) -> network input, as the checkpoint was trained (geometry features need match)."""
    if ckpt["arch"] == "entity":
        def enc(obs):
            n = obs.shape[-2]
            return torch.cat([obs, torch.eye(n, MAX_PLAYERS, device=obs.device).expand(*obs.shape[:-1], MAX_PLAYERS)], -1)
        return enc
    t = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device)
    mean, std = t(ckpt["obs_rms"]["mean"]), t(np.sqrt(ckpt["obs_rms"]["var"] + 1e-8))

    def enc(obs):
        x = ((obs - mean) / std).clamp(-10, 10)
        n = obs.shape[-2]
        x = torch.cat([x, torch.eye(n, device=obs.device).expand(*obs.shape[:-1], n)], -1)  # player index
        if ckpt["geometry_features"]:
            x = torch.cat([x, geometry_features(match, obs.reshape(-1, *obs.shape[-2:])).reshape(*obs.shape[:-1], -1)], -1)
        return x
    return enc


# macro-actions (gameai.controller): a categorical choice of move / get ball / dribble / shoot / pass to teammate m,
# the pass choices scored by one pointer over the teammates' observation slices (any team size), and a Gaussian
# (tx, ty) direction used by move and dribble only (masked out of the likelihood otherwise).
N_FIXED_CHOICES = 4


class MacroNet(nn.Module):
    def __init__(self, din: int, hidden, n: int, out_std: float = 0.01, heads: int = 1):
        super().__init__()
        self.n = n
        trunk, i = [], din
        for h in hidden:
            trunk += [layer(i, h), nn.Tanh()]
            i = h
        self.trunk = nn.Sequential(*trunk)
        self.fixed = layer(i, N_FIXED_CHOICES, out_std)
        self.mean = layer(i, 2 * heads, out_std)  # heads 3: a (tx, ty) mean per directed choice (move, dribble, shoot)
        self.score = nn.Sequential(layer(i + PLAYER_FEATURES, 64), nn.Tanh(), layer(64, 1, out_std))

    def forward(self, x):
        h = self.trunk(x)
        mates = x[..., PLAYER_FEATURES : self.n * PLAYER_FEATURES].unflatten(-1, (self.n - 1, PLAYER_FEATURES))
        s = self.score(torch.cat([h.unsqueeze(-2).expand(*h.shape[:-1], self.n - 1, h.shape[-1]), mates], -1)).squeeze(-1)
        return torch.cat([self.fixed(h), s, self.mean(h)], -1)


def macro_out_sign(n, device=None, heads=1):
    """Mirror signs of MacroNet's output: logits invariant, tx invariant, ty flips."""
    return torch.tensor([1.0] * (N_FIXED_CHOICES + n - 1) + [1.0, -1.0] * heads, device=device)


def macro_out_dim(n, heads=1):
    return N_FIXED_CHOICES + n - 1 + 2 * heads


def split_direction_heads(sd: dict, heads: int, zero_shot: bool = False) -> dict:
    """A MacroNet state dict (plain or Mirror) grown from one shared mean to `heads` (3) with the same policy: the mean is
    copied to move / dribble / shoot. zero_shot: the shoot mean starts at 0 (a residual shot then starts as the
    scripted one)."""
    out = {}
    for k, v in sd.items():
        if k.endswith(("mean.weight", "mean.bias")):
            h0 = v.shape[0] // 2
            if h0 == 1:
                v = v.repeat(heads, *[1] * (v.dim() - 1))
                if zero_shot:
                    v[4:6] = 0.0
        elif k.endswith("out_sign"):  # logits, then a (1, -1) pair per head
            extra = heads - next(m.shape[0] // 2 for j, m in sd.items() if j.endswith("mean.bias"))
            v = torch.cat([v, v[-2:].repeat(extra)]) if extra > 0 else v
        out[k] = v
    return out


class MacroDist:
    """Categorical choice x masked Gaussian direction. Actions are (..., 3): [choice, tx, ty]."""
    def __init__(self, out, log_std, shot=False, heads=1):
        self.logits, self.shot, self.heads = out[..., : -2 * heads].float(), shot, heads  # shot: SHOOT is directed
        self.mus = out[..., -2 * heads :].float().unflatten(-1, (heads, 2))
        self.std = log_std.clamp(-5, 1).exp().expand_as(self.mus[..., 0, :])

    def _mu(self, c):
        """The direction mean of choice c: one shared mean, or move / dribble / shoot each its own."""
        if self.heads == 1:
            return self.mus[..., 0, :]
        h = torch.where(c == 2, 1, torch.where(c == 3, 2, 0))
        return self.mus.gather(-2, h[..., None, None].expand(*h.shape, 1, 2))[..., 0, :]

    def sample(self):
        g = -torch.log(-torch.log(torch.rand_like(self.logits).clamp(1e-9, 1 - 1e-9)))  # Gumbel-max: graph-safe
        c = (self.logits + g).argmax(-1)
        mu = self._mu(c)
        return torch.cat([c[..., None].float(), mu + self.std * torch.randn_like(mu)], -1)

    def mode(self):
        c = self.logits.argmax(-1)
        return torch.cat([c[..., None].float(), self._mu(c)], -1)

    def choice_entropy(self):
        logp = torch.log_softmax(self.logits, -1)
        return -(logp.exp() * logp).sum(-1)

    def log_prob(self, act):
        """(..., 1) so callers can .sum(-1) as for a Gaussian."""
        c = act[..., 0].long()
        lc = torch.log_softmax(self.logits, -1).gather(-1, c[..., None])[..., 0]
        lt = torch.distributions.Normal(self._mu(c), self.std).log_prob(act[..., 1:]).sum(-1)
        directed = (c == 0) | (c == 2) | ((c == 3) & self.shot)
        return (lc + directed * lt)[..., None]


class MacroAgent(nn.Module):
    def __init__(self, din, hidden, n, log_std_init, shot=False, heads=1):
        super().__init__()
        self.shot, self.heads = shot, heads
        self.actor, self.critic = MacroNet(din, hidden, n, heads=heads), mlp(din, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((2,), log_std_init))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def dist(self, obs):
        return MacroDist(self.actor(obs), self.log_std, self.shot, self.heads)

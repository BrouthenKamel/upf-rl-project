"""Small networks shared by the single-agent learners (rl/) and the self-play league (marl/)."""
import numpy as np
import torch
import torch.nn as nn


def mlp(in_dim, hidden, out_dim, layernorm=False, activation=nn.ReLU):
    """ReLU mlp with default init (SAC, DDPG)."""
    layers = []
    for h in hidden:
        layers += [nn.Linear(in_dim, h)] + ([nn.LayerNorm(h)] if layernorm else []) + [activation()]
        in_dim = h
    return nn.Sequential(*layers, nn.Linear(in_dim, out_dim))


def layer(i, o, std=np.sqrt(2)):
    """Linear layer with orthogonal init (PPO)."""
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.zeros_(l.bias)
    return l


def tanh_mlp(i, hidden, o, out_std):
    """Tanh mlp with orthogonal init and a scaled output layer (PPO actors and critics)."""
    layers = []
    for h in hidden:
        layers += [layer(i, h), nn.Tanh()]
        i = h
    return nn.Sequential(*layers, layer(i, o, out_std))


class Agent(nn.Module):
    """Gaussian actor with a state-independent log-std, and a critic."""

    def __init__(self, obs_dim, act_dim, hidden, log_std_init):
        super().__init__()
        self.actor = tanh_mlp(obs_dim, hidden, act_dim, 0.01)
        self.critic = tanh_mlp(obs_dim, hidden, 1, 1.0)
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

"""Soft Actor-Critic (Haarnoja et al., 2018) with twin critics and automatic entropy tuning."""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.common.nets import mlp
from rl.common.offpolicy import base_parser, train


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, hidden, 2 * act_dim)

    def forward(self, obs, deterministic=False):
        mean, log_std = self.net(obs).chunk(2, -1)
        log_std = -5 + 3.5 * (torch.tanh(log_std) + 1)  # into [-5, 2]
        std = log_std.exp()
        x = mean if deterministic else mean + std * torch.randn_like(mean)
        logp = (-0.5 * ((x - mean) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp -= (2 * (np.log(2) - x - F.softplus(-2 * x))).sum(-1)  # tanh change of variables
        return torch.tanh(x), logp


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden, layernorm):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, hidden, 1, layernorm)
        self.q2 = mlp(obs_dim + act_dim, hidden, 1, layernorm)

    def forward(self, obs, act):
        x = torch.cat([obs, act], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class SAC:
    def __init__(self, obs_dim, act_dim, dev, buf, args):
        self.args, self.buf = args, buf
        self.actor = Actor(obs_dim, act_dim, args.hidden).to(dev)
        self.qf = Critic(obs_dim, act_dim, args.hidden, args.critic_layernorm).to(dev)
        self.qf_target = Critic(obs_dim, act_dim, args.hidden, args.critic_layernorm).to(dev)
        self.qf_target.load_state_dict(self.qf.state_dict())
        self.q_opt = torch.optim.Adam(self.qf.parameters(), lr=args.q_lr, capturable=True)
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=args.policy_lr, capturable=True)
        self.log_alpha = torch.tensor(np.log(args.alpha), device=dev, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=args.q_lr, capturable=True)
        self.target_entropy = -float(act_dim) * args.target_entropy_scale
        self.meta = {"obs_dim": obs_dim, "act_dim": act_dim, "hidden": args.hidden}

    def explore(self, obs):
        return self.actor(obs)[0]

    def act(self, obs):
        return self.actor(obs, deterministic=True)[0]

    def update(self, policy_update):
        a = self.args
        o, act, r, no, d, disc = self.buf.sample(a.batch_size)
        with torch.no_grad():
            na, nlogp = self.actor(no)
            alpha = self.log_alpha.exp()
            target = r + (1 - d) * disc * (torch.min(*self.qf_target(no, na)) - alpha * nlogp)
        q1, q2 = self.qf(o, act)
        qf_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.q_opt.zero_grad(set_to_none=False)
        qf_loss.backward()
        self.q_opt.step()
        out = {"loss/qf": qf_loss.detach(), "q/mean": q1.detach().mean(), "q/max": q1.detach().max(),
               "q/target_mean": target.mean()}
        if policy_update:
            pa, logp = self.actor(o)
            actor_loss = (alpha * logp - torch.min(*self.qf(o, pa))).mean()
            self.a_opt.zero_grad(set_to_none=False)
            actor_loss.backward()
            self.a_opt.step()
            if a.autotune:
                alpha_loss = -(self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
                self.alpha_opt.zero_grad(set_to_none=False)
                alpha_loss.backward()
                self.alpha_opt.step()
            out.update({"loss/actor": actor_loss.detach(), "policy/alpha": alpha, "policy/entropy": -logp.detach().mean(),
                        "policy/saturation": (pa.detach().abs() > 0.99).float().mean()})
        with torch.no_grad():
            torch._foreach_lerp_(list(self.qf_target.parameters()), list(self.qf.parameters()), a.tau)
        return out

    def checkpoint(self):
        return {"actor": self.actor.state_dict(), **self.meta}


def parse():
    p = base_parser()
    p.add_argument("--q-lr", type=float, default=3e-4)
    p.add_argument("--policy-lr", type=float, default=3e-4)
    p.add_argument("--autotune", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--alpha", type=float, default=0.2, help="initial (or fixed, with --no-autotune) temperature")
    p.add_argument("--target-entropy-scale", type=float, default=1.0, help="target entropy = -scale * act_dim")
    return p.parse_args()


if __name__ == "__main__":
    train(parse(), "sac", SAC)

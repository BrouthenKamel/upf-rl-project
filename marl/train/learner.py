"""The PPO learner shared by all players of the learning team, and the running statistics it normalises with."""
import torch
import torch.nn as nn

from marl.nets import EntityAgent, MacroAgent, Mirror, macro_out_dim
from rl.common.nets import Agent


class RunningStats:
    """Running mean and variance over the first axis (parallel Welford)."""

    def __init__(self, shape, device):
        self.mean, self.var, self.count = torch.zeros(shape, device=device), torch.ones(shape, device=device), 1e-4

    def update(self, x):
        n, batch_mean, batch_var = x.shape[0], x.mean(0), x.var(0)
        delta, total = batch_mean - self.mean, self.count + n
        self.mean = self.mean + delta * n / total
        self.var = (self.var * self.count + batch_var * n + delta ** 2 * self.count * n / total) / total
        self.count = total

    def state(self, as_numpy=False) -> dict:
        if as_numpy:
            return {"mean": self.mean.cpu().double().numpy(), "var": self.var.cpu().double().numpy(), "count": float(self.count)}
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count)}

    def load(self, state: dict, max_count: float = 1e5):
        device = self.mean.device
        self.mean, self.var = (torch.as_tensor(state[k], dtype=torch.float32, device=device) for k in ("mean", "var"))
        self.count = min(state["count"], max_count)


def direction_heads(args) -> int:
    return 3 if args.per_choice_directions else 1


def build_agent(args, din: int) -> nn.Module:
    """Actor, critic and action noise for the chosen action space and architecture."""
    if args.arch == "entity":
        extra = {"width": args.width, "layers": args.layers, "extra_dim": args.extra_dim}
        return EntityAgent(args.act_dim, args.log_std_init, **extra)
    if args.actions == "macro":
        heads = direction_heads(args)
        agent = MacroAgent(din, args.hidden, args.team_size, args.log_std_init, args.shot != "scripted", heads)
        out_dim = macro_out_dim(args.team_size, heads)
    else:
        agent, out_dim = Agent(din, args.act_dim, args.hidden, args.log_std_init), args.act_dim
    if args.mirror:
        agent.actor, agent.critic = Mirror(agent.actor, din, out_dim), Mirror(agent.critic, din, 1)
    return agent


class Learner:
    def __init__(self, args, din, device):
        self.args = args
        self.agent = build_agent(args, din).to(device)
        cuda = next(self.agent.parameters()).is_cuda
        self.opt = torch.optim.Adam(self.agent.parameters(), lr=args.lr, eps=1e-5, fused=cuda)
        self.skipped = 0  # updates dropped for a non-finite gradient
        self.min_log_std = torch.full_like(self.agent.log_std.data, args.min_log_std)
        if args.actions == "motor" and args.min_kick_log_std is not None:
            self.min_log_std[3:] = args.min_kick_log_std  # the kick commands: power / trigger, angle (and power)
        self.amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16 and cuda)
        self.loss = torch.compile(self._loss, dynamic=True) if args.compile and cuda else self._loss

    def _loss(self, obs, act, logp, adv, ret):
        a = self.args
        with self.amp:
            dist, value = self.agent.dist(obs), self.agent.value(obs)
        logratio = (dist.log_prob(act).sum(-1) - logp).clamp(-20, 20)
        ratio = logratio.exp()
        mu = adv.mean()
        adv = (adv - mu) / (((adv - mu) ** 2).mean().sqrt() + 1e-8)
        policy_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - a.clip_coef, 1 + a.clip_coef)).mean()
        value_loss = 0.5 * ((value.float() - ret) ** 2).mean()
        kl, clipfrac = ((ratio - 1) - logratio).mean(), (((ratio - 1).abs() > a.clip_coef).float()).mean()
        entropy = dist.choice_entropy().mean() if a.actions == "macro" else torch.zeros((), device=obs.device)
        loss = policy_loss + a.vf_coef * value_loss - a.choice_entropy_coef * entropy
        return loss, torch.stack([policy_loss, value_loss, kl, clipfrac, entropy]).detach()

    def update(self, obs, act, logp, adv, ret, train_actor=True) -> dict:
        a, stats = self.args, []
        for _ in range(a.update_epochs):
            perm = torch.randperm(len(obs), device=obs.device)
            for s in range(0, len(obs), a.minibatch_size):
                i = perm[s : s + a.minibatch_size]
                loss, st = self.loss(obs[i], act[i], logp[i], adv[i], ret[i])
                self.opt.zero_grad()
                loss.backward()
                if not train_actor:  # critic warm-up: Adam skips parameters without gradients
                    for q in [*self.agent.actor.parameters(), self.agent.log_std]:
                        q.grad = None
                grad_norm = nn.utils.clip_grad_norm_(self.agent.parameters(), a.max_grad_norm)
                if not torch.isfinite(grad_norm):  # drop a non-finite step instead of poisoning the weights
                    self.skipped += 1
                    continue
                self.opt.step()
                self.agent.log_std.data.clamp_(min=self.min_log_std)
                stats.append(st)
        s = torch.stack(stats).mean(0).tolist() if stats else [0.0] * 5
        out = {"policy": s[0], "value": s[1], "approx_kl": s[2], "clipfrac": s[3],
               "action_std": self.agent.log_std.clamp(-5, 1).exp().mean().item()}
        return {**out, "choice_entropy": s[4]} if a.actions == "macro" else out


def gae(rewards, values, dones, next_value, gamma, lam):
    """Generalized advantage estimates and returns. rewards, values (T, K, 2, Eb, n), dones (T, K, Eb)."""
    adv, last = torch.zeros_like(rewards), 0
    for t in reversed(range(len(rewards))):
        nv = next_value if t == len(rewards) - 1 else values[t + 1]
        live = (1 - dones[t])[:, None, :, None]
        delta = rewards[t] + gamma * nv * live - values[t]
        last = adv[t] = delta + gamma * lam * live * last
    return adv, adv + values

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from rl.common.envs import make_env
from rl.common.transfer import load_padded
from rl.common.evaluate import evaluate
from rl.common.logger import EpisodeTracker, Logger, seed_everything
from rl.common.vec import make_vec_env, real_next_obs


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="gym:Pendulum-v1")
    p.add_argument("--env-kwargs", default="{}", help="JSON dict forwarded to make_env")
    p.add_argument("--init", default=None, help="checkpoint to warm-start actor, log std and obs stats from")
    p.add_argument("--critic-warmup", type=int, default=0, help="initial iterations with value-only updates")
    p.add_argument("--init-log-std", type=float, default=None, help="override the warm-started log std (re-open exploration)")
    p.add_argument("--eval-env-kwargs", default=None, help="JSON dict for evaluation envs (default: --env-kwargs)")
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="run")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anneal-lr", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--clip-vloss", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--log-std-init", type=float, default=-0.5)
    p.add_argument("--norm-obs", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--norm-reward", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--eval-episodes", type=int, default=50)
    return p.parse_args()


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x):
        n, bm, bv = len(x), x.mean(0), x.var(0)
        d, tot = bm - self.mean, self.count + n
        self.mean = self.mean + d * n / tot
        self.var = (self.var * self.count + bv * n + d**2 * self.count * n / tot) / tot
        self.count = tot

    def state(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}


def layer(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.zeros_(l.bias)
    return l


def mlp(i, hidden, o, out_std):
    layers = []
    for h in hidden:
        layers += [layer(i, h), nn.Tanh()]
        i = h
    return nn.Sequential(*layers, layer(i, o, out_std))


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden, log_std_init):
        super().__init__()
        self.actor = mlp(obs_dim, hidden, act_dim, 0.01)
        self.critic = mlp(obs_dim, hidden, 1, 1.0)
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


def main():
    args = parse()
    seed_everything(args.seed)
    dev = torch.device(args.device)
    env_kwargs = json.loads(args.env_kwargs)
    eval_kwargs = env_kwargs if args.eval_env_kwargs is None else json.loads(args.eval_env_kwargs)
    env = make_vec_env([make_env(args.env_id, args.seed + i, **env_kwargs) for i in range(args.num_envs)], args.num_workers)
    obs_dim, act_dim = env.single_observation_space.shape[0], env.single_action_space.shape[0]
    N, T = args.num_envs, args.num_steps
    batch, mb = N * T, N * T // args.num_minibatches

    agent = Agent(obs_dim, act_dim, args.hidden, args.log_std_init).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    obs_rms, ret_rms, ret = RunningMeanStd((obs_dim,)), RunningMeanStd(), np.zeros(N)
    if args.init:
        ckpt = load_padded(args.init, obs_dim)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.log_std.data.copy_(ckpt["log_std"] if args.init_log_std is None else torch.full_like(agent.log_std, args.init_log_std))
        if args.norm_obs:
            obs_rms.mean, obs_rms.var, obs_rms.count = ckpt["obs_rms"]["mean"], ckpt["obs_rms"]["var"], ckpt["obs_rms"]["count"]
    logger, tracker = Logger("ppo", args.run_name, args), EpisodeTracker()

    def norm_obs(o):
        if not args.norm_obs:
            return np.asarray(o, dtype=np.float32)
        return np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10, 10).astype(np.float32)

    def tt(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)

    def act_fn(o):
        with torch.no_grad():
            return agent.actor(tt(norm_obs(o))).cpu().numpy()

    def checkpoint():
        return {"actor": agent.actor.state_dict(), "log_std": agent.log_std.data, "obs_rms": obs_rms.state() if args.norm_obs else None,
                "norm_obs": args.norm_obs, "obs_dim": obs_dim, "act_dim": act_dim, "hidden": args.hidden}

    b_obs = torch.zeros((T, N, obs_dim), device=dev)
    b_act = torch.zeros((T, N, act_dim), device=dev)
    b_logp, b_rew, b_done, b_val = (torch.zeros((T, N), device=dev) for _ in range(4))

    raw, _ = env.reset(seed=args.seed)
    if args.norm_obs:
        obs_rms.update(raw)
    obs = tt(norm_obs(raw))
    step, best, next_eval, next_print, start = 0, -np.inf, args.eval_every, 20_000, time.time()
    n_updates = args.total_timesteps // batch
    for it in range(1, n_updates + 1):
        if args.anneal_lr:
            opt.param_groups[0]["lr"] = (1 - (it - 1) / n_updates) * args.lr
        outside = []
        for t in range(T):
            with torch.no_grad():
                a, logp, v = agent.act(obs)
            b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, a, logp, v
            a_np = a.cpu().numpy()
            outside.append((np.abs(a_np) > 1).mean())
            raw, r, term, trunc, infos = env.step(np.clip(a_np, -1, 1).astype(np.float32))
            done = term | trunc
            if args.norm_obs:
                obs_rms.update(raw)
            if args.norm_reward:
                ret = ret * args.gamma + r
                ret_rms.update(ret)
                ret[done] = 0.0
                r = np.clip(r / np.sqrt(ret_rms.var + 1e-8), -10, 10)
            r = tt(r)
            if trunc.any():  # bootstrap time-limit truncations from the true final obs
                idx = np.flatnonzero(trunc & ~term)
                if len(idx):
                    fin = tt(norm_obs(real_next_obs(raw, infos, done)[idx]))
                    with torch.no_grad():
                        r[idx] += args.gamma * agent.value(fin)
            b_rew[t], b_done[t] = r, tt(done)
            obs = tt(norm_obs(raw))
            tracker.update(infos)
        step += batch

        with torch.no_grad():
            next_val = agent.value(obs)
            adv = torch.zeros_like(b_rew)
            last = 0
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else b_val[t + 1]
                nd = 1 - b_done[t]
                delta = b_rew[t] + args.gamma * nv * nd - b_val[t]
                last = adv[t] = delta + args.gamma * args.gae_lambda * nd * last
            ret_t = adv + b_val
        f_obs, f_act, f_logp = b_obs.reshape(-1, obs_dim), b_act.reshape(-1, act_dim), b_logp.reshape(-1)
        f_adv, f_ret, f_val = adv.reshape(-1), ret_t.reshape(-1), b_val.reshape(-1)

        clipfracs, stop = [], False
        for _ in range(args.update_epochs):
            perm = torch.randperm(batch, device=dev)
            for s in range(0, batch, mb):
                i = perm[s : s + mb]
                d = agent.dist(f_obs[i])
                newlogp, ent = d.log_prob(f_act[i]).sum(-1), d.entropy().sum(-1)
                logratio = newlogp - f_logp[i]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1).abs() > args.clip_coef).float().mean().item())
                a_ = f_adv[i]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg_loss = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                v = agent.value(f_obs[i])
                if args.clip_vloss:
                    vc = f_val[i] + (v - f_val[i]).clamp(-args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max((v - f_ret[i]) ** 2, (vc - f_ret[i]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((v - f_ret[i]) ** 2).mean()
                actor_on = float(it > args.critic_warmup)
                loss = actor_on * (pg_loss - args.ent_coef * ent.mean()) + args.vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                opt.step()
            if args.target_kl is not None and approx_kl.item() > args.target_kl:
                break

        ev_var = 1 - ((f_ret - f_val).var() / (f_ret.var() + 1e-8)).item()
        sps = step / (time.time() - start)
        m = {"loss/policy": pg_loss.item(), "loss/value": v_loss.item(), "loss/entropy": ent.mean().item(), "loss/approx_kl": approx_kl.item(),
             "loss/clipfrac": np.mean(clipfracs), "loss/explained_variance": ev_var, "policy/action_std": agent.log_std.clamp(-5, 1).exp().mean().item(),
             "policy/frac_outside": np.mean(outside), "charts/SPS": sps, "charts/lr": opt.param_groups[0]["lr"]}
        tr = tracker.stats()
        logger.log({**tr, **m}, step)
        if step >= next_print:
            next_print += 20_000
            print(f"step {step} sps {sps:.0f} train_ret {tr.get('train/return', float('nan')):.1f} kl {m['loss/approx_kl']:.4f} ev {ev_var:.2f} std {m['policy/action_std']:.2f}", flush=True)
        if step >= next_eval or it == n_updates:
            next_eval += args.eval_every
            ev = evaluate(act_fn, args.env_id, args.eval_episodes, 10_000, **eval_kwargs)
            logger.log({"eval/return": ev["return"], "eval/success_rate": ev["success_rate"], "eval/length": ev["length"]}, step)
            print(f"  eval@{step}: return {ev['return']:.1f} +- {ev['return_std']:.1f} success {ev['success_rate']:.2f}", flush=True)
            if ev["return"] > best:
                best = ev["return"]
                logger.save(checkpoint(), "model_best.pt")
    logger.save(checkpoint(), "model.pt")
    env.close()
    logger.close()


if __name__ == "__main__":
    main()

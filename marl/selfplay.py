"""N-v-N self-play with shared-parameter PPO and a pool of past policies (fictitious self-play).

One policy controls every player of a side (parameters shared, each player acts on its own team-frame view).
Each environment pits the learner against either its current self (both sides are learner data) or a frozen
snapshot sampled uniformly from the pool (only the learner's side is data). The opponent is re-drawn when an
episode ends. A snapshot of the learner joins the pool every --snapshot-every updates.

python -m marl.selfplay --team-size 3 --run-name sp3_s0
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from gameai.scripted_team import make_scripted_team
from marl.match import head_to_head, make_match_env, neural_actor, neural_team, random_team
from marl.transfer import grow
from marl.vec import MatchVecEnv
from rl.common.logger import Logger, seed_everything
from rl.ppo.train import Agent, RunningMeanStd


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--team-size", type=int, default=3)
    p.add_argument("--run-name", default="selfplay")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=float, default=50e6, help="environment steps (one step moves every player)")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--update-epochs", type=int, default=5)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--log-std-init", type=float, default=-0.5)
    p.add_argument("--min-log-std", type=float, default=-1.6, help="keeps exploration alive under a moving opponent")
    p.add_argument("--agent-ids", action=argparse.BooleanOptionalAction, default=True,
                   help="append a one-hot player index so the shared policy can specialise roles")
    p.add_argument("--p-self", type=float, default=0.5, help="probability an episode is played against the current self")
    p.add_argument("--opponent", default="pool", choices=["pool", "scripted"], help="'scripted': no self-play baseline")
    p.add_argument("--snapshot-every", type=int, default=40)
    p.add_argument("--pool-window", type=int, default=30, help="opponents are drawn from the latest snapshots")
    p.add_argument("--init", default=None, help="checkpoint to start from; a smaller-team one is grown (marl.transfer)")
    p.add_argument("--critic-warmup", type=int, default=0, help="updates that train only the critic (after --init)")
    p.add_argument("--max-hours", type=float, default=None, help="stop (with final save and eval) after this wall time")
    p.add_argument("--p-random-spawn", type=float, default=0.5)
    p.add_argument("--spacing", type=float, default=0.0, help="weight of the teammate-crowding shaping potential")
    p.add_argument("--max-game-time", type=float, default=40.0)
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--eval-games", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse()
    seed_everything(args.seed)
    dev = torch.device(args.device)
    n = args.team_size
    make = lambda: make_match_env(n, args.max_game_time, True, args.p_random_spawn, spacing=args.spacing)
    env = MatchVecEnv(make, args.num_envs, args.num_workers, args.seed)
    probe = make()
    P, D, A = probe.num_players, probe._obs_dim, 5
    E, T = args.num_envs, args.num_steps
    team1 = np.arange(P) >= n
    scripted = make_scripted_team(probe)
    names1 = probe.possible_agents[n:]

    ids = np.eye(n, dtype=np.float32)[np.r_[np.arange(n), np.arange(n)]] if args.agent_ids else np.zeros((P, 0), np.float32)
    Din = D + ids.shape[1]
    agent = Agent(Din, A, args.hidden, args.log_std_init).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    obs_rms, ret_rms, ret = RunningMeanStd((D,)), RunningMeanStd(), np.zeros((E, P))
    if args.init:
        ck = torch.load(args.init, weights_only=False)
        ck = grow(ck, n) if ck["team_size"] != n else ck
        agent.actor.load_state_dict(ck["actor"])
        agent.log_std.data.copy_(ck["log_std"])
        obs_rms.mean, obs_rms.var = ck["obs_rms"]["mean"], ck["obs_rms"]["var"]
        obs_rms.count = min(ck["obs_rms"]["count"], 1e5)  # let statistics of the new players settle quickly
    logger = Logger("marl", args.run_name, args)
    pool_dir = logger.dir / "pool"
    pool_dir.mkdir(exist_ok=True)

    def checkpoint():
        return {"actor": copy.deepcopy(agent.actor).cpu().state_dict(), "log_std": agent.log_std.detach().cpu().clone(),
                "obs_rms": {"mean": obs_rms.mean.copy(), "var": obs_rms.var.copy(), "count": obs_rms.count},
                "obs_dim": Din, "act_dim": A, "hidden": args.hidden, "team_size": n, "agent_ids": args.agent_ids}

    pool = []  # (step, team policy acting stochastically)

    def add_snapshot(step):
        ck = checkpoint()
        torch.save(ck, pool_dir / f"snap_{step:011d}.pt")
        pool.append((step, neural_actor(ck, deterministic=False)))

    def draw_opponent():
        if args.opponent == "scripted":
            return -2
        return -1 if not pool or np.random.rand() < args.p_self else np.random.randint(max(0, len(pool) - args.pool_window), len(pool))

    def norm(o):  # (..., P, D) -> normalised observation with player ids appended
        x = np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10, 10).astype(np.float32)
        return np.concatenate([x, np.broadcast_to(ids, (*o.shape[:-1], ids.shape[1]))], -1)

    def tt(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)

    b_obs = torch.zeros((T, E, P, Din), device=dev)
    b_act = torch.zeros((T, E, P, A), device=dev)
    b_logp, b_val, b_rew, b_mask = (torch.zeros((T, E, P), device=dev) for _ in range(4))
    b_done = torch.zeros((T, E), device=dev)

    raw = env.reset()
    obs_rms.update(raw.reshape(-1, D))
    opp = np.array([draw_opponent() for _ in range(E)])
    add_snapshot(0)
    step, start, episodes = 0, time.time(), []
    n_updates = int(args.total_steps // (E * T))
    for it in range(1, n_updates + 1):
        for t in range(T):
            x = tt(norm(raw))
            with torch.no_grad():
                a, logp, v = agent.act(x)
            a_np = a.cpu().numpy()
            mask = np.ones((E, P), bool)
            for k in np.unique(opp[opp != -1]):  # opponents on team 1
                envs = np.flatnonzero(opp == k)
                mask[np.ix_(envs, team1)] = False
                if k >= 0:
                    a_np[np.ix_(envs, team1)] = pool[k][1](raw[envs][:, team1])
                for e in envs if k == -2 else []:
                    act1 = scripted(dict(zip(names1, raw[e, team1])))
                    a_np[e, team1] = np.stack([act1[nm] for nm in names1])
            b_obs[t], b_act[t], b_logp[t], b_val[t], b_mask[t] = x, tt(a_np), logp, v, tt(mask)

            raw, r, term, trunc, final, ended = env.step(np.clip(a_np, -1, 1).astype(np.float32))
            done = term | trunc
            obs_rms.update(raw.reshape(-1, D))
            ret = ret * args.gamma + r
            ret_rms.update(ret[mask])
            ret[done] = 0.0
            r = tt(np.clip(r / np.sqrt(ret_rms.var + 1e-8), -10, 10))
            if trunc.any():  # bootstrap time-limit truncations from the true final observation
                idx = np.flatnonzero(trunc)
                with torch.no_grad():
                    r[idx] += args.gamma * agent.value(tt(norm(final[idx])))
            b_rew[t], b_done[t] = r, tt(done)
            for e in ended:
                e["opponent"] = int(opp[e["env"]])
                opp[e["env"]] = draw_opponent()
            episodes.extend(ended)
        step += E * T

        with torch.no_grad():
            next_val = agent.value(tt(norm(raw)))
            adv = torch.zeros_like(b_rew)
            last = 0
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else b_val[t + 1]
                nd = (1 - b_done[t])[:, None]
                delta = b_rew[t] + args.gamma * nv * nd - b_val[t]
                last = adv[t] = delta + args.gamma * args.gae_lambda * nd * last
            ret_t = adv + b_val
        keep = b_mask.reshape(-1).bool()
        f_obs, f_act, f_logp = b_obs.reshape(-1, Din)[keep], b_act.reshape(-1, A)[keep], b_logp.reshape(-1)[keep]
        f_adv, f_ret, f_val = adv.reshape(-1)[keep], ret_t.reshape(-1)[keep], b_val.reshape(-1)[keep]
        batch = len(f_obs)

        clipfracs = []
        for _ in range(args.update_epochs):
            perm = torch.randperm(batch, device=dev)
            for s in range(0, batch, args.minibatch_size):
                i = perm[s : s + args.minibatch_size]
                d = agent.dist(f_obs[i])
                newlogp = d.log_prob(f_act[i]).sum(-1)
                logratio = (newlogp - f_logp[i]).clamp(-20, 20)  # guards exp() overflow (an inf loss NaNs every weight)
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1).abs() > args.clip_coef).float().mean().item())
                a_ = (f_adv[i] - f_adv[i].mean()) / (f_adv[i].std() + 1e-8)
                pg_loss = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                v_loss = 0.5 * ((agent.value(f_obs[i]) - f_ret[i]) ** 2).mean()
                opt.zero_grad()
                (pg_loss * (it > args.critic_warmup) + args.vf_coef * v_loss).backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                opt.step()
                agent.log_std.data.clamp_(min=args.min_log_std)

        sps = step / (time.time() - start)
        ev = 1 - ((f_ret - f_val).var() / (f_ret.var() + 1e-8)).item()
        m = {"loss/policy": pg_loss.item(), "loss/value": v_loss.item(), "loss/approx_kl": approx_kl.item(),
             "loss/clipfrac": np.mean(clipfracs), "loss/explained_variance": ev, "charts/SPS": sps, "charts/batch": batch,
             "policy/action_std": agent.log_std.clamp(-5, 1).exp().mean().item(), "charts/pool": len(pool)}
        if episodes:
            sc = np.array([e["score"] for e in episodes])
            vs_pool = [e for e in episodes if e["opponent"] >= 0]
            m.update({"train/goals": sc.sum(1).mean(), "train/length": np.mean([e["length"] for e in episodes]),
                      "train/passes": np.mean([e["passes"] for e in episodes]),
                      "train/turnovers": np.mean([e["turnovers"] for e in episodes])})
            if vs_pool:
                s = np.array([e["score"] for e in vs_pool])
                m["train/win_vs_pool"] = np.mean((s[:, 0] > s[:, 1]) + 0.5 * (s[:, 0] == s[:, 1]))
            episodes = []
        logger.log(m, step)
        if it % args.snapshot_every == 0 and args.opponent == "pool":
            add_snapshot(step)
        out_of_time = args.max_hours is not None and time.time() - start > 3600 * args.max_hours
        if it % args.eval_every == 0 or it == n_updates or out_of_time:
            me = neural_team(checkpoint(), deterministic=False)  # deterministic play makes kickoff games repeat
            vs_s = head_to_head(me, scripted, n, games=args.eval_games, seed=50_000)
            vs_r = head_to_head(me, random_team(), n, games=4, seed=60_000)
            logger.log({**{f"eval/scripted_{k}": v for k, v in vs_s.items()}, "eval/random_score": vs_r["score"],
                        "eval/random_goal_diff": vs_r["goals_for"] - vs_r["goals_against"]}, step)
            logger.save(checkpoint(), "model.pt")
            print(f"step {step / 1e6:.1f}M sps {sps:.0f} batch {batch} | vs scripted W/D/L {vs_s['win']:.2f}/{vs_s['draw']:.2f}/"
                  f"{vs_s['loss']:.2f} goals {vs_s['goals_for']:.1f}-{vs_s['goals_against']:.1f} passes {vs_s['passes']:.1f} | "
                  f"vs random {vs_r['score']:.2f} | train goals {m.get('train/goals', 0):.2f} win_vs_pool "
                  f"{m.get('train/win_vs_pool', float('nan')):.2f} std {m['policy/action_std']:.2f}", flush=True)
        if out_of_time:
            break
    logger.save(checkpoint(), "model.pt")
    env.close()
    logger.close()


if __name__ == "__main__":
    main()

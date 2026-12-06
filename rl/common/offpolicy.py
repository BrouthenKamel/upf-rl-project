"""Shared training loop for off-policy actor-critic methods (SAC, DDPG)."""
import argparse
import json
import time

import numpy as np
import torch
from gymnasium.vector import AutoresetMode, SyncVectorEnv

from rl.common.cudagraph import capture
from rl.common.curriculum import KNOBS, Curriculum
from rl.common.envs import make_env
from rl.common.transfer import load_padded
from rl.common.evaluate import evaluate
from rl.common.logger import EpisodeTracker, Logger, seed_everything
from rl.common.replay import NStepAdder, ReplayBuffer
from rl.common.vec import real_next_obs


def base_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="gym:Pendulum-v1")
    p.add_argument("--env-kwargs", default="{}", help="JSON dict forwarded to make_env")
    p.add_argument("--eval-env-kwargs", default=None, help="JSON dict for evaluation envs (default: --env-kwargs)")
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="run")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cudagraph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--buffer-size", type=int, default=1_000_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--n-step", type=int, default=1)
    p.add_argument("--utd", type=float, default=1.0, help="gradient updates per env transition")
    p.add_argument("--learning-starts", type=int, default=10_000)
    p.add_argument("--init", default=None, help="actor checkpoint to warm-start from (see rl.common.transfer)")
    p.add_argument("--actor-delay", type=int, default=0, help="steps after learning-starts with critic-only updates")
    p.add_argument("--policy-frequency", type=int, default=1)
    p.add_argument("--critic-layernorm", action="store_true")
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--log-every", type=int, default=5_000)
    p.add_argument("--curriculum", type=float, nargs="+", default=None,
                   help="levels to step through, e.g. speeds 0 0.3 0.6 0.85 (see rl.common.curriculum)")
    p.add_argument("--curriculum-knob", choices=list(KNOBS), default="speed", help="what the levels change")
    p.add_argument("--curriculum-threshold", type=float, default=0.7, help="training success rate to move up a level")
    p.add_argument("--curriculum-window", type=int, default=100, help="episodes at a level before it can move up")
    return p


def train(args, algo_name, build):
    """`build(obs_dim, act_dim, device, buffer, args)` returns an object with explore(obs), act(obs) (torch, batched),
    update(policy_update: bool) -> dict[str, tensor] and checkpoint() -> dict."""
    seed_everything(args.seed)
    dev = torch.device(args.device)
    env_kwargs = json.loads(args.env_kwargs)
    eval_kwargs = env_kwargs if args.eval_env_kwargs is None else json.loads(args.eval_env_kwargs)
    env = SyncVectorEnv([make_env(args.env_id, args.seed + i, **env_kwargs) for i in range(args.num_envs)],
                        autoreset_mode=AutoresetMode.SAME_STEP)
    obs_dim, act_dim = env.single_observation_space.shape[0], env.single_action_space.shape[0]
    curriculum = None
    if args.curriculum:
        curriculum = Curriculum(env.envs, args.curriculum, args.curriculum_knob, args.curriculum_threshold,
                                args.curriculum_window)
    buf = ReplayBuffer(args.buffer_size, obs_dim, act_dim, dev)
    adder = NStepAdder(buf, args.num_envs, args.n_step, args.gamma)
    algo = build(obs_dim, act_dim, dev, buf, args)
    if args.init:
        actor = load_padded(args.init, obs_dim)["actor"]
        for name in ("actor", "actor_target"):
            if hasattr(algo, name):
                getattr(algo, name).load_state_dict(actor)
    logger, tracker = Logger(algo_name, args.run_name, args), EpisodeTracker()

    use_graph = args.cudagraph and dev.type == "cuda"
    updaters = {}

    def update(policy_update):
        if policy_update not in updaters:
            fn = lambda: algo.update(policy_update)
            updaters[policy_update] = capture(fn) if use_graph else fn
        return updaters[policy_update]()

    def act_fn(o):
        with torch.no_grad():
            return algo.act(torch.as_tensor(o, dtype=torch.float32, device=dev)).cpu().numpy()

    obs, _ = env.reset(seed=args.seed)
    step, updates, owed, best = 0, 0, 0.0, -np.inf
    next_eval, next_log, start, metrics = args.eval_every, args.log_every, time.time(), {}
    while step < args.total_timesteps:
        if step < args.learning_starts and not args.init:
            act = np.random.uniform(-1, 1, (args.num_envs, act_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                act = algo.explore(torch.as_tensor(obs, dtype=torch.float32, device=dev)).cpu().numpy()
        next_obs, rew, term, trunc, infos = env.step(act)
        adder.add(obs, act, rew, real_next_obs(next_obs, infos, term | trunc), term, trunc)
        tracker.update(infos)
        if curriculum and curriculum.update(infos):
            print(f"  curriculum@{step}: defender {curriculum.knob} -> {curriculum.value}", flush=True)
        if hasattr(algo, "end_episodes") and (term | trunc).any():
            algo.end_episodes(term | trunc)
        obs, step = next_obs, step + args.num_envs

        if step >= args.learning_starts:
            owed += args.utd * args.num_envs
            while owed >= 1:
                owed -= 1
                updates += 1
                policy_update = updates % args.policy_frequency == 0 and step >= args.learning_starts + args.actor_delay
                metrics = update(policy_update)

        if step >= next_log:
            next_log += args.log_every
            sps = step / (time.time() - start)
            scalars = {**tracker.stats(), **{k: v.item() for k, v in metrics.items()}, "charts/SPS": sps,
                       "charts/updates": updates}
            if curriculum:
                scalars[f"curriculum/{curriculum.knob}"] = curriculum.value
            logger.log(scalars, step)
            if step % (4 * args.log_every) < args.num_envs:
                keys = ("train/success_rate", "train/return", "q/mean", "policy/alpha")
                print(f"step {step} sps {sps:.0f} " + " ".join(f"{k.split('/')[1]} {scalars[k]:.3g}" for k in keys if k in scalars), flush=True)
        if step >= next_eval:
            next_eval += args.eval_every
            ev = evaluate(act_fn, args.env_id, args.eval_episodes, 10_000, **eval_kwargs)
            logger.log({"eval/return": ev["return"], "eval/success_rate": ev["success_rate"], "eval/length": ev["length"]}, step)
            print(f"  eval@{step}: return {ev['return']:.2f} success {ev['success_rate']:.2f} len {ev['length']:.0f}", flush=True)
            score = ev["success_rate"] if not np.isnan(ev["success_rate"]) else ev["return"]
            if score >= best:
                best = score
                logger.save(algo.checkpoint(), "model_best.pt")
    logger.save(algo.checkpoint(), "model.pt")
    env.close()
    logger.close()

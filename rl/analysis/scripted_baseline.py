"""Scripted strikers (approach the ball from behind the aim line, then shoot) on the held-out evaluation seeds."""
import argparse

import numpy as np

from env.opponents import CAN_KICK
from rl.common.evaluate import evaluate


def make_striker(aim_offset: float):
    """Uses privileged world state; aims at the goal centre (offset 0) or +-offset alternating per episode."""
    def act_fn_for(env):
        w = env.unwrapped.env.world
        sign = {"s": 1.0}

        def act(obs):
            p, b, ori = w.pos[0], w.ball_pos, w.ori[0]
            target = np.array([w.L + 0.5, w.W / 2 + sign["s"] * aim_offset])
            aim = (target - b) / np.linalg.norm(target - b)
            rot = np.array([[np.cos(ori), np.sin(ori)], [-np.sin(ori), np.cos(ori)]])
            behind = b - aim * 1.6
            go = rot @ (b - p) if np.linalg.norm(behind - p) < 0.8 else rot @ (behind - p)
            move = np.clip(1.5 * go - 0.8 * (rot @ w.vel[0]), -1, 1)
            turn = np.clip(2 * np.arctan2(go[1], go[0]) - 0.5 * w.ang_vel[0], -1, 1)
            k = rot @ aim
            rel = np.arctan2(k[1], k[0])
            kick = 1.0 if obs[CAN_KICK] > 0.5 and abs(rel) < np.pi / 2 else -1.0
            return np.array([move[0], move[1], turn, kick, np.clip(rel / (np.pi / 2), -1, 1)])
        return act, sign
    return act_fn_for


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=123_456)
    p.add_argument("--env-id", default="keeper")
    args = p.parse_args()
    from rl.common.envs import make_env
    from gymnasium.vector import AutoresetMode, SyncVectorEnv
    for name, offset in (("centre", 0.0), ("corners", 3.0)):
        # single env, sequential episodes with the same seeding scheme as rl.common.evaluate (seed + i per env slot)
        succ, lens = [], []
        n_envs = min(16, args.episodes)
        quota = [args.episodes // n_envs + (i < args.episodes % n_envs) for i in range(n_envs)]
        for i in range(n_envs):
            env = make_env(args.env_id, args.seed + i)()
            act, sign = make_striker(offset)(env)
            obs, _ = env.reset(seed=args.seed + i)
            for ep in range(quota[i]):
                sign["s"] = 1.0 if ep % 2 == 0 else -1.0
                done = False
                while not done:
                    obs, _, term, trunc, info = env.step(act(obs))
                    done = term or trunc
                succ.append(info["is_success"])
                lens.append(info["game_time"])
                obs, _ = env.reset()
        succ = np.array(succ, float)
        print(f"scripted-{name}: success {succ.mean():.3f}, mean episode length {np.mean(lens):.1f}s, "
              f"mean time-to-goal {np.mean(np.array(lens)[succ > 0]):.1f}s")


if __name__ == "__main__":
    main()

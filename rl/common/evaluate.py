import numpy as np
from gymnasium.vector import AutoresetMode, SyncVectorEnv

from rl.common.envs import make_env


def evaluate(act_fn, env_id, n_episodes, seed, **env_kwargs):
    """Run `act_fn(obs[n, obs_dim]) -> actions in [-1, 1]` for n_episodes with fixed seeds (seed+i).
    Each env runs a fixed episode quota so results do not depend on episode lengths."""
    n_envs = min(16, n_episodes)
    quota = [n_episodes // n_envs + (i < n_episodes % n_envs) for i in range(n_envs)]
    env = SyncVectorEnv([make_env(env_id, seed + i, **env_kwargs) for i in range(n_envs)], autoreset_mode=AutoresetMode.SAME_STEP)
    obs, _ = env.reset(seed=seed)
    done_count = [0] * n_envs
    rets, lens, succ = [], [], []
    while any(d < q for d, q in zip(done_count, quota)):
        obs, _, term, trunc, infos = env.step(np.clip(act_fn(obs), -1.0, 1.0))
        fi = infos.get("final_info")
        if fi is None:
            continue
        for i in np.flatnonzero(infos["_final_info"]):
            if done_count[i] >= quota[i]:
                continue
            done_count[i] += 1
            rets.append(fi["episode"]["r"][i])
            lens.append(fi["episode"]["l"][i])
            if "is_success" in fi:
                succ.append(float(fi["is_success"][i]))
    env.close()
    return {
        "return": float(np.mean(rets)),
        "return_std": float(np.std(rets)),
        "length": float(np.mean(lens)),
        "success_rate": float(np.mean(succ)) if succ else float("nan"),
        "goal_length": float(np.mean(np.array(lens)[np.array(succ) > 0])) if succ and max(succ) > 0 else float("nan"),
    }

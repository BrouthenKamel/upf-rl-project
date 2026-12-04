import multiprocessing as mp

import cloudpickle
import numpy as np
from gymnasium.vector import AutoresetMode, SyncVectorEnv


def _worker(pipe, fns_bytes):
    env = SyncVectorEnv(cloudpickle.loads(fns_bytes), autoreset_mode=AutoresetMode.SAME_STEP)
    try:
        while True:
            cmd, data = pipe.recv()
            if cmd == "reset":
                pipe.send(env.reset(seed=data))
            elif cmd == "step":
                pipe.send(env.step(data))
            else:
                break
    finally:
        env.close()
        pipe.close()


def _merge(infos: list, sizes: list):
    """Merge per-worker info dicts. Layout (SAME_STEP): arrays of length n_envs per key with a
    boolean `_key` mask; `final_obs` is an object array; `final_info` is a nested dict of the same
    form (e.g. final_info["episode"]["r"], final_info["is_success"]). Workers lacking a key get
    masked-out filler."""
    out = {}
    for key in dict.fromkeys(k for i in infos for k in i):
        parts = [i.get(key) for i in infos]
        ref = next(p for p in parts if p is not None)
        if isinstance(ref, dict):
            sub = [p if p is not None else {} for p in parts]
            out[key] = _merge(sub, sizes)
            continue
        filled = []
        for p, n in zip(parts, sizes):
            if p is None:
                p = np.full(n, None, dtype=object) if ref.dtype == object else np.zeros((n, *ref.shape[1:]), ref.dtype)
            filled.append(p)
        out[key] = np.concatenate(filled)
    return out


class SubprocVecEnv:
    def __init__(self, env_fns, num_workers):
        chunks = [c for c in np.array_split(np.arange(len(env_fns)), num_workers) if len(c)]
        self.sizes = [len(c) for c in chunks]
        self.num_envs = len(env_fns)
        ctx = mp.get_context("forkserver")
        self.pipes, self.procs = [], []
        for c in chunks:
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, cloudpickle.dumps([env_fns[i] for i in c])), daemon=True)
            p.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(p)
        probe = env_fns[0]()
        self.single_observation_space, self.single_action_space = probe.observation_space, probe.action_space
        probe.close()

    def _gather(self):
        return [p.recv() for p in self.pipes]

    def reset(self, seed=None):
        off = 0
        for p, n in zip(self.pipes, self.sizes):
            p.send(("reset", None if seed is None else seed + off))
            off += n
        res = self._gather()
        return np.concatenate([r[0] for r in res]), _merge([r[1] for r in res], self.sizes)

    def step(self, actions):
        off = 0
        for p, n in zip(self.pipes, self.sizes):
            p.send(("step", actions[off : off + n]))
            off += n
        res = self._gather()
        obs, rew, term, trunc = (np.concatenate([r[i] for r in res]) for i in range(4))
        return obs, rew, term, trunc, _merge([r[4] for r in res], self.sizes)

    def close(self):
        for p in self.pipes:
            try:
                p.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def make_vec_env(env_fns, num_workers):
    if num_workers <= 1:
        return SyncVectorEnv(env_fns, autoreset_mode=AutoresetMode.SAME_STEP)
    return SubprocVecEnv(env_fns, num_workers)


def real_next_obs(next_obs, infos, done):
    """Replace autoreset obs by the true final obs where an episode ended."""
    if not done.any():
        return next_obs
    out = next_obs.copy()
    idx = np.flatnonzero(infos["_final_obs"])
    out[idx] = np.stack(infos["final_obs"][idx])
    return out

"""Batched N-v-N matches in subprocesses. Arrays are (envs, players, ...), players in env.possible_agents order
(team 0 then team 1). Episodes auto-reset in the same step; the true final observation is returned separately."""
import multiprocessing as mp

import cloudpickle
import numpy as np


def _run(env, actions, names):
    obs, rew, term, trunc, _ = env.step(dict(zip(names, actions)))
    done = any(term.values()) or any(trunc.values())
    rew = np.array([rew[n] for n in names], np.float32)
    o = np.stack([obs[n] for n in names])
    return o, rew, any(term.values()), done


def _worker(pipe, make_bytes, n_envs, seed):
    make = cloudpickle.loads(make_bytes)
    envs = [make() for _ in range(n_envs)]
    names = envs[0].possible_agents
    stats = [_Stats() for _ in envs]
    try:
        while True:
            cmd, data = pipe.recv()
            if cmd == "reset":
                obs = [np.stack(list(e.reset(seed=seed + i)[0].values())) for i, e in enumerate(envs)]
                pipe.send(np.stack(obs))
            elif cmd == "step":
                out_obs, out_rew, out_term, out_trunc, final, ended = [], [], [], [], [], []
                for i, (e, a) in enumerate(zip(envs, data)):
                    o, r, term, done = _run(e, a, names)
                    stats[i].update(e)
                    fin = np.zeros_like(o)
                    if done:
                        fin = o
                        ended.append({"env": i, **stats[i].result(e)})
                        stats[i] = _Stats()
                        o = np.stack(list(e.reset()[0].values()))
                    out_obs.append(o), out_rew.append(r), out_term.append(term), out_trunc.append(done and not term)
                    final.append(fin)
                pipe.send((np.stack(out_obs), np.stack(out_rew), np.array(out_term), np.array(out_trunc), np.stack(final), ended))
            else:
                break
    finally:
        pipe.close()


class _Stats:
    """Per-episode passes (consecutive touches by teammates) and turnovers, by team."""

    def __init__(self):
        self.passes, self.turnovers, self.last, self.steps = np.zeros(2, int), np.zeros(2, int), None, 0

    def update(self, env):
        self.steps += 1
        t = env.game_state.last_toucher
        if t is not None and self.last is not None and t != self.last:
            (self.passes if env.teams[t] == env.teams[self.last] else self.turnovers)[env.teams[self.last]] += 1
        self.last = t if t is not None else self.last

    def result(self, env):
        return {"score": list(env.game_state.score), "passes": self.passes.sum(), "turnovers": self.turnovers.sum(),
                "length": self.steps}


class MatchVecEnv:
    def __init__(self, make, num_envs: int, num_workers: int, seed: int = 0):
        sizes = [len(c) for c in np.array_split(np.arange(num_envs), num_workers) if len(c)]
        ctx = mp.get_context("forkserver")
        self.pipes, self.procs, self.offsets = [], [], np.cumsum([0] + sizes[:-1])
        for k, n in enumerate(sizes):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, cloudpickle.dumps(make), n, seed + 1000 * k), daemon=True)
            p.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(p)
        self.sizes, self.num_envs = sizes, num_envs

    def reset(self):
        for p in self.pipes:
            p.send(("reset", None))
        return np.concatenate([p.recv() for p in self.pipes])

    def step(self, actions):
        for p, o, n in zip(self.pipes, self.offsets, self.sizes):
            p.send(("step", actions[o : o + n]))
        res = [p.recv() for p in self.pipes]
        ended = [{**e, "env": e["env"] + o} for r, o in zip(res, self.offsets) for e in r[5]]
        return (*(np.concatenate([r[i] for r in res]) for i in range(5)), ended)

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

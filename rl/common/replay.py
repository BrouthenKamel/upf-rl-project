from collections import deque

import numpy as np
import torch


class ReplayBuffer:
    """Device-resident ring buffer of (obs, act, n-step return, next_obs, terminated, gamma^n).

    `sample` draws indices on the device with no host sync, so it can live inside a CUDA graph.
    """

    def __init__(self, size, obs_dim, act_dim, device):
        self.size, self.device, self.pos, self.len = size, device, 0, 0
        z = lambda *shape: torch.zeros(size, *shape, device=device)
        self.obs, self.next_obs, self.act = z(obs_dim), z(obs_dim), z(act_dim)
        self.rew, self.term, self.disc = z(), z(), z()
        self.len_t = torch.zeros((), device=device)

    def __len__(self):
        return self.len

    def add_batch(self, obs, act, rew, next_obs, term, disc):
        n = len(rew)
        idx = torch.as_tensor((self.pos + np.arange(n)) % self.size, device=self.device)
        for dst, src in ((self.obs, obs), (self.act, act), (self.rew, rew), (self.next_obs, next_obs),
                         (self.term, term), (self.disc, disc)):
            dst[idx] = torch.as_tensor(np.asarray(src, dtype=np.float32), device=self.device)
        self.pos = (self.pos + n) % self.size
        self.len = min(self.len + n, self.size)
        self.len_t.fill_(self.len)

    def sample(self, batch_size):
        idx = (torch.rand(batch_size, device=self.device) * self.len_t).long()
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.term[idx], self.disc[idx]


class NStepAdder:
    """Per-env n-step returns. Termination flushes with term=1 (no bootstrap); truncation flushes with
    term=0 and the true final obs as next_obs (bootstrap)."""

    def __init__(self, buffer, num_envs, n_step, gamma):
        self.buf, self.n, self.gamma = buffer, n_step, gamma
        self.q = [deque() for _ in range(num_envs)]

    def add(self, obs, act, rew, next_obs, term, trunc):
        """`next_obs` must be the true next obs (final obs on episode end)."""
        out = []

        def emit(q, nxt, t):
            ret = sum(self.gamma ** k * x[2] for k, x in enumerate(q))
            out.append((q[0][0], q[0][1], ret, nxt, float(t), self.gamma ** len(q)))

        for e, q in enumerate(self.q):
            q.append((obs[e], act[e], rew[e]))
            if term[e] or trunc[e]:
                while q:
                    emit(q, next_obs[e], term[e])
                    q.popleft()
            elif len(q) == self.n:
                emit(q, next_obs[e], False)
                q.popleft()
        if out:
            self.buf.add_batch(*map(np.stack, zip(*out)))

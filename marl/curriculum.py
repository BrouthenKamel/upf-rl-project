"""Drill curriculum: a teacher choosing which drill (env.scenarios) each drill game restarts from, by learning progress:
|fast EMA - slow EMA| of the drill's outcome (attacker goal rate minus defender goal rate), proportional and mixed with
eps uniform (ALP-GMM / PLR style)."""
import numpy as np
import torch

from env.scenarios import make_bank


class Teacher:
    def __init__(self, match, names, per_task, eps=0.2, fast=0.1, slow=0.02, seed=0):
        self.match, self.names, self.per_task, self.eps = match, names, per_task, eps
        self.a_fast, self.a_slow = fast, slow
        self.g = torch.Generator(device=match.dev).manual_seed(seed)
        self.K = len(names)
        self.fast, self.slow = np.zeros(self.K), np.zeros(self.K)
        self.seen = np.zeros(self.K, bool)
        self.last = {}
        match.enable_drills(make_bank(match, names, per_task, self.g), self.K)

    def refresh_bank(self):
        for buf, new in zip((self.match.bank_pos, self.match.bank_ori, self.match.bank_ball, self.match.bank_vel, self.match.bank_att, self.match.bank_cap),
                            make_bank(self.match, self.names, self.per_task, self.g)):
            buf.copy_(new)

    def probs(self):
        lp = np.abs(self.fast - self.slow)
        p = lp / lp.sum() if lp.sum() > 0 else np.full(self.K, 1 / self.K)
        return self.eps / self.K + (1 - self.eps) * p

    def update(self):
        """Read and clear the drill outcomes of the last rollout; returns log entries."""
        st = self.match.task_stats.cpu().numpy().copy()
        self.match.task_stats.zero_()
        for k in np.flatnonzero(st[:, 0] > 0):
            r = (st[k, 1] - st[k, 2]) / st[k, 0]
            if not self.seen[k]:
                self.fast[k] = self.slow[k] = r
                self.seen[k] = True
            self.fast[k] += self.a_fast * (r - self.fast[k])
            self.slow[k] += self.a_slow * (r - self.slow[k])
            self.last[k] = st[k, 1] / st[k, 0]
        p = self.probs()
        return {**{f"curriculum/p_{n}": p[k] for k, n in enumerate(self.names)},
                **{f"curriculum/goal_rate_{self.names[k]}": v for k, v in self.last.items()}}

    def assign(self):
        """Draw the next drill of every drill game."""
        idx = torch.nonzero(self.match.drill).squeeze(1)
        task = torch.multinomial(torch.as_tensor(self.probs(), dtype=torch.float32, device=self.match.dev), len(idx), True, generator=self.g)
        k = task * self.per_task + torch.randint(0, self.per_task, (len(idx),), device=self.match.dev, generator=self.g)
        self.match.next_start[idx] = k


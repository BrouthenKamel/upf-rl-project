"""The league: who plays side 1 of each block of games. Side 0 is always the learner; side 1 is the learner itself
(self-play: both sides are training data), a scripted team, or a frozen past snapshot. Opponents are picked by
prioritized fictitious self-play: the ones the learner beats least are drawn most (AlphaStar's f_hard)."""
import numpy as np
import torch

from gameai.teams import make_team
from marl.policy import graphed

LEARNER = ("learner",)


def prioritized(scores) -> int:
    weights = (1 - np.asarray(scores)) ** 2 + 1e-3
    return np.random.choice(len(scores), p=weights / weights.sum())


class League:
    def __init__(self, args, match, device):
        self.args, self.device = args, device
        names = [s for s in args.scripted_teams.split(",") if s]
        self.scripted = {name: graphed(make_team(match, name)) for name in names}
        self.scripted_score = {name: 0.5 for name in names}  # EMA of the learner's score against each
        self.snapshots = []  # dicts: name, step, team, score (EMA of the learner's score against it)
        self.side1 = [None] * args.blocks  # LEARNER | ("snapshot", index) | ("scripted", name)

    def add_snapshot(self, entry):
        """Past --max-snapshots, the newest half of the league is kept as is and its oldest member enters the older half
        by reservoir sampling, so the older half is a uniform sample of the whole run (forgetting how to beat its
        early selves was part of the late decline of long runs). In place, so the blocks' snapshot indices stay valid."""
        cap = self.args.max_snapshots
        if not cap or len(self.snapshots) < cap:
            self.snapshots.append(entry)
            return
        by_age = sorted(range(len(self.snapshots)), key=lambda i: self.snapshots[i]["step"])
        old, leaving = cap - cap // 2, by_age[cap - cap // 2]
        a = self.args
        index = self.snapshots[leaving]["step"] // (a.num_envs * a.num_steps * a.snapshot_every)  # its place in the run
        if np.random.rand() < old / max(1, index):
            keep = by_age[np.random.randint(old)]
            self.snapshots[keep] = self.snapshots[leaving]
        self.snapshots[leaving] = entry

    def draw(self, block):
        a, u = self.args, np.random.rand()
        if not self.snapshots or u < a.self_play_prob:
            self.side1[block] = LEARNER
        elif self.scripted and u < a.self_play_prob + a.scripted_prob:
            names = list(self.scripted)
            self.side1[block] = ("scripted", names[prioritized([self.scripted_score[s] for s in names])])
        else:
            self.side1[block] = ("snapshot", prioritized([s["score"] for s in self.snapshots]))

    def record(self, block, score):
        """The learner's score in the game its block just finished."""
        kind = self.side1[block]
        if kind[0] == "scripted":
            self.scripted_score[kind[1]] = 0.7 * self.scripted_score[kind[1]] + 0.3 * score
        if kind[0] == "snapshot":
            self.snapshots[kind[1]]["score"] = 0.7 * self.snapshots[kind[1]]["score"] + 0.3 * score

    def team(self, kind):
        return self.snapshots[kind[1]]["team"] if kind[0] == "snapshot" else self.scripted[kind[1]]

    def groups(self) -> dict:
        """{side-1 kind or LEARNER: (blocks, sides)}: which (block, side) slots each controller plays."""
        groups = {}
        for k in range(self.args.blocks):
            for side, kind in ((0, LEARNER), (1, self.side1[k])):
                groups.setdefault(kind, ([], []))
                groups[kind][0].append(k), groups[kind][1].append(side)
        return {kind: (torch.tensor(ks, device=self.device), torch.tensor(ss, device=self.device)) for kind, (ks, ss) in groups.items()}

import csv
import json
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


class Logger:
    """TensorBoard + long-format CSV (`step,tag,value`) in runs/<algo>/<run_name>/."""

    def __init__(self, algo, run_name, args, root="runs"):
        self.dir = Path(root) / algo / run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
        self.tb = SummaryWriter(str(self.dir))
        self.f = open(self.dir / "progress.csv", "w", newline="")
        self.csv = csv.writer(self.f)
        self.csv.writerow(["step", "tag", "value"])

    def log(self, scalars: dict, step: int):
        for k, v in scalars.items():
            v = float(v)
            self.tb.add_scalar(k, v, step)
            self.csv.writerow([step, k, v])
        self.f.flush()

    def save(self, obj, name="model.pt"):
        torch.save(obj, self.dir / name)

    def close(self):
        self.tb.close()
        self.f.close()


class EpisodeTracker:
    """Rolling training-episode stats from SAME_STEP vector-env infos."""

    def __init__(self, n=100):
        self.r, self.l, self.s = deque(maxlen=n), deque(maxlen=n), deque(maxlen=n)

    def update(self, infos):
        fi = infos.get("final_info")
        if fi is None:
            return
        m = fi["episode"]["_r"]
        self.r.extend(fi["episode"]["r"][m])
        self.l.extend(fi["episode"]["l"][m])
        if "is_success" in fi:
            self.s.extend(fi["is_success"][fi["_is_success"]].astype(float))

    def stats(self):
        if not self.r:
            return {}
        out = {"train/return": np.mean(self.r), "train/length": np.mean(self.l)}
        if self.s:
            out["train/success_rate"] = np.mean(self.s)
        return out

import json
from pathlib import Path

import numpy as np
import torch


def load_policy(run_dir, checkpoint="model_best.pt", device="cpu"):
    """Deterministic act_fn(obs[n, obs_dim]) -> actions[n, act_dim] for a run trained by rl.{ppo,sac,ddpg}."""
    run_dir = Path(run_dir)
    algo = run_dir.parent.name
    ckpt = torch.load(run_dir / checkpoint, map_location=device, weights_only=False)
    if algo == "ppo":
        from rl.common.nets import tanh_mlp as mlp
        actor = mlp(ckpt["obs_dim"], ckpt["hidden"], ckpt["act_dim"], 0.01)
        rms = ckpt["obs_rms"]
        norm = (lambda o: np.clip((o - rms["mean"]) / np.sqrt(rms["var"] + 1e-8), -10, 10)) if ckpt["norm_obs"] else (lambda o: o)
    else:
        module = {"sac": "rl.sac.train", "ddpg": "rl.ddpg.train"}[algo]
        Actor = __import__(module, fromlist=["Actor"]).Actor
        extra = {"squash": ckpt["squash"]} if "squash" in ckpt else {}
        actor = Actor(ckpt["obs_dim"], ckpt["act_dim"], ckpt["hidden"], **extra)
        norm = lambda o: o
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    def act_fn(obs):
        with torch.no_grad():
            x = torch.as_tensor(norm(np.asarray(obs)), dtype=torch.float32)
            out = actor(x, deterministic=True)[0] if algo == "sac" else actor(x)
            return np.clip(out.numpy(), -1, 1)

    act_fn.config = json.loads((run_dir / "config.json").read_text())
    return act_fn

"""Warm-start a policy on a task whose observation adds players: insert zero-weight input columns so the
new network computes exactly the old policy, ignoring the new players, until training changes it."""
import numpy as np
import torch

PLAYER_FEATURES = 7


def pad_inputs(state_dict: dict, old_dim: int, new_dim: int, at: int) -> dict:
    """Insert `new_dim - old_dim` zero columns at index `at` of every weight that reads the observation."""
    out = {}
    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.ndim == 2 and v.shape[1] == old_dim:
            v = torch.cat([v[:, :at], v.new_zeros(v.shape[0], new_dim - old_dim), v[:, at:]], 1)
        out[k] = v
    return out


def pad_rms(rms: dict, old_dim: int, new_dim: int, at: int) -> dict:
    n = new_dim - old_dim
    return {"mean": np.insert(rms["mean"], at, np.zeros(n)), "var": np.insert(rms["var"], at, np.ones(n)),
            "count": rms["count"]}


def load_padded(path: str, new_dim: int, at: int = 2 * PLAYER_FEATURES) -> dict:
    """Checkpoint of a 1v1 policy, reshaped for `new_dim` observations (new players inserted at `at`)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    old_dim = ckpt["obs_dim"]
    ckpt["actor"] = pad_inputs(ckpt["actor"], old_dim, new_dim, at)
    if ckpt.get("obs_rms") is not None:
        ckpt["obs_rms"] = pad_rms(ckpt["obs_rms"], old_dim, new_dim, at)
    ckpt["obs_dim"] = new_dim
    return ckpt

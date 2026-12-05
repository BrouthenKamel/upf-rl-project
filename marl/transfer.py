"""Grow an N-v-N self-play checkpoint to more players per team: weights reading the observation are remapped
(self, the first mates, the first opponents, extras, player ids) and the new players' inputs get zero weights,
so the grown policy initially ignores them."""
import numpy as np
import torch

from env.environment import EXTRA_FEATURES, PLAYER_FEATURES


def _layout(n):
    """Column index of each observation feature for n players per team: dict key -> column."""
    cols, c = {}, 0
    for block, count in (("self", 1), ("mate", n - 1), ("opp", n)):
        for k in range(count):
            for f in range(PLAYER_FEATURES):
                cols[(block, k, f)] = c
                c += 1
    for f in range(EXTRA_FEATURES):
        cols[("extra", 0, f)] = c
        c += 1
    raw = c
    for k in range(n):
        cols[("id", k, 0)] = c
        c += 1
    return cols, raw, c


def grow(ckpt: dict, new_size: int) -> dict:
    old_cols, old_raw, old_dim = _layout(ckpt["team_size"])
    new_cols, new_raw, new_dim = _layout(new_size)
    src = np.full(new_dim, -1)
    for key, j in new_cols.items():
        src[j] = old_cols.get(key, -1)
    if not ckpt.get("agent_ids"):
        src[new_raw:] = -1
        new_dim = new_raw
        src = src[:new_raw]
    out = dict(ckpt, team_size=new_size, obs_dim=new_dim)
    actor = {}
    for k, w in ckpt["actor"].items():
        if w.ndim == 2 and w.shape[1] == old_dim:
            grown = w.new_zeros(w.shape[0], new_dim)
            keep = src >= 0
            grown[:, torch.as_tensor(np.flatnonzero(keep))] = w[:, torch.as_tensor(src[keep])]
            w = grown
        actor[k] = w
    out["actor"] = actor
    raw_src = src[:new_raw]
    mean, var = np.zeros(new_raw), np.ones(new_raw)
    mean[raw_src >= 0] = ckpt["obs_rms"]["mean"][raw_src[raw_src >= 0]]
    var[raw_src >= 0] = ckpt["obs_rms"]["var"][raw_src[raw_src >= 0]]
    out["obs_rms"] = {"mean": mean, "var": var, "count": ckpt["obs_rms"]["count"]}
    return out

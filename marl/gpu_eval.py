"""Head-to-head games on the batched env: many full games at once (kickoff restarts after goals, sides alternate).

A team policy maps one side's observations (N, n, D), in player order, to actions (N, n, 5).
"""
from typing import Callable

import numpy as np
import torch

from env.batched import BatchedMatch
from rl.ppo.train import mlp

TeamFn = Callable[[torch.Tensor], torch.Tensor]


def torch_team(ckpt: dict, device="cuda", deterministic: bool = False) -> TeamFn:
    """Team policy from a self-play checkpoint (same format as marl.match.neural_actor)."""
    actor = mlp(ckpt["obs_dim"], ckpt["hidden"], ckpt["act_dim"], 0.01).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    mean, std = t(ckpt["obs_rms"]["mean"]), t(np.sqrt(ckpt["obs_rms"]["var"] + 1e-8))
    noise = ckpt["log_std"].clamp(-5, 1).exp().to(device)

    @torch.no_grad()
    def act(obs):
        x = ((obs - mean) / std).clamp(-10, 10)
        if ckpt.get("agent_ids"):
            n = obs.shape[-2]
            x = torch.cat([x, torch.eye(n, device=obs.device).expand(*obs.shape[:-1], n)], -1)
        a = actor(x)
        if not deterministic:
            a = a + noise * torch.randn_like(a)
        return a.clamp(-1, 1)
    return act


def random_team(obs):
    return torch.rand(*obs.shape[:-1], 5, device=obs.device) * 2 - 1


@torch.no_grad()
def play_games(team_a: TeamFn, team_b: TeamFn, team_size: int, games: int = 256, game_time: float = 60.0,
               device="cuda", seed: int = 0) -> dict:
    """`a` vs `b`: a plays team 0 in even games and team 1 in odd games. Scores are from a's side."""
    torch.manual_seed(seed)
    bm = BatchedMatch(team_size, games, device, max_game_time=game_time, terminate_on_goal=False, p_random=0.0)
    if bm.dev.type == "cuda":
        bm.capture()
    n = team_size
    obs = bm.reset()
    flip = torch.arange(games, device=bm.dev) % 2 == 1
    ev, od = torch.nonzero(~flip).squeeze(-1), torch.nonzero(flip).squeeze(-1)
    act = torch.zeros(games, 2 * n, 5, device=bm.dev)
    for _ in range(round(game_time / bm.dt)):
        a = team_a(torch.cat([obs[ev, :n], obs[od, n:]]))
        b = team_b(torch.cat([obs[ev, n:], obs[od, :n]]))
        act[ev, :n], act[od, n:] = a[: len(ev)], a[len(ev):]
        act[ev, n:], act[od, :n] = b[: len(ev)], b[len(ev):]
        obs, _, _, _, info = bm.step(act)
    assert bool(info["done"].all())
    score, passes = info["episode"]["score"], info["episode"]["team_passes"]
    mine = torch.where(flip, score[:, 1], score[:, 0]).float()
    theirs = torch.where(flip, score[:, 0], score[:, 1]).float()
    my_passes = torch.where(flip, passes[:, 1], passes[:, 0]).float()
    result = (mine > theirs).float() + 0.5 * (mine == theirs).float()
    return {"win": (mine > theirs).float().mean().item(), "draw": (mine == theirs).float().mean().item(),
            "loss": (mine < theirs).float().mean().item(), "goals_for": mine.mean().item(),
            "goals_against": theirs.mean().item(), "passes": my_passes.mean().item(), "score": result.mean().item(),
            "score_se": (result.std() / games ** 0.5).item()}

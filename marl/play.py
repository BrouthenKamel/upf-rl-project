"""Many full games at once on the batched simulator: play restarts at kickoff after goals, and sides alternate."""
import torch

from env.batched import BatchedMatch
from marl.metrics import FootballMetrics
from marl.policy import Team

_MATCHES = {}


def get_match(team_size, games, game_time, device, rules=None) -> BatchedMatch:
    """Evaluation matches are cached: each captured CUDA graph holds its own memory pool."""
    key = (team_size, games, game_time, device, tuple(sorted((rules or {}).items())))
    if key not in _MATCHES:
        match = BatchedMatch(team_size, games, device, max_game_time=game_time, terminate_on_goal=False, p_random=0.0, rules=rules)
        _MATCHES[key] = match.capture() if match.dev.type == "cuda" else match
    return _MATCHES[key]


@torch.no_grad()
def play_games(team_a: Team, team_b: Team, team_size: int, games: int = 256, game_time: float = 60.0,
               device="cuda", seed: int = 0, rules: dict = None, metrics: bool = False) -> dict:
    """`a` vs `b`: a plays team 0 in even games and team 1 in odd games. Results (and with `metrics`, football
    behaviour metrics, marl.metrics) are from a's side. Teams marked `needs_match` are built on the match."""
    torch.manual_seed(seed)
    match = get_match(team_size, games, game_time, str(device), rules)
    team_a, team_b = (t(match) if getattr(t, "needs_match", False) else t for t in (team_a, team_b))
    n = team_size
    obs = match.reset()
    flip = torch.arange(games, device=match.dev) % 2 == 1
    fm = FootballMetrics(match, flip.long()) if metrics else None
    ev, od = torch.nonzero(~flip).squeeze(-1), torch.nonzero(flip).squeeze(-1)
    act = torch.zeros(games, 2 * n, match.act_dim, device=match.dev)
    for _ in range(round(game_time / match.dt)):
        a = team_a(torch.cat([obs[ev, :n], obs[od, n:]]))
        b = team_b(torch.cat([obs[ev, n:], obs[od, :n]]))
        act[ev, :n], act[od, n:] = a[: len(ev)], a[len(ev):]
        act[ev, n:], act[od, :n] = b[: len(ev)], b[len(ev):]
        if fm is None:
            obs, _, _, _, info = match.step(act)
            continue
        ball, prev_kick = match.ball.clone(), match.last_kick.clone()
        obs, _, _, _, info = match.step(act)
        kicked = (match.last_kick != prev_kick) & torch.isfinite(match.last_kick) & (match.last_kick < match.time[:, None]) & (act[..., 3] > 0)  # not resets, failed tackles or trap lockouts
        fm.update(ball, kicked, act[..., 3], info)
    assert bool(info["done"].all())
    score, passes = info["episode"]["score"], info["episode"]["team_passes"]
    mine = torch.where(flip, score[:, 1], score[:, 0]).float()
    theirs = torch.where(flip, score[:, 0], score[:, 1]).float()
    my_passes = torch.where(flip, passes[:, 1], passes[:, 0]).float()
    result = (mine > theirs).float() + 0.5 * (mine == theirs).float()
    return {"win": (mine > theirs).float().mean().item(), "draw": (mine == theirs).float().mean().item(),
            "loss": (mine < theirs).float().mean().item(), "goals_for": mine.mean().item(),
            "goals_against": theirs.mean().item(), "passes": my_passes.mean().item(), "score": result.mean().item(),
            "score_se": (result.std() / games ** 0.5).item(), "outs": info["episode"]["outs"].float().mean().item(),
            **(fm.result() if fm else {})}

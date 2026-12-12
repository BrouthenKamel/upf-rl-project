"""Head-to-head games on the batched env: many full games at once (kickoff restarts after goals, sides alternate).

A team policy maps one side's observations (N, n, D), in player order, to actions (N, n, 5).
"""
from typing import Callable

import torch

from env.batched import PRESETS, BatchedMatch
from marl.metrics import FootballMetrics
from gameai.macro import controller_for
from marl.nets import HighDist, build_actor, encoder

TeamFn = Callable[[torch.Tensor], torch.Tensor]


def fit(a, k):
    """Team actions to k env dims: a missing pass flag is -1 (no pass), extra dims are dropped."""
    return torch.cat([a, -torch.ones_like(a[..., :1]).expand(*a.shape[:-1], k - a.shape[-1])], -1) if a.shape[-1] < k else a[..., :k]


def torch_team(ckpt: dict, device="cuda", deterministic: bool = False, bm=None) -> TeamFn:
    """Team policy from a self-play checkpoint (any architecture in marl.nets). High-level checkpoints need the match
    for their controller: with bm=None they come back as a factory fn(bm) (needs_bm), as the bots do."""
    actor, enc = build_actor(ckpt).to(device), encoder(ckpt, device)
    noise = ckpt["log_std"].clamp(-5, 1).exp().to(device)
    if ckpt.get("actions") == "high":
        def make(bm):
            ctrl, log_std = controller_for(bm, ckpt), ckpt["log_std"].to(device)
            enc_b = encoder(ckpt, device, bm)
            shot = ckpt.get("shot", "scripted") != "scripted"

            @torch.no_grad()
            def act(obs):
                d = HighDist(actor(enc_b(obs)), log_std, shot, ckpt.get("heads", 1))
                return ctrl(obs, d.mode() if deterministic else d.sample())
            return act
        if bm is not None:
            return make(bm)
        make.needs_bm = True
        return make

    def low(enc):
        @torch.no_grad()
        def act(obs):
            a = actor(enc(obs))
            if not deterministic:
                a = a + noise * torch.randn_like(a)
            return a.clamp(-1, 1)
        return act
    if ckpt.get("obs_features") != "geo":
        return low(enc)

    def make_low(bm):  # geometry features are computed on the match
        return low(encoder(ckpt, device, bm))
    if bm is not None:
        return make_low(bm)
    make_low.needs_bm = True
    return make_low


_GRAPH_POOL = None


def graphed(fn: TeamFn) -> TeamFn:
    """fn replayed from a CUDA graph cached per input shape: one launch instead of hundreds of tiny kernels. fn must be
    a pure GPU function (no host copies or syncs); outputs are cloned, so graphs can share one memory pool."""
    cache = {}

    def run(x):
        global _GRAPH_POOL
        if x.device.type != "cuda":
            return fn(x)
        key = (tuple(x.shape), x.dtype)
        if key not in cache:
            _GRAPH_POOL = _GRAPH_POOL or torch.cuda.graph_pool_handle()
            inp = x.clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(2):
                    fn(inp)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=_GRAPH_POOL), torch.no_grad():
                out = fn(inp)
            cache[key] = (g, inp, out)
        g, inp, out = cache[key]
        inp.copy_(x)
        g.replay()
        return out.clone()
    return run


def random_team(obs):
    return torch.rand(*obs.shape[:-1], 5, device=obs.device) * 2 - 1


_MATCHES = {}


def _match(team_size, games, game_time, device, rules=None):
    """Evaluation envs are cached: each captured CUDA graph holds its own memory pool."""
    key = (team_size, games, game_time, device, tuple(sorted((rules or {}).items())))
    if key not in _MATCHES:
        bm = BatchedMatch(team_size, games, device, max_game_time=game_time, terminate_on_goal=False, p_random=0.0, rules=rules)
        _MATCHES[key] = bm.capture() if bm.dev.type == "cuda" else bm
    return _MATCHES[key]


@torch.no_grad()
def play_games(team_a: TeamFn, team_b: TeamFn, team_size: int, games: int = 256, game_time: float = 60.0,
               device="cuda", seed: int = 0, rules: dict = None, metrics: bool = False) -> dict:
    """`a` vs `b`: a plays team 0 in even games and team 1 in odd games. Scores (and with `metrics`, football behaviour
    metrics) are from a's side. A team with `needs_bm` (a bot factory) is built on the match env."""
    torch.manual_seed(seed)
    bm = _match(team_size, games, game_time, str(device), rules)
    team_a, team_b = (t(bm) if getattr(t, "needs_bm", False) else t for t in (team_a, team_b))
    n = team_size
    obs = bm.reset()
    flip = torch.arange(games, device=bm.dev) % 2 == 1
    fm = FootballMetrics(bm, flip.long()) if metrics else None
    ev, od = torch.nonzero(~flip).squeeze(-1), torch.nonzero(flip).squeeze(-1)
    act = torch.zeros(games, 2 * n, bm.act_dim, device=bm.dev)
    for _ in range(round(game_time / bm.dt)):
        a = fit(team_a(torch.cat([obs[ev, :n], obs[od, n:]])), bm.act_dim)
        b = fit(team_b(torch.cat([obs[ev, n:], obs[od, :n]])), bm.act_dim)
        act[ev, :n], act[od, n:] = a[: len(ev)], a[len(ev):]
        act[ev, n:], act[od, :n] = b[: len(ev)], b[len(ev):]
        if fm is None:
            obs, _, _, _, info = bm.step(act)
            continue
        ball, prev_kick = bm.ball.clone(), bm.last_kick.clone()
        obs, _, _, _, info = bm.step(act)
        kicked = (bm.last_kick != prev_kick) & torch.isfinite(bm.last_kick) & (bm.last_kick < bm.time[:, None]) & (act[..., 3] > 0)  # not resets, failed tackles or trap lockouts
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


def add_rule_args(p):
    """CLI flags for env.batched.RULES: a preset (env.batched.PRESETS), then single rules on top (unset flags keep the
    preset's, or the reference rules)."""
    p.add_argument("--rules", choices=list(PRESETS), help="rule preset")
    p.add_argument("--control", action="store_true", default=None, help="ball control: trap, carry, tackles")
    p.add_argument("--kickoff", action="store_true", default=None, help="kickoffs as set pieces for one team")
    p.add_argument("--tackle", type=float, help="tackle success probability (control rule; half from behind)")
    p.add_argument("--trap-speed", type=float, help="fastest relative ball speed a player can trap (m/s, control rule)")
    p.add_argument("--carry-speed", type=float, help="carrier speed factor (control rule)")
    p.add_argument("--goal-width", type=float, help="goal width in m (rule variant)")
    p.add_argument("--keeper-claim", type=float, help="per-step chance a keeper in its box smothers a carried ball in reach")
    p.add_argument("--keeper-speed", type=float, help="speed factor of a keeper inside its own box (a dive)")
    p.add_argument("--dribble-gap", type=float, help="extra m a carried ball runs ahead of its carrier at full carry speed")
    p.add_argument("--steal", type=float, help="per-step chance an opponent whose body reaches a carried ball wins it")
    p.add_argument("--pass-assist", type=float, help="> 0: a 6th action dim, the pass flag, snaps a kick to the teammate in its direction (env.batched._assist)")
    p.add_argument("--kick-noise", type=float, help="kick-angle noise std in rad at full power (rule variant)")
    p.add_argument("--kick-noise-exp", type=float, help="kick noise grows as power ** exp (2: soft kicks stay accurate)")
    p.add_argument("--set-shift", type=float, help="fraction of the way players jog to their role spots at a set piece")
    p.add_argument("--kick-scale", type=float, help="kick impulse factor (rule variant)")
    p.add_argument("--out-of-bounds", action="store_true", default=None, help="throw-ins, corners and goal kicks instead of walls")
    p.add_argument("--keeper-reach", type=float, help="extra contact and kick radius in m for the keepers (slots 0 and n)")
    p.add_argument("--stamina", type=float, help="stamina strength (0 off, 1 default drain); adds an own-stamina observation")
    p.add_argument("--trap", action="store_true", default=None, help="ball stops dead against a player (restitution 0)")
    p.add_argument("--kick-lockout", type=float, help="seconds after a kick during which the other team cannot kick")
    p.add_argument("--features", action="store_true", default=None, help="football observation features (lanes, space, egocentric players)")


def rules_from(args) -> dict:
    keys = ("goal_width", "kick_noise", "kick_scale", "out_of_bounds", "keeper_reach", "stamina", "trap", "kick_lockout", "features",
            "kick_noise_exp", "set_shift", "control", "kickoff", "tackle", "trap_speed", "carry_speed", "keeper_claim", "keeper_speed", "dribble_gap", "steal", "pass_assist")
    base = dict(PRESETS[args.rules]) if getattr(args, "rules", None) else {}
    return {**base, **{k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}}

"""Teams as functions: a team maps one side's observations (N, n, D), in player order, to motor actions (N, n, 5).

A team that needs its match (the macro-action controller, geometry features, the scripted teams) is given as a
factory fn(match) marked `needs_match`; play_games and the trainer build it on the match they run.
"""
from typing import Callable

import torch

from gameai.controller import controller_for
from gameai.teams import SCRIPTED_TEAMS, team_factory
from marl.nets import MacroDist, build_actor, direction_heads, encoder, motor_command

Team = Callable[[torch.Tensor], torch.Tensor]


def random_team(obs):
    return torch.rand(*obs.shape[:-1], 5, device=obs.device) * 2 - 1


def idle_team(obs):
    return torch.zeros(*obs.shape[:-1], 5, device=obs.device)


def team_from_checkpoint(checkpoint: dict, device="cuda", deterministic: bool = False, match=None):
    """The team a self-play checkpoint plays (any architecture in marl.nets). deterministic: the most likely action.
    Teams that need the match come back as a factory unless the match is given."""
    actor = build_actor(checkpoint).to(device)

    def on_match(match):
        encode = encoder(checkpoint, device, match)
        if checkpoint["actions"] == "macro":
            control, log_std = controller_for(match, checkpoint), checkpoint["log_std"].to(device)
            directed_shot, heads = checkpoint["shot"] != "scripted", direction_heads(checkpoint)

            @torch.no_grad()
            def act(obs):
                dist = MacroDist(actor(encode(obs)), log_std, directed_shot, heads)
                return control(obs, dist.mode() if deterministic else dist.sample())
            return act
        noise = checkpoint["log_std"].clamp(-5, 1).exp().to(device)
        command = motor_command if checkpoint.get("kick_trigger") else (lambda a: a.clamp(-1, 1))

        @torch.no_grad()
        def act(obs):
            a = actor(encode(obs))
            return command(a if deterministic else a + noise * torch.randn_like(a))
        return act

    if match is not None:
        return on_match(match)
    if checkpoint["actions"] == "macro" or checkpoint["geometry_features"]:
        on_match.needs_match = True
        return on_match
    return on_match(None)


def load_team(spec: str, device="cuda", deterministic: bool = True):
    """A team from the command line: random | idle | a scripted team (gameai.teams.STYLES) | a checkpoint .pt."""
    if spec == "random":
        return random_team
    if spec == "idle":
        return idle_team
    if spec in SCRIPTED_TEAMS:
        return team_factory(spec)
    if spec.endswith(".pt"):
        return team_from_checkpoint(torch.load(spec, weights_only=False), device, deterministic)
    raise ValueError(f"unknown team {spec!r}: random, idle, a checkpoint .pt or one of {', '.join(SCRIPTED_TEAMS)}")


_GRAPH_POOL = None


def graphed(fn: Team) -> Team:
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

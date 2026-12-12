"""Helpers shared by the evaluation tools."""
import argparse
from pathlib import Path

import torch

from env.rules import add_rule_args, rules_from_args
from marl.policy import load_team


def add_play_args(parser: argparse.ArgumentParser, games: int = 256, game_time: float = 180.0):
    """Options of every tool that plays games: size of the evaluation, device and the rules (standard by default)."""
    parser.add_argument("--games", type=int, default=games)
    parser.add_argument("--game-time", type=float, default=game_time, help="seconds per game")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--deterministic", action="store_true", help="learned teams play their most likely action")
    add_rule_args(parser)


def evaluation_rules(args) -> dict:
    """The rules to play under: --rules (standard unless told otherwise) with single-rule flags on top."""
    return rules_from_args(args)


def parse_labeled(specs) -> dict:
    """['label=team', ...] -> {label: team spec}, where a team spec is what marl.policy.load_team takes."""
    labeled = {}
    for spec in specs:
        label, _, team = spec.partition("=")
        if not team:
            raise ValueError(f"expected label=team, got {spec!r}")
        labeled[label] = team
    return labeled


def load_labeled_teams(specs, device, deterministic=True) -> dict:
    """{label: team} from ['label=team', ...]."""
    return {label: load_team(team, device, deterministic) for label, team in parse_labeled(specs).items()}


def team_name(spec: str) -> str:
    """Short display name of a team spec: a checkpoint is named after its run directory (or file), a style as is."""
    path = Path(spec)
    if path.suffix != ".pt":
        return spec
    return path.parent.name if path.stem in ("model", "model_best") else path.stem


def on_match(team, match):
    """A team ready to act on the match (teams that need their match are built on it)."""
    return team(match) if getattr(team, "needs_match", False) else team

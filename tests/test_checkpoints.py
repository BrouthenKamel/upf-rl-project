"""Every published self-play checkpoint still loads and plays: guards refactors of marl.nets, gameai.controller and the env."""
from pathlib import Path

import pytest
import torch

from marl.nets import build_actor, encoder
from marl.play import play_games
from marl.policy import team_from_checkpoint

CKPTS = sorted(Path(__file__).parents[1].joinpath("docs/logs").rglob("model.pt"))
KEYS = {"actions", "arch", "mirror", "geometry_features", "per_choice_directions", "shot", "out_dim", "obs_dim", "act_dim",
        "hidden", "team_size", "rules", "obs_rms", "log_std", "actor"}


@pytest.mark.parametrize("path", CKPTS, ids=[p.parent.name for p in CKPTS])
def test_checkpoint_plays(path):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    assert KEYS <= set(ck) and ck["actions"] in ("macro", "motor") and isinstance(ck["geometry_features"], bool)
    assert isinstance(ck["per_choice_directions"], bool)
    build_actor(ck), encoder(ck)
    team = team_from_checkpoint(ck, "cpu", deterministic=True)
    r = play_games(team, team, ck["team_size"], games=2, game_time=1.0, device="cpu", rules=ck["rules"])
    assert 0.0 <= r["score"] <= 1.0

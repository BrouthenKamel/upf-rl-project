"""Every published self-play checkpoint still loads and plays: guards refactors of marl.nets, gameai.macro and the env."""
from pathlib import Path

import pytest
import torch

from marl.gpu_eval import play_games, torch_team

CKPTS = sorted(Path(__file__).parents[1].joinpath("docs/logs").rglob("model.pt"))


@pytest.mark.parametrize("path", CKPTS, ids=[p.parent.name for p in CKPTS])
def test_checkpoint_plays(path):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    team = torch_team(ck, "cpu", deterministic=True)
    r = play_games(team, team, ck.get("team_size", 3), games=2, game_time=1.0, device="cpu", rules=ck.get("rules"))
    assert 0.0 <= r["score"] <= 1.0

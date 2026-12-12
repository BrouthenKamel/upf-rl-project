import pytest
import torch

from env.batched import BatchedMatch
from env.rules import STANDARD_RULES
from marl import train
from marl.policy import team_from_checkpoint

TINY = ["--device", "cpu", "--no-compile", "--num-envs", "8", "--blocks", "2", "--num-steps", "8", "--game-time", "2",
        "--snapshot-every", "1", "--eval-every", "100", "--minibatch-size", "64"]


@pytest.mark.parametrize("extra", [["--actions", "motor", "--scripted-teams", "direct", "--scripted-prob", "0.2"],
                                   ["--actions", "motor", "--arch", "entity", "--no-mirror", "--no-geometry-features"],
                                   ["--actions", "motor", "--no-geometry-features"],
                                   ["--drills", "shot_1v1", "--drill-prob", "0"],  # listed drills at probability 0: no drills
                                   ["--actions", "macro", "--no-per-choice-directions"]])
def test_league_trainer_runs_on_cpu_and_saves_playable_checkpoints(tmp_path, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    train.main([*TINY, "--team-size", "2", "--blocks", "4", "--total-steps", "512", "--eval-every", "4", "--eval-games", "4",
                "--run-name", "t", *extra])
    ck = torch.load(tmp_path / "runs/marl/t/model.pt", weights_only=False)
    match = BatchedMatch(2, 3, rules=ck["rules"])
    act = team_from_checkpoint(ck, "cpu")
    act = act(match) if getattr(act, "needs_match", False) else act  # macro actions and geometry features are computed on the match
    assert act(match.reset()[:, :2]).shape == (3, 2, 5)
    assert len(list((tmp_path / "runs/marl/t/snapshots").glob("*.pt"))) >= 2


def test_init_resumes_full_state_and_critic_warmup_keeps_the_actor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = [*TINY, "--team-size", "2", "--actions", "macro"]
    train.main([*base, "--total-steps", "256", "--run-name", "a"])
    a = torch.load(tmp_path / "runs/marl/a/model.pt", weights_only=False)
    assert {"ret_rms", "opt"} <= set(a) and a["opt"]["state"]
    train.main([*base, "--total-steps", "128", "--run-name", "b", "--init", "runs/marl/a/model.pt", "--critic-warmup", "1e9"])
    b = torch.load(tmp_path / "runs/marl/b/model.pt", weights_only=False)
    weights = [k for k in a["actor"] if not k.startswith(("in_", "out_"))]  # Mirror buffers follow obs_rms
    assert all(torch.equal(a["actor"][k], b["actor"][k]) for k in weights) and torch.equal(a["log_std"], b["log_std"])
    assert any(not torch.equal(a["critic"][k], b["critic"][k]) for k in a["critic"])
    assert b["ret_rms"]["count"] > a["ret_rms"]["count"] or b["ret_rms"]["var"] != a["ret_rms"]["var"]


def test_geometry_features_are_mirror_invariant():
    from gameai.features import geometry_features
    match = BatchedMatch(4, 8, rules=STANDARD_RULES)
    match.reset()
    for _ in range(20):
        obs, *_ = match.step(torch.rand(8, 8, match.act_dim) * 2 - 1)
    flip, _ = match.mirror_signs()
    o = obs[:, :4]
    assert torch.allclose(geometry_features(match, o), geometry_features(match, o * flip), atol=1e-4)


def test_max_snapshots_replaces_the_oldest_in_place(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = [*TINY, "--team-size", "2", "--actions", "macro", "--max-snapshots", "2"]
    train.main([*base, "--total-steps", "512", "--run-name", "a"])
    assert len(list((tmp_path / "runs/marl/a/snapshots").glob("*.pt"))) >= 4  # every snapshot is still saved to disk
    train.main([*base, "--total-steps", "1024", "--run-name", "b", "--init", "runs/marl/a/model.pt", "--continue-step",
                "--init-snapshots", "4"])
    assert torch.load(tmp_path / "runs/marl/b/model.pt", weights_only=False)["step"] > 512

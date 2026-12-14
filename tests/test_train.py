import pytest
import torch

from env.batched import BatchedMatch
from env.rules import STANDARD_RULES
from marl import train
from marl.policy import team_from_checkpoint

TINY = ["--device", "cpu", "--no-compile", "--num-envs", "8", "--blocks", "2", "--num-steps", "8", "--game-time", "2", "--eval-game-time", "2",
        "--snapshot-every", "1", "--eval-every", "100", "--minibatch-size", "64"]


@pytest.mark.parametrize("extra", [["--actions", "motor", "--scripted-teams", "direct", "--scripted-prob", "0.2"],
                                   ["--actions", "motor", "--arch", "entity", "--no-mirror", "--no-geometry-features"],
                                   ["--actions", "motor", "--no-geometry-features"],
                                   ["--drills", "shot_1v1", "--drill-prob", "0"],  # listed drills at probability 0: no drills
                                   ["--actions", "macro", "--no-per-choice-directions"],
                                   ["--actions", "motor", "--kick-trigger", "--min-kick-log-std", "-3", "--keeper-hands",
                                    "--keeper-anchor", "--keeper-claim", "1.0", "--drills", "shot_1v1", "--drill-prob", "0.5"]])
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


def test_max_snapshots_caps_the_league_across_resumes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = [*TINY, "--team-size", "2", "--actions", "macro", "--max-snapshots", "2"]
    train.main([*base, "--total-steps", "512", "--run-name", "a"])
    assert len(list((tmp_path / "runs/marl/a/snapshots").glob("*.pt"))) >= 4  # every snapshot is still saved to disk
    train.main([*base, "--total-steps", "1024", "--run-name", "b", "--init", "runs/marl/a/model.pt", "--continue-step",
                "--init-snapshots", "4"])
    assert torch.load(tmp_path / "runs/marl/b/model.pt", weights_only=False)["step"] > 512


def test_league_keeps_old_snapshots_past_the_cap():
    from types import SimpleNamespace
    from marl.train.league import League
    league = League.__new__(League)
    league.args, league.snapshots = SimpleNamespace(max_snapshots=8, num_envs=1, num_steps=1, snapshot_every=1), []
    import numpy as np
    np.random.seed(0)
    early = 0
    for trial in range(50):
        league.snapshots = []
        for step in range(200):
            league.add_snapshot({"step": step})
        steps = sorted(s["step"] for s in league.snapshots)
        assert len(steps) == 8 and steps[-4:] == [196, 197, 198, 199]  # the newest half is always kept
        early += sum(s < 100 for s in steps[:4])
    assert 60 < early < 140  # the older half samples the whole run: about half of it from the first half


def test_choice_entropy_matches_torch():
    from marl.nets import MacroDist
    out = torch.randn(5, 3, 7 + 6)
    d = MacroDist(out, torch.zeros(2), heads=3)
    assert torch.allclose(d.choice_entropy(), torch.distributions.Categorical(logits=out[..., :7]).entropy(), atol=1e-5)


def test_games_end_at_their_own_length():
    match = BatchedMatch(2, 4, "cpu", max_game_time=3.0, terminate_on_goal=False, p_random=0.0, rules=STANDARD_RULES)
    match.reset()
    match.game_len[:2] = 1.0
    ends = torch.full((4,), -1)
    for t in range(round(3.0 / match.dt)):
        *_, info = match.step(torch.zeros(4, 4, 5))
        ends = torch.where(info["done"] & (ends < 0), t + 1, ends)
    assert ends.tolist() == [round(1.0 / match.dt)] * 2 + [round(3.0 / match.dt)] * 2


def test_variable_game_length_trains(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train.main([*TINY, "--team-size", "2", "--min-game-time", "1", "--total-steps", "512", "--run-name", "v",
                "--eval-every", "2", "--eval-games", "2", "--eval-game-time", "2", "--eval-opponents", "direct"])
    assert (tmp_path / "runs/marl/v/best.pt").exists()


def test_kick_trigger_command_and_mirror():
    from marl.nets import motor_command
    a = torch.tensor([[0.3, -0.2, 0.1, -0.4, 0.5, 1.0], [0.3, -0.2, 0.1, 0.2, 0.5, -1.0], [0, 0, 0, 0.7, -0.3, 1.0]])
    c = motor_command(a)
    assert c.shape == (3, 5) and c[0, 3] < 0 and torch.isclose(c[1, 3], torch.tensor(0.05)) and c[2, 3] == 1.0
    assert torch.equal(c[:, [0, 1, 2, 4]], a[:, [0, 1, 2, 4]])
    flip = BatchedMatch(2, 1).mirror_signs()[1].float()
    sign6 = torch.cat([flip, torch.ones(1)])  # the trainer's out_sign: trigger and power are mirror-invariant
    assert torch.equal(motor_command(a * sign6), motor_command(a) * flip)

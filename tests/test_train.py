import pytest
import torch

from env.batched import PRESETS, BatchedMatch
from marl import train
from marl.gpu_eval import torch_team


@pytest.mark.parametrize("extra", [["--arch", "mlp", "--bots", "pro_direct", "--p-bot", "0.2"],
                                   ["--arch", "entity"], ["--first-goal", "--episode-time", "1"], ["--mirror"],
                                   ["--drills", "shot_1v1", "--p-drill", "0"],  # listed drills at p 0: no drills
                                   ["--actions", "low", "--obs-features", "geo", "--mirror"]])
def test_league_trainer_runs_on_cpu_and_saves_playable_checkpoints(tmp_path, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    train.main(["--device", "cpu", "--team-size", "2", "--num-envs", "8", "--blocks", "4", "--num-steps", "8",
                "--game-time", "2", "--total-steps", "512", "--snapshot-every", "2", "--eval-every", "4", "--eval-games", "4",
                "--minibatch-size", "64", "--rules", "real2", "--run-name", "t", *extra])
    ck = torch.load(tmp_path / "runs/marl/t/model.pt", weights_only=False)
    bm = BatchedMatch(2, 3, rules=PRESETS["real2"])
    act = torch_team(ck, "cpu")
    act = act(bm) if getattr(act, "needs_bm", False) else act  # geometry features are computed on the match
    assert act(bm.reset()[:, :2]).shape == (3, 2, 5)
    assert len(list((tmp_path / "runs/marl/t/pool").glob("*.pt"))) >= 2


def test_init_resumes_full_state_and_critic_warmup_keeps_the_actor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = ["--device", "cpu", "--team-size", "2", "--num-envs", "8", "--blocks", "2", "--num-steps", "8", "--game-time", "2",
            "--snapshot-every", "1", "--eval-every", "100", "--minibatch-size", "64", "--rules", "real4", "--mirror",
            "--actions", "high"]
    train.main([*base, "--total-steps", "256", "--run-name", "a"])
    a = torch.load(tmp_path / "runs/marl/a/model.pt", weights_only=False)
    assert {"ret_rms", "opt"} <= set(a) and a["opt"]["state"]
    train.main([*base, "--total-steps", "128", "--run-name", "b", "--init", "runs/marl/a/model.pt", "--critic-warmup", "1e9"])
    b = torch.load(tmp_path / "runs/marl/b/model.pt", weights_only=False)
    weights = [k for k in a["actor"] if not k.startswith(("in_", "out_"))]  # Mirror buffers follow obs_rms
    assert all(torch.equal(a["actor"][k], b["actor"][k]) for k in weights) and torch.equal(a["log_std"], b["log_std"])
    assert any(not torch.equal(a["critic"][k], b["critic"][k]) for k in a["critic"])
    assert b["ret_rms"]["count"] > a["ret_rms"]["count"] or b["ret_rms"]["var"] != a["ret_rms"]["var"]


def test_geo_features_warm_start_computes_what_the_old_net_did(tmp_path, monkeypatch):
    from marl.nets import build_actor, encoder
    monkeypatch.chdir(tmp_path)
    base = ["--device", "cpu", "--team-size", "3", "--num-envs", "8", "--blocks", "2", "--num-steps", "8", "--game-time", "2",
            "--snapshot-every", "1", "--eval-every", "100", "--minibatch-size", "64", "--rules", "real4", "--mirror",
            "--actions", "high"]
    train.main([*base, "--total-steps", "128", "--run-name", "a"])
    train.main([*base, "--total-steps", "128", "--run-name", "b", "--init", "runs/marl/a/model.pt", "--obs-features", "geo",
                "--critic-warmup", "1e9"])
    a, b = (torch.load(tmp_path / f"runs/marl/{r}/model.pt", weights_only=False) for r in "ab")
    assert b["obs_features"] == "geo" and b["obs_dim"] == a["obs_dim"] + 5
    d = a["obs_dim"]
    for k, v in a["actor"].items():
        if v.dim() == 2 and v.shape[1] == d:  # input layer: old columns kept, the geo columns are zero
            assert torch.equal(b["actor"][k][:, :d], v) and not b["actor"][k][:, d:].any()
    bm = BatchedMatch(3, 4, rules=PRESETS["real4"])
    obs = bm.reset()[:, :3]
    assert build_actor(b)(encoder(b, bm=bm)(obs)).shape[-1] == a["out_dim"]


def test_geo_features_are_mirror_invariant():
    from gameai.macro import geo_features
    bm = BatchedMatch(4, 8, rules=PRESETS["real4"])
    bm.reset()
    for _ in range(20):
        obs, *_ = bm.step(torch.rand(8, 8, bm.act_dim) * 2 - 1)
    flip, _ = bm.mirror_signs()
    o = obs[:, :4]
    assert torch.allclose(geo_features(bm, o), geo_features(bm, o * flip), atol=1e-4)


def test_pool_max_replaces_the_oldest_in_place(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = ["--device", "cpu", "--team-size", "2", "--num-envs", "8", "--blocks", "2", "--num-steps", "8", "--game-time", "2",
            "--snapshot-every", "1", "--eval-every", "100", "--minibatch-size", "64", "--rules", "real6", "--mirror",
            "--actions", "high", "--pool-max", "2"]
    train.main([*base, "--total-steps", "512", "--run-name", "a"])
    assert len(list((tmp_path / "runs/marl/a/pool").glob("*.pt"))) >= 4  # every snapshot is still saved to disk
    train.main([*base, "--total-steps", "1024", "--run-name", "b", "--init", "runs/marl/a/model.pt", "--continue-step",
                "--init-pool", "4"])
    assert torch.load(tmp_path / "runs/marl/b/model.pt", weights_only=False)["step"] > 512

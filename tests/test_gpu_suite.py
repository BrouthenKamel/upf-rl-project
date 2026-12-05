import csv
import sys

import numpy as np
import torch

from marl import gpu_tournament, suite
from marl.gpu_eval import torch_team
from rl.ppo.train import mlp


def _ckpt(tmp_path, name, n=2, hidden=(16,)):
    din = 7 * 2 * n + 17 + n
    ck = {"actor": mlp(din, hidden, 5, 0.01).state_dict(), "log_std": torch.zeros(5),
          "obs_rms": {"mean": np.zeros(din - n), "var": np.ones(din - n), "count": 1.0},
          "obs_dim": din, "act_dim": 5, "hidden": hidden, "team_size": n, "agent_ids": True}
    path = tmp_path / name
    torch.save(ck, path)
    return path


def test_play_suite_metrics_in_range():
    opps = suite.opponents()
    assert set(opps) == set(suite.HELD_OUT)
    r = suite.play_suite(suite.random_team, opps["scripted_l2"], 2, games=4, game_time=3.0, device="cpu")
    assert 0 <= r["possession"] <= 1 and r["spread"] >= 0 and r["shots"] >= 0 and r["ball_dist"] > 0
    assert abs(r["win"] + r["draw"] + r["loss"] - 1) < 1e-6


def test_suite_cli_writes_rows(tmp_path, monkeypatch):
    ck, out = _ckpt(tmp_path, "a.pt"), tmp_path / "s.csv"
    monkeypatch.setattr(sys, "argv", ["suite", "--ckpt", str(ck), "--champions", str(ck), "--games", "2", "--game-time", "2",
                                      "--device", "cpu", "--out", str(out)])
    suite.main()
    rows = list(csv.DictReader(open(out)))
    assert [r["opponent"] for r in rows] == [*suite.HELD_OUT, f"champion:{ck}"]


def test_gpu_tournament_elo_and_matches(tmp_path, monkeypatch):
    a, b, out = _ckpt(tmp_path, "a.pt"), _ckpt(tmp_path, "b.pt"), tmp_path / "elo.csv"
    monkeypatch.setattr(sys, "argv", ["t", "--ckpts", str(a), str(b), "--bots", "scripted", "--games", "2", "--game-time", "2",
                                      "--device", "cpu", "--out", str(out)])
    gpu_tournament.main()
    elo = {r["player"]: r for r in csv.DictReader(open(out))}
    assert set(elo) == {"random", "scripted", "a", "b"} and float(elo["random"]["elo"]) == 0
    assert len(list(csv.DictReader(open(tmp_path / "elo_matches.csv")))) == 6


def test_run_snapshots_every(tmp_path):
    (tmp_path / "pool").mkdir()
    for s in range(5):
        (tmp_path / "pool" / f"snap_{s:011d}.pt").touch()
    assert len(gpu_tournament.run_snapshots(tmp_path, 2)) == 3

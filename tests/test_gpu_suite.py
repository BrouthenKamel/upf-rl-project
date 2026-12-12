import csv
import sys

import numpy as np
import torch

from env.batched import BatchedMatch
from env.rules import STANDARD_RULES
from marl.eval import bots, crossplay, scoring, setpieces, tournament
from marl.eval.common import parse_labeled, team_name
from rl.common.nets import tanh_mlp as mlp


def _checkpoint(tmp_path, name, n=2, hidden=(16,)):
    din = BatchedMatch(n, 1, rules=STANDARD_RULES).obs_dim + n
    checkpoint = {"actor": mlp(din, hidden, 5, 0.01).state_dict(), "log_std": torch.zeros(5),
                  "obs_rms": {"mean": np.zeros(din - n), "var": np.ones(din - n), "count": 1.0},
                  "obs_dim": din, "act_dim": 5, "hidden": hidden, "team_size": n, "rules": STANDARD_RULES,
                  "actions": "motor", "arch": "mlp", "mirror": False, "geometry_features": False,
                  "per_choice_directions": False}
    path = tmp_path / name
    torch.save(checkpoint, path)
    return path


def test_parse_labeled_and_team_name():
    assert parse_labeled(["a=x/y/model.pt", "b=direct"]) == {"a": "x/y/model.pt", "b": "direct"}
    assert team_name("runs/marl/foo/model.pt") == "foo" and team_name("snap.pt") == "snap" and team_name("press") == "press"


def test_tournament_elo_and_matches(tmp_path, monkeypatch):
    a, b, out = _checkpoint(tmp_path, "a.pt"), _checkpoint(tmp_path, "b.pt"), tmp_path / "elo.csv"
    monkeypatch.setattr(sys, "argv", ["t", "--ckpts", str(a), str(b), "--scripted", "direct", "--games", "2", "--game-time", "2",
                                      "--device", "cpu", "--out", str(out)])
    tournament.main()
    elo = {r["player"]: r for r in csv.DictReader(open(out))}
    assert set(elo) == {"random", "direct", "a", "b"} and float(elo["random"]["elo"]) == 0
    assert len(list(csv.DictReader(open(tmp_path / "elo_matches.csv")))) == 6
    table = list(csv.DictReader(open(tmp_path / "elo_table.csv")))
    assert len(table) == 4 and all(int(r["P"]) == 6 for r in table)


def test_crossplay_writes_pairs_and_elo(tmp_path):
    a, out = _checkpoint(tmp_path, "a.pt"), tmp_path / "cross.csv"
    crossplay.main(["--out", str(out), "--games", "2", "--game-time", "2", "--device", "cpu", "--team-size", "2", f"a={a}", "b=press", "c=random"])
    rows = list(csv.DictReader(open(out)))
    assert [(r["a"], r["b"]) for r in rows[:3]] == [("a", "b"), ("a", "c"), ("b", "c")]
    assert {r["b"] for r in rows[3:]} == {"a", "b", "c"}


def test_bots_writes_every_opponent(tmp_path):
    a, out = _checkpoint(tmp_path, "a.pt"), tmp_path / "bots.csv"
    bots.main(["--out", str(out), "--games", "2", "--game-time", "2", "--device", "cpu", "--team-size", "2", f"a={a}"])
    assert [r["opp"] for r in csv.DictReader(open(out))] == ["possession", "direct", "counter", "press", "self"]


def test_setpieces_counts_goals(tmp_path, capsys):
    a = _checkpoint(tmp_path, "a.pt")
    setpieces.main(["--a", str(a), "--b", "direct", "--team-size", "2", "--games", "2", "--seconds", "3", "--device", "cpu"])
    assert "goals/game" in capsys.readouterr().out


def test_scoring_finishing_rates():
    rates = scoring.finishing(STANDARD_RULES, games=4, device="cpu")
    assert all(0 <= r <= 1 for r in rates.values()) and ("shoot now", 8, 0.0) in rates


def test_league_table_points_and_tiebreak():
    h = lambda w, d, l, gf, ga: {"win": w, "draw": d, "loss": l, "goals_for": gf, "goals_against": ga}
    played = [("x", "y", h(0.5, 0.0, 0.5, 2.0, 1.0)),
              ("x", "z", h(0.0, 1.0, 0.0, 0.0, 0.0)), ("y", "z", h(0.0, 1.0, 0.0, 1.0, 1.0))]
    table = tournament.league_table(played, 2)
    assert [r[0] for r in table] == ["x", "y", "z"]  # x and y both 5 pts: x ahead on goal difference
    assert table[0][1:] == (4, 1, 2, 1, 4, 2, 2, 5) and table[2][1:] == (4, 0, 4, 0, 2, 2, 0, 4)


def test_run_snapshots_every(tmp_path):
    (tmp_path / "snapshots").mkdir()
    for s in range(5):
        (tmp_path / "snapshots" / f"snap_{s:011d}.pt").touch()
    assert len(tournament.run_snapshots(tmp_path, 2)) == 3

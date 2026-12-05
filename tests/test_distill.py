import torch

from env.batched import BatchedMatch
from gameai.distill import NAMES, distill, features, tree_team
from marl.gpu_eval import play_games, torch_team
from rl.ppo.train import mlp


def tiny_ckpt(n=2, hidden=(16,)):
    bm = BatchedMatch(n, 1, "cpu")
    din = bm.obs_dim + n
    return {"actor": mlp(din, list(hidden), 5, 0.01).state_dict(), "log_std": torch.zeros(5),
            "obs_rms": {"mean": torch.zeros(bm.obs_dim).numpy(), "var": torch.ones(bm.obs_dim).numpy(), "count": 1.0},
            "obs_dim": din, "act_dim": 5, "hidden": list(hidden), "team_size": n, "agent_ids": True}


def test_features_shape_and_closest_flag():
    bm = BatchedMatch(2, 4, "cpu", p_random=1.0)
    f = features(bm.reset()[:, :2], bm.diag)
    assert f.shape == (4, 2, len(NAMES)) and torch.isfinite(f).all()
    assert (f[..., NAMES.index("closest_to_ball")].sum(-1) <= 1).all()


def test_distill_and_play():
    teacher = torch_team(tiny_ckpt(), "cpu", deterministic=True)
    tree = distill(teacher, 2, depth=3, iters=2, games=4, game_time=2.0)
    out = play_games(tree_team(tree, 1.0), teacher, 2, games=2, game_time=2.0, device="cpu")
    assert 0.0 <= out["score"] <= 1.0

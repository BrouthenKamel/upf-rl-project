import pytest
import torch

from marl import train
from marl.gpu_eval import torch_team


@pytest.mark.parametrize("extra", [["--arch", "mlp", "--main-exploiters", "1", "--league-exploiters", "1", "--bots", "rusher", "--p-bot", "0.2"],
                                   ["--arch", "entity"], ["--first-goal", "--episode-time", "1"], ["--mirror", "--hybrid-kick", "0.1"]])
def test_league_trainer_runs_on_cpu_and_saves_playable_checkpoints(tmp_path, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    train.main(["--device", "cpu", "--team-size", "2", "--num-envs", "8", "--blocks", "4", "--num-steps", "8",
                "--game-time", "2", "--total-steps", "512", "--snapshot-every", "2", "--eval-every", "4", "--eval-games", "4",
                "--exploiter-updates", "3", "--minibatch-size", "64", "--run-name", "t", *extra])
    ck = torch.load(tmp_path / "runs/marl/t/model.pt", weights_only=False)
    act = torch_team(ck, "cpu")
    obs = torch.rand(3, 2, 2 * 2 * 7 + 17) * 2 - 1
    assert act(obs).shape == (3, 2, 5)
    assert len(list((tmp_path / "runs/marl/t/pool").glob("*.pt"))) >= 2


def test_hybrid_kick_likelihood_masks_kick_terms():
    from marl.nets import hybrid_log_prob, hybrid_sample, hybrid_to_env
    d = torch.distributions.Normal(torch.randn(64, 6), torch.full((64, 6), 0.5))
    a = hybrid_sample(d)
    assert set(a[:, 3].unique().tolist()) <= {0.0, 1.0}
    move = d.log_prob(a)[:, :3].sum(-1)
    assert torch.allclose(hybrid_log_prob(d, a, torch.zeros(64)), move)  # out of reach: only the move terms
    k = a[:, 3]
    p = torch.sigmoid(d.mean[:, 3])
    full = move + torch.log(torch.where(k > 0.5, p, 1 - p)) + k * d.log_prob(a)[:, 4:].sum(-1)
    assert torch.allclose(hybrid_log_prob(d, a, torch.ones(64)), full, atol=1e-5)
    env = hybrid_to_env(a)
    assert ((env[:, 3] > 0) == (k > 0.5)).all() and env.shape == (64, 5)

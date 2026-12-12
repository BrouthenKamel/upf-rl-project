# Contributing

Contributions are welcome: new rules, scripted teams, drills, learners, evaluation tools, or fixes.

## Workflow
1. Branch off `main` with a short descriptive name (`feature/pass-reward`, `fix/keeper-dive`).
2. Keep each pull request focused on one change, with a description of what it does and how it was checked.
3. Run the tests before opening it: `python -m pytest tests/` (add `CUDA_VISIBLE_DEVICES=""` to run on the CPU only; GPU-specific tests then skip).

## Code style
- Small modules, plain functions, few abstractions. The code should read without comments; comment only what is not obvious (a units convention, a reason).
- Tensors stay on the device: the batched env, the scripted teams and the macro controller run inside CUDA graphs, so no host syncs (`.item()`, Python branches on tensor values) in their step functions.
- Names say what things are: descriptive flags, config keys and variables, no run codes or version numbers in code.
- New behaviour is opt-in: a new rule, reward term or training flag defaults to the old behaviour, so published checkpoints keep loading (`tests/test_checkpoints.py` checks every one of them).

## Common extensions
| Adding | Where | Test |
|---|---|---|
| A rule | an entry with a value that changes nothing in `RULE_SPECS` ([env/rules.py](env/rules.py)), implemented in `BatchedMatch` ([env/batched.py](env/batched.py)); extend `mirror_signs` if it adds an observation | `tests/test_rules.py` |
| A reward term | `REWARDS` and `_keeper_potential` / `_potentials` in [env/batched.py](env/batched.py), a flag in [marl/train/config.py](marl/train/config.py); keep it potential-based | `tests/test_rules.py` |
| A scripted team | a `Style` in `STYLES` ([gameai/teams.py](gameai/teams.py)), or any factory `fn(match) -> team(obs) -> actions` | `tests/test_teams.py` |
| A drill | a generator and a time cap in `TASKS` ([env/scenarios.py](env/scenarios.py)) | `tests/test_scenarios.py` |
| An evaluation | a module in [marl/eval/](marl/eval/) built on `marl.play.play_games` and `marl/eval/common.py` | `tests/test_gpu_suite.py` |

## Experiments
Training outputs go to `runs/` (ignored by git). A run worth keeping is published to [docs/logs/](docs/logs/README.md) with its `model.pt`, `config.json` and `progress.csv`. Videos are rendered with the game's viewer (`python -m env.simulation ... --out docs/media/<topic>/<name>.mp4`) and listed in [docs/media/README.md](docs/media/README.md). The evaluation protocol is in [docs/kb/evaluation.md](docs/kb/evaluation.md).

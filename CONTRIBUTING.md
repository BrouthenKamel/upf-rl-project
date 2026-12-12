# Contributing

Contributions are welcome: new rules, scripted teams, drills, learners, evaluation tools, or fixes.

## Workflow
1. Branch off `main` with a short descriptive name (`feature/pass-reward`, `fix/keeper-dive`).
2. Keep each pull request focused on one change, with a description of what it does and how it was checked.
3. Run the tests before opening it: `python -m pytest tests/` (add `CUDA_VISIBLE_DEVICES=""` to run on the CPU only; GPU-specific tests then skip).

## Code style
- Small modules, plain functions, few abstractions. The code should read without comments; comment only what is not obvious (a units convention, a reason).
- Tensors stay on the device: the batched env, the scripted teams and the macro controller run inside CUDA graphs, so no host syncs (`.item()`, Python branches on tensor values) in their step functions.
- New behaviour is opt-in: a new rule, reward term or training flag defaults to the old behaviour, so published checkpoints keep loading (`tests/test_checkpoints.py` checks every one of them).

## Common extensions
| Adding | Where | Test |
|---|---|---|
| A rule | a key with a no-op default in `RULES` ([env/batched.py](env/batched.py)), optionally a preset in `PRESETS`; extend `mirror_signs` if it adds an observation | `tests/test_rules.py` |
| A reward term | `REWARDS` and `_keeper_potential` / `_potentials` in [env/batched.py](env/batched.py), a flag in [marl/train.py](marl/train.py); keep it potential-based | `tests/test_rules.py` |
| A scripted team | a factory `fn(bm) -> team(obs) -> actions` registered in `BOTS` ([gameai/batched_bots.py](gameai/batched_bots.py)) | `tests/test_batched_bots.py` |
| A drill | a generator and a time cap in `TASKS` ([env/scenarios.py](env/scenarios.py)) | `tests/test_scenarios.py` |
| An evaluation | a module in [marl/eval/](marl/eval/) built on `marl.gpu_eval.play_games` | `tests/test_gpu_suite.py` |

## Experiments
Training outputs go to `runs/` (ignored by git). To publish a run, list it in [docs/logs/manifest.txt](docs/logs/manifest.txt) and run `python docs/logs/publish.py`. Videos are rendered with the game's viewer (`python -m env.simulation ... --out docs/media/<topic>/<name>.mp4`) and listed in [docs/media/README.md](docs/media/README.md). The evaluation protocol is in [kb/evaluation.md](docs/kb/evaluation.md).

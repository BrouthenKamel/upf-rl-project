# marl-football-2d

**Four-a-side football with continuous physics, learned from self-play on a single laptop GPU.**

<p align="center">
  <img src="docs/media/highlights/r7_goals.gif" width="720" alt="The learned team (red) scoring against a scripted team (blue)">
  <br><em>The learned team (red) works the ball forward and scores against the direct-style scripted team (blue), rendered by the game's own viewer.</em>
</p>

This repository contains a continuous 2D football simulator, four scripted teams with distinct styles, and a league trainer. Running thousands of matches at once on the GPU, the trainer learns a team that passes, finishes its chances and defends its goal. The project started from an environment on which PPO and SAC could not learn. It ended with a 4v4 team that beats all four scripted teams in ten-minute games after 100M steps (about 50 minutes) of training from scratch, and a paper on what made the difference.

- **Paper:** [Learning Team Play in Continuous Football on a Single GPU: What Matters, What Does Not, and How to Tell](docs/paper/main.pdf), a 5-page workshop paper.
- **Journey:** [how we got here, in 14 stages](docs/kb/journey.md), including the negative results.
- **Docs:** the knowledge base, [kb/](docs/kb/README.md): environment, training, evaluation, results.

## Highlights

| | |
|---|---|
| **Simulator** | Batched PyTorch, captured as CUDA graphs. Training runs at 40–60k game steps/s on an RTX 4070 laptop GPU. Ball control, tackles, keepers, stamina, throw-ins, corners and kickoffs. |
| **Rules** | Calibrated without a learner: every rule change matches a policy-free measurement ([kb/environment.md](docs/kb/environment.md)). |
| **Agent** | Shared-parameter PPO over football macro-actions (move, get ball, dribble, shoot, pass to a teammate), with a learned residual on the scripted shot, geometry features and a mirror-symmetric network. |
| **League** | 50% self-play, 30% past snapshots and 20% scripted teams, opponents chosen by prioritized fictitious self-play (PFSP), drills are available but off: they hurt ([results](docs/kb/results.md#from-scratch-ablations)). |
| **Result** | After 100M steps from scratch: 0.64–0.88 (win + ½ draw) against all four scripted styles in ten-minute games, and 0.78 against r7, our 2.15B-step staged team. |
| **Ablations** | Mirror symmetry, reward shaping and scripted opponents matter; macro-actions and geometry features change the style more than the strength; drills hurt. |

**Our teams against the scripted teams** (final rules `real6`, 10-minute games, 128 games, greedy play; score = win + ½ draw; [results](docs/kb/results.md)):

| Team | possession | direct | counter | press |
|---|---|---|---|---|
| **No drills**, 100M steps from scratch ([model](docs/logs/marl/abl_nodrills/model.pt)) | **0.64** | **0.88** | **0.80** | **0.82** |
| r7, staged over 2.15B steps ([model](docs/logs/marl/r7/model.pt)) | 0.42 | 0.75 | 0.70 | 0.79 |

## Videos
All videos are rendered with the game's own pygame viewer; the full index is in [docs/media/README.md](docs/media/README.md).

| The final team | How it started |
|---|---|
| [The 100M-step team beats the possession style 3-1](docs/media/highlights/nodrills_vs_pro_possession_goals.mp4) · [r7: five goals against the direct style](docs/media/highlights/r7_vs_pro_direct_goals.mp4) · [goals against the possession style](docs/media/highlights/r7_vs_pro_possession_goals.mp4) · [against the press style](docs/media/highlights/r7_vs_pro_press_goals.mp4) | [3v3 league vs a scripted team](docs/media/selfplay/league_3v3.mp4): the "blob" era |
| [A full 10-minute game vs possession](docs/media/final/r7_vs_pro_possession_10min.mp4) · [against itself](docs/media/final/r7_vs_self.mp4) | [Single-agent striker vs keeper](docs/media/single_agent/compare.mp4): PPO, SAC, DDPG |

## Quick start
```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"        # add a CUDA build of torch for GPU training: see SETUP.md

# watch the best team play the strongest scripted team (live window; --out x.mp4 to record)
python -m env.simulation --red docs/logs/marl/abl_nodrills/model.pt --blue pro_possession --rules real6 --deterministic

# train the best recipe from scratch (100M steps, about 50 min on a laptop RTX 4070)
python -m marl.train --run-name my_team --team-size 4 --rules real6 --actions high --obs-features geo --heads 3 \
  --shot residual --mirror --p-self 0.5 --p-bot 0.2 --bots pro_possession,pro_direct,pro_counter,pro_press \
  --proximity 1 --progress 0 --spacing 1 --keeper-shaping 1 --possession-shaping 1 --touch-reward 0.5 \
  --anneal-shaping 80e6 --shaping-floor 0.25 --total-steps 100e6 --pool-max 8 --no-pool-graphs

# evaluate it against the four scripted teams and head to head
python -m marl.eval.bots --rules real6 --deterministic --game-time 600 --games 128 --out eval.csv mine=runs/marl/my_team/model.pt
python -m marl.eval.crossplay --rules real6 --deterministic --game-time 600 --games 256 --out h2h.csv \
  mine=runs/marl/my_team/model.pt best=docs/logs/marl/abl_nodrills/model.pt

python -m pytest tests/           # physics, rules, bots, training, and every published checkpoint still loading
```

## Repository layout
| Path | What it holds |
|---|---|
| [env/](env/) | The game: batched GPU simulator (`batched.py`), PettingZoo reference env (`environment.py`, `engine.py`), drills (`scenarios.py`), single-agent tasks (`tasks.py`), viewer (`simulation.py`) |
| [gameai/](gameai/) | Scripted teams (`strong_bots.py`, registry in `batched_bots.py`) and the macro-action controller with geometry features (`macro.py`) |
| [marl/](marl/) | League trainer (`train.py`), networks (`nets.py`), batched games (`gpu_eval.py`), drill teacher, team-size transfer; `eval/`: evaluation and diagnostics; `cloud/`: optional Modal launcher |
| [rl/](rl/) | Single-agent PPO, SAC and DDPG with analysis tools |
| [tests/](tests/) | pytest suite, including a check that every published checkpoint still loads and plays |
| [docs/](docs/) | Paper ([`paper/`](docs/paper/main.tex); figures from `python docs/paper/figures.py`), published logs and checkpoints ([`logs/`](docs/logs/README.md)), videos ([`media/`](docs/media/README.md)) |
| [kb/](docs/kb/) | Knowledge base: journey, environment, training, evaluation, results; the raw lab notebook (`docs/kb/notebook/`) |
| [playground/](playground/) | Notebooks: manual play, physics tuning, pitch scaling |
| `runs/` | Training outputs (git-ignored); runs worth keeping are published to `docs/logs/` |

## The journey in brief
1. **The environment was the bug.** A kick reward on every touch and one-sided action bounds explained why PPO and SAC had failed. After the fixes, SAC scores 96% as a lone striker.
2. **Self-play produced a blob.** Teams swarmed the ball, because the rules rewarded kick-and-rush and a shaping bug paid both sides at every goal.
3. **The GPU league.** A batched simulator made 100M-step experiments take an hour instead of days. Seed variance exceeded the differences between league schemes.
4. **Rules decide what can be learned.** When nobody could score, nothing improved. Rules were then recalibrated on in-game measurements: finishing, dribbling, the keeper.
5. **Football actions plus a learned correction.** Macro-actions, geometry features and a residual shot produced the final team, r7.
6. **Honest evaluation.** Ten-minute games, greedy play, full-state resumes, and closing a set-piece loophole behind 29% of the team's goals.
7. **Ablations from scratch.** Symmetry, shaping and scripted opponents matter. Removing the drills we had kept all along gave the best team of the project in 100M steps.

The full story, with numbers, is in [kb/journey.md](docs/kb/journey.md).

## Citation
```bibtex
@misc{marlfootball2d,
  title  = {Learning Team Play in Continuous Football on a Single GPU: What Matters, What Does Not, and How to Tell},
  author = {marl-football-2d contributors},
  year   = {2026}
}
```

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) and [SETUP.md](SETUP.md). Released under the [MIT License](LICENSE).

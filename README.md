# marl-football-2d

**Four-a-side football with continuous physics, learned from self-play on a single laptop GPU.**

<p align="center">
  <img src="docs/media/league/motor_500m_goal.gif" width="720" alt="The learned team (red) scoring against the possession-style scripted team (blue)">
  <br><em>The league winner (red), trained on raw motor commands, scores against the possession-style scripted team (blue). Rendered by the game's own viewer.</em>
</p>

This repository contains a continuous 2D football simulator, four scripted teams with distinct styles, and a league
trainer that runs thousands of matches at once on the GPU. From scratch it learns 4v4 teams that pass, carry the ball,
finish their chances and defend their goal. The project started from an environment on which PPO and SAC could not
learn; it ended with a team that wins a league against every scripted style, and a paper on what made the difference.

- **Paper:** [Macro-Actions Learn Fast, Motor Control Learns Further](docs/paper/main.pdf), a 5-page workshop paper.
- **Journey:** [how we got here, in 15 stages](docs/kb/journey.md), including the negative results.
- **Docs:** the knowledge base, [docs/kb/](docs/kb/README.md): environment, training, evaluation, results.

## Highlights

| | |
|---|---|
| **Simulator** | Batched PyTorch, captured as CUDA graphs: 40–60k game steps/s on a laptop RTX 4070. Ball control, tackles, diving keepers, stamina, throw-ins, corners and kickoffs. |
| **Rules** | Calibrated without a learner: every rule change matches a policy-free measurement ([environment](docs/kb/environment.md#rules)). |
| **Agent** | Shared-parameter PPO with a mirror-symmetric network, on either football macro-actions (move, get ball, dribble, shoot, pass to a teammate, run by a scripted controller) or raw motor commands. |
| **League** | 50% self-play, 30% past snapshots and 20% scripted teams, opponents chosen by prioritized fictitious self-play. |
| **Result** | Macro-actions learn fast: the best team at 100M steps (50 min). Motor control learns further: after 500M steps (2.5 h) it wins the final league and beats every scripted style 0.82–0.89 (win + ½ draw). |
| **Ablations** | Mirror symmetry, reward shaping and scripted opponents matter; the drill curriculum we had kept all along hurt. |

**The final league** (256 ten-minute games per pair, 3 points for a win, [results](docs/kb/results.md)):

| Pos | Team | W | D | L | GF | GA | GD | Pts |
|---|---|---|---|---|---|---|---|---|
| 1 | **Motor control, 500M steps** ([model](docs/logs/teams/motor_500m/)) | 1214 | 246 | 332 | 5222 | 2356 | +2866 | **3888** |
| 2 | Macro-actions, 100M steps ([model](docs/logs/ablations/no_drills/)) | 1166 | 309 | 317 | 3823 | 1799 | +2024 | 3807 |
| 3 | Possession (scripted) | 873 | 408 | 511 | 2659 | 2018 | +641 | 3027 |
| 4 | Staged, macro-actions, 2.15B steps ([model](docs/logs/teams/staged/)) | 808 | 438 | 546 | 2459 | 1832 | +627 | 2862 |
| 5 | Macro-actions, 500M steps ([model](docs/logs/teams/macro_500m/)) | 439 | 435 | 918 | 1843 | 3242 | −1399 | 1752 |
| 6 | Counter (scripted) | 377 | 417 | 998 | 1431 | 2969 | −1538 | 1548 |
| 7 | Direct (scripted) | 356 | 451 | 985 | 1470 | 3110 | −1640 | 1519 |
| 8 | Press (scripted) | 340 | 486 | 966 | 1195 | 2776 | −1581 | 1506 |

## Videos
Every video is rendered with the game's own pygame viewer; the full index, with what each one shows, is in
[docs/media/README.md](docs/media/README.md).

| | |
|---|---|
| **The league winner** | goals against [possession](docs/media/league/motor_500m_vs_possession_goals.mp4) · [direct](docs/media/league/motor_500m_vs_direct_goals.mp4) · [counter](docs/media/league/motor_500m_vs_counter_goals.mp4) · [press](docs/media/league/motor_500m_vs_press_goals.mp4) · [the 100M macro-action team](docs/media/league/motor_500m_vs_macro_100m_goals.mp4) · [the 500M macro-action team](docs/media/league/motor_500m_vs_macro_500m_goals.mp4) |
| **How it learned** | [the same run at 10M, 100M and 500M steps](docs/media/progression/motor_10m_100m_500m.mp4) against the possession team |
| **The game** | [keeper saves](docs/media/game/saves.mp4) · [tackles](docs/media/game/tackles.mp4) · [set pieces](docs/media/game/set_pieces.mp4) |
| **The scripted teams** | [possession vs press](docs/media/scripted/possession_vs_press.mp4) · [direct vs counter](docs/media/scripted/direct_vs_counter.mp4) |
| **Ablations** | [full recipe vs no mirror symmetry](docs/media/ablations/full_vs_no_mirror_goals.mp4) · [goals-only reward](docs/media/ablations/goals_only_vs_possession.mp4) · [motor vs macro at 100M steps](docs/media/ablations/motor_vs_macro_100m.mp4) |
| **Where it started** | [the 3v3 "blob"](docs/media/history/league_3v3.mp4) · [single-agent striker vs keeper](docs/media/history/single_agent_compare.mp4) |

## Quick start
```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"        # add a CUDA build of torch for GPU training: see SETUP.md

# watch the league winner play the strongest scripted team (live window; --out x.mp4 to record)
python -m env.simulation --red docs/logs/teams/motor_500m/model.pt --blue possession --deterministic

# train the recommended recipe from scratch: macro-actions, 100M steps, about 50 min on a laptop RTX 4070
python -m marl.train --run-name my_team --total-steps 100e6
# ... or motor control, which needs longer: about 2.5 h for 500M steps
python -m marl.train --run-name my_motor_team --actions motor --total-steps 500e6 --hours 3

# put it in a league with the published teams and the scripted ones
python -m marl.eval.tournament --deterministic --game-time 600 --games 128 --out league.csv \
  --ckpts runs/marl/my_team/model.pt docs/logs/teams/motor_500m/model.pt --scripted possession direct counter press

python -m pytest tests/           # physics, rules, scripted teams, training, and every published checkpoint
```

## Repository layout
| Path | What it holds |
|---|---|
| [env/](env/) | The game: batched GPU simulator (`batched.py`), its rules (`rules.py`), the PettingZoo reference env (`environment.py`, `engine.py`), drills (`scenarios.py`), single-agent tasks (`tasks.py`), viewer (`simulation.py`) |
| [gameai/](gameai/) | The scripted teams (`teams.py`), the macro-action controller (`controller.py`), geometry features (`features.py`) |
| [marl/](marl/) | League trainer (`train/`), networks (`nets.py`), checkpoints as teams (`policy.py`), batched games (`play.py`), football metrics, drill teacher; `eval/`: league and evaluation tools; `cloud/`: optional Modal launcher |
| [rl/](rl/) | Single-agent PPO, SAC and DDPG with analysis tools |
| [tests/](tests/) | pytest suite, including a check that every published checkpoint loads and plays |
| [docs/](docs/) | The paper ([`paper/`](docs/paper/), data and figures included), published runs ([`logs/`](docs/logs/README.md)), videos ([`media/`](docs/media/README.md)), knowledge base ([`kb/`](docs/kb/README.md)) |
| [playground/](playground/) | Notebooks: manual play, physics tuning, pitch scaling |
| `runs/` | Training outputs (git-ignored) |

## The journey in brief
1. **The environment was the bug.** A kick reward on every touch and one-sided action bounds explained why PPO and SAC had failed. After the fixes, SAC scores 96% as a lone striker.
2. **Self-play produced a blob.** Teams swarmed the ball, because the rules rewarded kick-and-rush and a shaping bug paid both sides at every goal.
3. **The GPU league.** A batched simulator made 100M-step experiments take an hour instead of days. Seed variance exceeded the differences between league schemes.
4. **Rules decide what can be learned.** When nobody could score, nothing improved. Rules were then recalibrated on in-game measurements: finishing, dribbling, the keeper.
5. **Football actions plus a learned correction.** Macro-actions, geometry features and a residual shot produced a staged team trained over 2.15B steps.
6. **Honest evaluation.** Ten-minute games, greedy play, full-state resumes, and closing a set-piece loophole behind 29% of the team's goals.
7. **Ablations from scratch.** Symmetry, shaping and scripted opponents matter. Removing the drills we had kept all along gave a better team in 100M steps than the staged one.
8. **A league, and a long run per action space.** Macro-actions peaked early and then declined; motor control kept learning, discovered carrying the ball, and won.

The full story, with numbers, is in [docs/kb/journey.md](docs/kb/journey.md).

## Citation
```bibtex
@misc{marlfootball2d,
  title  = {Macro-Actions Learn Fast, Motor Control Learns Further},
  author = {marl-football-2d contributors},
  year   = {2026}
}
```

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) and [SETUP.md](SETUP.md). Released under the [MIT License](LICENSE).

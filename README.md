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

- **Project Website (GitHub Pages):** [brouthenkamel.github.io/upf-rl-project/](https://brouthenkamel.github.io/upf-rl-project/) (Landing page, Web Report, and Interactive Slides).
- **Technical Report (PDF):** [Learning 2D Football from Scratch](docs/report/report.pdf), unified UPF EMAI Reinforcement Learning course report covering both Part A (single-agent) and Part B (4v4 multi-agent).
- **Journey:** [how we got here, in 15 stages](docs/kb/journey.md), including the negative results.
- **Docs:** the knowledge base, [docs/kb/](docs/kb/README.md): environment, training, evaluation, results.

## Highlights

| | |
|---|---|
| **Simulator** | Batched PyTorch, captured as CUDA graphs: 40–60k game steps/s on a laptop RTX 4070. Ball control, tackles, diving keepers, stamina, throw-ins, corners and kickoffs. |
| **Rules** | Calibrated without a learner: every rule change matches a policy-free measurement ([environment](docs/kb/environment.md#rules)). |
| **Agent** | Shared-parameter PPO with a mirror-symmetric network, on either football macro-actions (move, get ball, dribble, shoot, pass to a teammate, run by a scripted controller) or raw motor commands. |
| **League** | 50% self-play, 30% past snapshots and 20% scripted teams, opponents chosen by prioritized fictitious self-play. |
| **Result** | Macro-actions learn fast: a strong team at 100M steps (about an hour). Motor control learns further: after 500M steps (3.5 h) it wins the final league, beating every scripted style 0.99–1.00 (win + ½ draw) and the macro-action team 0.98. |
| **Ablations** | Mirror symmetry, reward shaping and scripted opponents matter; the drill curriculum we had kept all along hurt. |

**The final league** (256 ten-minute games per pair, 3 points for a win, [results](docs/kb/results.md)):

| Pos | Team | W | D | L | GF | GA | GD | Pts |
|---|---|---|---|---|---|---|---|---|
| 1 | **Motor control, 500M steps** ([model](docs/logs/teams/motor_500m/)) | 1267 | 10 | 3 | 11671 | 1474 | +10197 | **3811** |
| 2 | Possession (scripted) | 628 | 242 | 410 | 1991 | 2737 | −746 | 2126 |
| 3 | Macro-actions, 500M steps ([model](docs/logs/teams/macro_500m/)) | 431 | 264 | 585 | 1719 | 2730 | −1011 | 1557 |
| 4 | Direct (scripted) | 304 | 277 | 699 | 1143 | 4037 | −2894 | 1189 |
| 5 | Press (scripted) | 259 | 337 | 684 | 966 | 3652 | −2686 | 1114 |
| 6 | Counter (scripted) | 243 | 286 | 751 | 1003 | 3863 | −2860 | 1015 |

Motor control loses 3 of its 1280 games; the macro-action team trained for the same budget beats three of the
scripted teams but loses to the possession team.

## Videos
Every video is rendered with the game's own pygame viewer; the full index, with what each one shows, is in
[docs/media/README.md](docs/media/README.md).

| | |
|---|---|
| **The league winner** | goals against [possession](docs/media/league/motor_500m_vs_possession_goals.mp4) · [direct](docs/media/league/motor_500m_vs_direct_goals.mp4) · [counter](docs/media/league/motor_500m_vs_counter_goals.mp4) · [press](docs/media/league/motor_500m_vs_press_goals.mp4) · [the 100M macro-action team](docs/media/league/motor_500m_vs_macro_100m_goals.mp4) · [the 500M macro-action team](docs/media/league/motor_500m_vs_macro_500m_goals.mp4) |
| **The macro-action teams** | [500M steps](docs/media/league/macro_500m_vs_possession_goals.mp4) and [100M steps](docs/media/league/macro_100m_vs_possession_goals.mp4) against the possession team |
| **How it learned** | [the same run at 10M, 250M and 500M steps](docs/media/progression/motor_10m_250m_500m.mp4) against the possession team |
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

# train the recommended recipe from scratch: macro-actions, 100M steps, about 1 h 10 min on a laptop RTX 4070
python -m marl.train --run-name my_team --total-steps 100e6
# ... or motor control, which needs longer: about 3.5 h for 500M steps
python -m marl.train --run-name my_motor_team --actions motor --total-steps 500e6 --hours 4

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
| [docs/](docs/) | Landing page ([`index.html`](docs/index.html)), unified report ([`report/`](docs/report/), LaTeX + PDF + web edition + data + figures), slides ([`site/`](docs/site/)), published runs ([`logs/`](docs/logs/README.md)), videos ([`media/`](docs/media/README.md)), knowledge base ([`kb/`](docs/kb/README.md)) |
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
8. **A long run per action space.** Macro-actions learned fast and plateaued; motor control kept learning and discovered carrying the ball into the goal.
9. **Long training, made stable.** The first macro-action run got weaker in full-length games as it trained. Training on games of 1–5 minutes, an entropy bonus on the choice of action and a league that remembers the whole run removed the decline.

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

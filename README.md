# marl-football-2d

A 2D football simulator for multi-agent reinforcement learning research. The environment follows the [PettingZoo](https://pettingzoo.farama.org/) Parallel API, exposes single-agent [Gymnasium](https://gymnasium.farama.org/) tasks, and ships with compact PyTorch trainers for PPO, SAC and DDPG.

## Status: preliminary work

Report: [docs/paper/main.pdf](docs/paper/main.pdf) (2 pages). Background papers: [References](#references).

| `keeper`: PPO, SAC, DDPG on the same episodes | `defender`: SAC (top), PPO (bottom) |
|---|---|
| ![keeper](docs/media/compare.gif) | ![defender](docs/media/defender.gif) |
| [mp4](docs/media/compare.mp4) | [mp4](docs/media/defender.mp4) |

The striker is red; the keeper and defender are blue. Videos play at 2× real time.

- **Environment audited and fixed.** The original version had an exploitable kick reward, `[0,1]` action bounds, non-mass-weighted collisions, broken team mirroring and time limits reported as termination. 45+ tests in [tests/](tests/) now check the physics and rules.
- **`keeper` task** (striker vs scripted goalkeeper). Success on 500 held-out episodes: SAC 96%, PPO 88% (3 seeds each), DDPG 36% (5 seeds, unstable). A scripted striker with privileged state scores 50%.
- **`defender` task** (keeper plus a goal-side defender). From scratch, all learners stay below the scripted striker (28%). SAC warm-started from its `keeper` policy (`--init`) reaches 69% (2 seeds); PPO stays near 20% and DDPG fails.
- **Lessons:**
  - Use difference-form shaping `Φ(s')−Φ(s)`. The γ-form pays a striker that never moves, and PPO converged to never scoring.
  - DDPG needs inverting gradients, a LayerNorm critic, 3-step returns and OU noise.
  - Bootstrap at truncation (time limit), not at termination.
- **Open:** more seeds at equal compute budgets, learned opponents (self-play), and N-vs-N multi-agent training in [marl/](marl/).

Logs and checkpoints of every documented run are in [docs/logs/](docs/logs/): `tensorboard --logdir docs/logs`.

## Components

- [env/](env/) — the continuous-physics football environment.
  - [environment.py](env/environment.py): `FootballEnv`, the PettingZoo `ParallelEnv`. Supports single-team rollouts (`opponent=None`), self-play (`opponent="agents"`), and play against a fixed policy (`opponent=callable`).
  - [engine.py](env/engine.py): rigid-body player and ball dynamics with collisions, friction, kicks, and goal detection.
  - [tasks.py](env/tasks.py): single-agent Gymnasium tasks `open_goal`, `keeper` and `defender`.
  - [opponents.py](env/opponents.py): scripted opponents (random, no-op, `keeper_policy`, `defender_policy`, combined with `make_lineup`).
  - [config.py](env/config.py): stadium dimensions, physics constants, and default reward weights.
  - [schema.py](env/schema.py), [simulation.py](env/simulation.py), [utils.py](env/utils.py): pydantic models and scaling helpers.

- [rl/](rl/) — single-agent training and analysis in plain PyTorch.
  - [rl/ppo/](rl/ppo/), [rl/sac/](rl/sac/), [rl/ddpg/](rl/ddpg/): one `train.py` per algorithm.
  - [rl/common/](rl/common/): env factory, vectorized envs, logger, evaluation, policy loading, GPU replay buffer, CUDA-graph helper, policy transfer (`transfer.py`).
  - [rl/analysis/](rl/analysis/): `final_eval`, `curves`, `trajectories`, `video`, `scripted_baseline`.
  - The earlier RLlib-based PPO/SAC scripts were replaced; they remain in git history.

- [tests/](tests/) — pytest suite for the environment ([test_env.py](tests/test_env.py)) plus a CUDA availability check.

- [docs/](docs/) — [paper/](docs/paper/) (LaTeX source and figures), [media/](docs/media/) (policy videos) and [logs/](docs/logs/) (published runs).

- [playground/](playground/) — Jupyter notebooks for manual scripting, physics tuning, and stadium-size scaling experiments.

- [gridenv/](gridenv/) — earlier grid-based prototype, kept for reference.

- [marl/](marl/), [gameai/](gameai/) — placeholders for upcoming multi-agent algorithms and scripted bots.

## Environment at a glance

`FootballEnv(team_size, opponent, spawn, max_game_time, terminate_on_goal, reward_weights, pitch_players, opponent_size, render_mode)`

- **Agents.** `team{0,1}_player{i}` (PettingZoo IDs). Set `team_size` for `NvN` matches (`opponent_size` for unequal teams). `opponent` is `None`, `"agents"` or a callable policy controlling team 1.
- **Spawn.** `spawn` is `"kickoff"`, `"random"` or a callable `(rng, env) -> (positions, orientations, ball_pos, ball_vel)`; it is also used to restart play after a goal. `pitch_players` sizes the pitch for a given number of players.
- **Team frame.** Each team observes the pitch in its own frame: team 1 sees the world rotated by 180 degrees, so every team sees itself attacking right and one policy can play either side. Actions are body-relative and need no mirroring.
- **Observation.** `Box(-1, 1)` float32 vector per agent: 7 features per player (position, velocity, cos, sin of heading, angular velocity; self first, then teammates, then opponents), ball (position, velocity; 4), ego-frame ball (bearing cos/sin, distance, relative velocity; 5), ego opponent goal (bearing cos/sin, distance; 3), ego own goal (3), can-kick flag (1), time left (1).
- **Action.** `Box(-1, 1, (5,))` = `[forward, lateral, turn, kick_power, kick_angle]`. `kick_power <= 0` means no kick; `kick_angle` is relative to the heading. Limits come from [env/config.py](env/config.py).
- **Rewards.** Sparse goal reward (`+goal` scored, `-goal` conceded) plus potential-based shaping (ball proximity, ball progress toward the opponent goal) with configurable `gamma`. Shaping is zero by default in `FootballEnv`; set it via `reward_weights`. Per-component breakdowns are in `info["reward_components"]`.
- **Termination.** The time limit is truncation, not termination. With `terminate_on_goal=True` a goal terminates the episode; otherwise play restarts.

### Single-agent tasks

[env/tasks.py](env/tasks.py) wraps `FootballEnv` as a Gymnasium env: one Striker (team 0) attacks the right goal, 30 s limit, the episode terminates on the first goal.

- `open_goal`: Striker alone.
- `keeper`: Striker vs a scripted Keeper standing in front of the goal.
- `defender`: `keeper` plus a scripted Defender that marks goal-side of the ball, tackles within 2.5 m, and clears (only within 20 m of its goal; 0.85× speed). `defender_speed_range` randomizes its speed per episode.

Spawn: the Striker anywhere in the left 60% of the pitch with a random heading, the ball at rest in the middle-attacking zone (at least 3 m from the Striker). Default rewards (`DEFAULT_REWARDS`): goal 10, ball proximity 1, ball progress 5, gamma 1. `info["is_success"]` is true when the Striker scores.

### Scripted opponents

`random` (uniform actions), `noop` (does nothing), `keeper` (tracks the ball between its goal and the ball, rushes and clears when the ball is close) and `defender` (see above). All act through the same observation/action interface as learners, so a learned policy can replace them.

## Quick start

Install everything as described in [SETUP.md](SETUP.md), then a PettingZoo rollout:

```python
from env import FootballEnv, make_random_opponent

env = FootballEnv(team_size=2, opponent=make_random_opponent(), render_mode="human")
obs, info = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}  # 5-d actions
    obs, rewards, terminations, truncations, info = env.step(actions)
env.close()
```

Or a single-agent task:

```python
from env.tasks import make

env = make("keeper")
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
print(info["is_success"])
```

## Training

```sh
python -m rl.ppo.train --env-id keeper --device cpu --hidden 64 64 --run-name ppo_s0
python -m rl.sac.train --env-id keeper --n-step 3 --utd 0.5 --batch-size 512 --run-name sac_s0
python -m rl.ddpg.train --env-id keeper --invert-gradients --critic-layernorm --n-step 3 --ou-theta 0.15 --run-name ddpg_s0
# defender: warm-start SAC from a keeper policy
python -m rl.sac.train --env-id defender --init runs/sac/sac_s0/model.pt --actor-delay 50000 --alpha 0.01 --n-step 3 --utd 0.5 --batch-size 512 --run-name sac_def_s0
tensorboard --logdir runs
```

- Outputs go to `runs/<algo>/<run>/`: `progress.csv` (long format: `step,tag,value`), TensorBoard events, `config.json`, and `model.pt` / `model_best.pt`.
- `--env-id gym:<id>` (e.g. `gym:Pendulum-v1`) runs any Gymnasium env, rescaled to `[-1, 1]`, for sanity checks.
- `--init <run>/model.pt` warm-starts a 1v1 policy on a task with more players (zero-weight inputs for the new players, see [rl/common/transfer.py](rl/common/transfer.py)); `--eval-env-kwargs` separates evaluation from training env settings.
- SAC and DDPG share [rl/common/offpolicy.py](rl/common/offpolicy.py): GPU replay buffer and CUDA-graph-captured updates (`--no-cudagraph` to disable). Run `--help` on each trainer for all flags.

### Analysis

```sh
python -m rl.analysis.final_eval --runs runs/sac/final_* runs/ppo/final_* --episodes 500   # runs/final_eval.csv
python -m rl.analysis.curves --groups "PPO=runs/ppo/final_s*" "SAC=runs/sac/final_s*" --tag eval/success_rate --out fig.pdf
python -m rl.analysis.trajectories --run runs/sac/final_s0 --episodes 4 --out traj.pdf
SDL_VIDEODRIVER=dummy python -m rl.analysis.video --runs SAC=runs/sac/final_s2 PPO=runs/ppo/final_s0 --out docs/media/x.mp4
python -m rl.analysis.scripted_baseline --env-id defender
```

### Sharing runs

`runs/` is git-ignored. Runs referenced in the docs are published to `docs/logs/<algo>/<run>/` with TensorBoard events, `progress.csv`, `config.json` and checkpoints; held-out evaluation CSVs go to `docs/logs/evals/`.

```sh
# publish: add the run (e.g. sac/my_run) to docs/logs/manifest.txt, then
python docs/logs/publish.py && git add docs/logs
# view on any machine after cloning
tensorboard --logdir docs/logs
```

Published runs work like local ones (`--runs docs/logs/sac/tr_s0`, `--init docs/logs/sac/final_s2/model.pt`), and `python docs/paper/figures.py` falls back to `docs/logs` when there is no `runs/`.

## Tests

```sh
python -m pytest tests/
```

## Setup and contributing

- Setup instructions: [SETUP.md](SETUP.md).
- Contribution workflow and branching rules: [CONTRIBUTION.md](CONTRIBUTION.md).

## References

Algorithms:
- **PPO**: Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- **SAC**: Haarnoja et al., *Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor*, ICML 2018. [arXiv:1801.01290](https://arxiv.org/abs/1801.01290)
- **DDPG**: Lillicrap et al., *Continuous Control with Deep Reinforcement Learning*, ICLR 2016. [arXiv:1509.02971](https://arxiv.org/abs/1509.02971)
- **TD3**: Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods*, ICML 2018. [arXiv:1802.09477](https://arxiv.org/abs/1802.09477). Explains DDPG's overestimation; the twin critics in our SAC come from here.
- **Inverting gradients**: Hausknecht & Stone, *Deep Reinforcement Learning in Parameterized Action Space*, ICLR 2016. [arXiv:1511.04143](https://arxiv.org/abs/1511.04143). DDPG on RoboCup soccer; our DDPG fix.

Reward shaping:
- Ng, Harada & Russell, *Policy Invariance under Reward Transformations*, ICML 1999. [PDF](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf). The `γΦ(s')−Φ(s)` form and its invariance guarantee.
- Wiewiora, *Potential-Based Shaping and Q-Value Initialization are Equivalent*, JAIR 2003. [arXiv:1106.5267](https://arxiv.org/abs/1106.5267)

Implementations and environments:
- **CleanRL**: Huang et al., *High-quality Single-file Implementations of Deep RL Algorithms*, JMLR 2022. [arXiv:2111.08819](https://arxiv.org/abs/2111.08819). The style of our trainers in `rl/`.
- **Google Research Football**: Kurach et al., *A Novel Reinforcement Learning Environment*, AAAI 2020. [arXiv:1907.11180](https://arxiv.org/abs/1907.11180). The main related football RL environment.

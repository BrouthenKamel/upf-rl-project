# marl-football-2d

A 2D football simulator for multi-agent reinforcement learning research. The environment follows the [PettingZoo](https://pettingzoo.farama.org/) Parallel API, exposes single-agent [Gymnasium](https://gymnasium.farama.org/) tasks, and ships with compact PyTorch trainers for PPO, SAC and DDPG.

## Status: preliminary work

Report: [docs/paper/main.pdf](docs/paper/main.pdf) (single-agent baselines, CPU self-play, then GPU league self-play and a behaviour analysis). Plans: [docs/plan/](docs/plan/). Background papers: [References](#references).

| `keeper`: PPO, SAC, DDPG on the same episodes | `defender`: SAC (top), PPO (bottom) |
|---|---|
| ![keeper](docs/media/single_agent/compare.gif) | ![defender](docs/media/single_agent/defender.gif) |
| [mp4](docs/media/single_agent/compare.mp4) | [mp4](docs/media/single_agent/defender.mp4) |

The striker is red; the keeper and defender are blue. Videos play at 2× real time.

| GPU league, 3v3 (red) vs scripted: league policy, entity net | GPU league, 5v5 (red) vs scripted: grown from 3v3, entity net trained on 3v3 only |
|---|---|
| ![league 3v3](docs/media/selfplay/league_3v3.gif) | ![league 5v5](docs/media/selfplay/league_5v5.gif) |
| [mp4](docs/media/selfplay/league_3v3.mp4) | [mp4](docs/media/selfplay/league_5v5.mp4) |


| CPU self-play, 3v3 (red) vs scripted team, vs itself, vs an early snapshot | 5v5: 3v3 policy grown to 5v5, after 5v5 self-play, vs itself |
|---|---|
| ![3v3](docs/media/selfplay/selfplay_3v3.gif) | ![5v5](docs/media/selfplay/selfplay_5v5.gif) |
| [mp4](docs/media/selfplay/selfplay_3v3.mp4) | [mp4](docs/media/selfplay/selfplay_5v5.mp4) |

- **Environment audited and fixed.** The original version had an exploitable kick reward, `[0,1]` action bounds, non-mass-weighted collisions, broken team mirroring and time limits reported as termination. 45+ tests in [tests/](tests/) now check the physics and rules.
- **`keeper` task** (striker vs scripted goalkeeper). Success on 500 held-out episodes: SAC 96%, PPO 88% (3 seeds each), DDPG 36% (5 seeds, unstable). A scripted striker with privileged state scores 50%.
- **`defender` task** (keeper plus a goal-side defender). From scratch, all learners stay below the scripted striker (28%). SAC warm-started from its `keeper` policy (`--init`) reaches 69% (2 seeds); PPO stays near 20% and DDPG fails.
- **Lessons:**
  - Use difference-form shaping `Φ(s')−Φ(s)`. The γ-form pays a striker that never moves, and PPO converged to never scoring.
  - DDPG needs inverting gradients, a LayerNorm critic, 3-step returns and OU noise.
  - Bootstrap at truncation (time limit), not at termination.
- **3v3 and 5v5 self-play** ([marl/](marl/)): shared-parameter PPO with player IDs, trained against itself and a pool of past snapshots, and evaluated against a held-out scripted team ([gameai/](gameai/)) and in Elo tournaments.
  - Teams beat random play (score 0.67–0.92), pass and spread out, but reach at most 0.23 (win + ½ draw) against the scripted team, whose Elo stays 250+ points higher.
  - Player IDs and the opponent pool both matter: without IDs, all players chase the ball together; pool self-play beats latest-only 0.69 at equal steps.
  - 5v5 from scratch barely learns. A 3v3 policy grown to 5v5 (`--init`) is the strongest 5v5 team, and 5v5 self-play fine-tuning made it weaker.
- **GPU league self-play** ([env/batched.py](env/batched.py), [marl/train.py](marl/train.py)): the simulator as batched tensors (exact vs the reference, 1.7M steps/s on a laptop GPU) and a league trainer (PFSP, exploiters, training bots) on full games.
  - Every configuration beats the held-out scripted team on average after 130M steps (0.48–0.66; with the shaping fix below, PFSP 0.66±0.07 over 3 seeds and every seed > 0.5 on the held-out suite) and rates above it in Elo; seed variance (±0.15) exceeds the differences between configurations.
  - 5v5 self-play now improves a policy grown from 3v3 (0.34 → 0.63). An entity-attention network trained on 3v3 plays 1v1–5v5 without retraining (0.40–0.87 vs scripted).
  - A depth-20 decision tree distilled from a league policy keeps 77% of its score vs scripted ([gameai/distill.py](gameai/distill.py)).
- **But the teams swarm** ([behaviour analysis](docs/plan/behaviour_analysis.md)): one blob, no roles or keeper, long full-power kicks. A purely defensive bot (`wall`) beats every learned 3v3 team (0.53–0.73). Under the current rules kick-and-rush beats structured bots, and a goal-restart shaping bug (now fixed) paid both teams at every goal. Training with structured bots in the pool is the one setting where players spread out and take roles. Next steps: [research plan](docs/plan/research_plan.md).

Logs and checkpoints of every documented run are in [docs/logs/](docs/logs/): `tensorboard --logdir docs/logs`.

## Components

- [env/](env/) — the continuous-physics football environment.
  - [batched.py](env/batched.py): `BatchedMatch`, the same N-v-N game for thousands of matches at once as PyTorch tensors (CPU or GPU, one step capturable as a CUDA graph). It matches `FootballEnv` step for step (tested in float64) and restarts from a kickoff after goals.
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

- [marl/](marl/) — N-v-N self-play.
  - [train.py](marl/train.py): GPU league trainer on `BatchedMatch`: shared-parameter PPO on full games, opponents drawn from the current policy and a snapshot pool (uniform or PFSP), optional main/league exploiters and training bots. [nets.py](marl/nets.py): MLP with player IDs, or an entity-attention network that plays any team size.
  - [gpu_eval.py](marl/gpu_eval.py), [suite.py](marl/suite.py), [gpu_tournament.py](marl/gpu_tournament.py), [summarize.py](marl/summarize.py): batched head-to-head games, the held-out evaluation suite (scripted ladder L1–L3 and random, with behaviour metrics), Bradley–Terry Elo tournaments, and seed-aggregated training scores.
  - [selfplay.py](marl/selfplay.py): shared-parameter PPO (one-hot player IDs) against the current self (50%) or a snapshot from a pool of the latest 30 (50%); `--p-self 1` is latest-only self-play; `--init` starts from (and grows) a smaller-team checkpoint.
  - [vec.py](marl/vec.py): subprocess-vectorised matches with auto-reset and pass/turnover stats. [match.py](marl/match.py): match env, checkpoint → team policy, `head_to_head`. [transfer.py](marl/transfer.py): grows an N-v-N checkpoint to more players.
  - [curve.py](marl/curve.py), [final_eval.py](marl/final_eval.py), [tournament.py](marl/tournament.py), [video.py](marl/video.py): offline evaluation against the scripted and random teams, Bradley–Terry Elo, rendering.

- [gameai/](gameai/) — [scripted_team.py](gameai/scripted_team.py): rule-based N-v-N team (keeper, chaser, lane supporters) on the standard observation, the held-out evaluation opponent. [batched_bots.py](gameai/batched_bots.py): the same team in batched form plus training-only bots (rusher, wall, passer). [distill.py](gameai/distill.py): VIPER/DAgger distillation of a learned team into a decision tree.

- [tests/](tests/) — pytest suite for the environment ([test_env.py](tests/test_env.py)), self-play components ([test_marl.py](tests/test_marl.py)) and a CUDA check.

- [docs/](docs/) — [paper/](docs/paper/) (LaTeX source and figures), [media/](docs/media/) (videos, indexed in its README) and [logs/](docs/logs/) (published runs).

- [playground/](playground/) — Jupyter notebooks for manual scripting, physics tuning, and stadium-size scaling experiments.

- [gridenv/](gridenv/) — earlier grid-based prototype, kept for reference.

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

### GPU league self-play

```sh
python -m marl.train --team-size 3 --pfsp hard --total-steps 131e6 --run-name g3_pfsp_s0
python -m marl.train --team-size 3 --pfsp hard --arch entity --width 32 --update-epochs 3 --minibatch-size 32768 --num-envs 2048 --run-name g3_ent_pfsp_s0
python -m marl.train --team-size 3 --pfsp hard --main-exploiters 1 --league-exploiters 1 --bots rusher,wall,passer --p-bot 0.1 --run-name g3_league_s0
python -m marl.train --team-size 5 --num-envs 2048 --pfsp hard --init runs/marl/g3_pfsp_s0/model.pt --run-name g5_pfsp_grow_s0
python -m marl.summarize --runs runs/marl/g3_pfsp_s* --cap 130e6                       # mean of the last 5 evals, ± std over seeds
python -m marl.suite --ckpt runs/marl/g3_*/model.pt --out runs/marl/league_suite3.csv   # held-out ladder, 512 games each
python -m marl.suite --ckpt runs/marl/g3_ent_pfsp_s0/model.pt --team-size 5 --out x.csv # an entity net at another team size
python -m marl.gpu_tournament --ckpts runs/marl/g3_*/model.pt --bots scripted rusher wall passer --team-size 3 --out runs/marl/league_elo3.csv
python -m gameai.distill --ckpt runs/marl/g3_league_s0/model.pt --depths 8 12 16 20     # decision-tree distillation
```

- Training uses the evaluation format (60 s games, kickoff restarts); `--first-goal` ends episodes at the first goal instead. In-training evaluation plays 256 games against the held-out scripted team every 20 updates.
- About 180k steps/s for one 3v3 run on a laptop RTX 4070; leave GPU memory headroom when running several (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

### Self-play (3v3, 5v5), CPU version of the first report

```sh
python -m marl.selfplay --team-size 3 --spacing 0.25 --max-hours 4 --run-name sp3_space_s0
python -m marl.selfplay --team-size 5 --spacing 0.25 --init runs/marl/sp3_space_s0/model.pt --critic-warmup 10 --run-name sp5_curr_s0
python -m marl.curve --run runs/marl/sp3_space_s0 --out runs/marl/sp3_space_s0/curve.csv    # snapshots vs scripted/random
python -m marl.final_eval --runs runs/marl/sp3_space_s0 --games 100 --out runs/marl/final_eval.csv
python -m marl.tournament --runs runs/marl/sp3_space_s0 runs/marl/sp3_s0 --out runs/marl/elo3.csv
SDL_VIDEODRIVER=dummy python -m marl.video --team-size 3 --games "vs scripted=runs/marl/sp3_space_s0/model.pt:scripted" --out x.mp4
```

- Rewards: team goal ±10, team ball progress, ball proximity of the closest teammate, optional teammate-crowding penalty (`--spacing`).
- Outputs go to `runs/marl/<run>/`, with snapshots in `pool/`. In-training evaluation uses 10 games; use the offline tools for results.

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

Multi-agent and self-play:
- **MAPPO**: Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*, NeurIPS 2022. [arXiv:2103.01955](https://arxiv.org/abs/2103.01955). Shared-parameter PPO, as in `marl/`.
- **Fictitious self-play**: Heinrich, Lanctot & Silver, *Fictitious Self-Play in Extensive-Form Games*, ICML 2015. [PDF](http://proceedings.mlr.press/v37/heinrich15.pdf)
- **Emergent complexity**: Bansal et al., *Emergent Complexity via Multi-Agent Competition*, ICLR 2018. [arXiv:1710.03748](https://arxiv.org/abs/1710.03748). Opponent sampling from past snapshots.
- **Emergent coordination**: Liu et al., *Emergent Coordination Through Competition*, ICLR 2019. [arXiv:1902.07151](https://arxiv.org/abs/1902.07151). 2v2 continuous-control football with population-based training.
- **OpenAI Five**: Berner et al., *Dota 2 with Large Scale Deep RL*, 2019. [arXiv:1912.06680](https://arxiv.org/abs/1912.06680). Large-scale self-play with past-opponent sampling.

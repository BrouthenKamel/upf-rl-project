# Training

All self-play training goes through one entry point, `python -m marl.train` ([marl/train/](../../marl/train/)). Its
defaults are the recommended recipe, and `--help` lists every flag by group.

| Module | Holds |
|---|---|
| [config.py](../../marl/train/config.py) | the flags and their defaults |
| [loop.py](../../marl/train/loop.py) | the rollout, the update and the checkpoints |
| [learner.py](../../marl/train/learner.py) | the PPO learner, running statistics and GAE |
| [league.py](../../marl/train/league.py) | who plays side 1 of each block of games |

## Quick start
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m marl.train --run-name my_team --total-steps 100e6
```
This is the recipe behind the paper's from-scratch runs: 4v4 under the standard rules, about 1 h 10 min per 100M steps on a laptop RTX 4070 for macro-actions (the 100M ablations, trained before the in-training evaluations and with 1-minute games, took 50 min).
The run writes `runs/marl/my_team/` with `model.pt`, `progress.csv`, `config.json` and the league's snapshots in
`snapshots/`. The paper's ablations are this command with one flag changed
([marl/cloud/sweeps/ablations.txt](../../marl/cloud/sweeps/ablations.txt)), and the motor-control team adds
`--actions motor`.

## The league
- **Blocks of games:** 4096 games run in parallel, split into 32 blocks. A block lasts one game and then redraws its
  opponent and its next game length, uniform between `--min-game-time` (60 s) and `--game-time` (300 s). Training only
  on one-minute games made long runs weaker in full-length games (journey, stage 16); `--game-time 60` alone restores
  fixed one-minute games.
- **Sides:** side 0 is always the learner. Side 1 is drawn from:

  | Opponent | Share | How it is chosen |
  |---|---|---|
  | the learner itself | `--self-play-prob` 0.5 | — (both sides produce training data) |
  | a scripted team from `--scripted-teams` | `--scripted-prob` 0.2 | prioritized: the team it beats least |
  | a frozen past snapshot | the remaining 0.3 | prioritized, weight (1 − score)² |

- **Snapshots:** one joins the league every `--snapshot-every` updates (about 10M steps). `--max-snapshots` (16) caps
  the league: the newest half is kept as is, and the other half is a reservoir sample of the whole run, so the learner
  keeps meeting its early selves. `model.pt` stores the league, and a run resumed with `--init` restarts with it.
- **Drills:** `--drills` with `--drill-prob` makes the first games of each block practice situations, scheduled by a
  learning-progress teacher ([marl/curriculum.py](../../marl/curriculum.py)). At 4v4 they hurt: the run without them is
  the strongest at 100M steps. They are off by default.

## The learner
- **Algorithm:** PPO with GAE: γ 0.995, λ 0.95, 4 epochs, 65k minibatches, clip 0.2.
- **Networks:** one shared actor and one critic for all players, two hidden layers of 256 units each
  ([marl/nets.py](../../marl/nets.py)).
- **Inputs:** a running-normalised observation plus a one-hot player index.
- **`--actions macro`** (the default; [gameai/controller.py](../../gameai/controller.py)):
  - each player outputs a choice among MOVE, GET_BALL, DRIBBLE, SHOOT or PASS-to-teammate-k, plus a direction
    (tx, ty), and a scripted controller executes it;
  - `--per-choice-directions` (default) gives one direction mean each to move, dribble and shoot;
  - `--shot residual` (default) lets the policy correct the scripted shot: aim within a quarter of the goal mouth,
    power ±0.15; `--shot learned` lets it aim freely (worse in every test);
  - `--choice-entropy-coef` (0.001) adds an entropy bonus on the choice. Without it the choice collapsed onto GET_BALL in
    long runs; 0.005 kept it near uniform and slowed learning.
- **`--actions motor`:** the five motor commands directly, as a Gaussian.
- **`--geometry-features`** (default, either action space) appends to each player's input what the scripted teams
  weigh ([gameai/features.py](../../gameai/features.py)): its own shot chance, the pass chance to each teammate, the
  nearest opponent, and its time to the ball.
- **`--mirror`** (default) makes the actor exactly equivariant and the critic invariant under the pitch's left–right
  reflection.
- **`--arch entity`:** an attention network over players that plays any team size (motor actions, without mirror or
  geometry features).

## Reward
- **Goals:** ±10.
- **Shaping:** potential-based terms with the learner's discount, plus two pass events. The defaults:

  | Flag | Default | Rewards |
  |---|---|---|
  | `--ball-proximity-shaping` | 1 | the team's nearest field player close to the ball |
  | `--spacing-shaping` | 1 | teammates spread out |
  | `--keeper-shaping` | 1 | the keeper on the goal–ball line, 2 m out |
  | `--possession-shaping` | 1 | having the ball, worth more upfield |
  | `--touch-reward` | 0.5 | a pass received by a field player new to the possession |
  | `--ball-progress-shaping`, `--pass-reward`, `--shot-shaping` | 0 | the ball near goal, any pass, the ball on target |

- **Decay:** every shaping term (not the goal reward) is multiplied by max(`--shaping-floor`, 1 − step / `--shaping-decay-steps`).
  With 80M and 0.25 the weight reaches a quarter at 60M steps and stays there. The annealing study in the paper's
  appendix compares this with constant shaping and decay to zero.

## Checkpoints
`model.pt` is a dict. The loaders (`marl.nets.build_actor`, `marl.nets.encoder`, `marl.policy.team_from_checkpoint`)
read:

| Key | Meaning |
|---|---|
| `actor`, `critic`, `log_std` | network weights and action noise |
| `obs_rms` | the observation normaliser (mean, var, count) |
| `actions` | `macro` or `motor` |
| `shot`, `per_choice_directions` | the macro-action heads |
| `geometry_features`, `mirror`, `arch`, `hidden`, `net` | the input and architecture |
| `obs_dim`, `act_dim`, `out_dim`, `team_size` | shapes |
| `rules` | the rule dict it was trained under (games use it unless told otherwise) |

Training also stores `critic`, `ret_rms`, `opt` and `step`, so `--init` resumes a run exactly.

## Resuming and staging
- **What `--init ckpt` restores:** actor, critic, observation and return normalisers, Adam's moments, and the newest
  `--init-snapshots` snapshots of the parent run.
- **Growing a checkpoint:** new inputs (geometry features) and per-choice directions start at zero, so a grown
  checkpoint computes exactly what its parent did.
- **Step counter:** `--continue-step` continues it, so successive legs plot as one curve.
- **Critic warm-up:** `--critic-warmup N` trains only the critic for N steps.
- **The staged team** (`docs/logs/teams/staged`) was trained this way: a 1B-step run under earlier rules, then
  fine-tuning stages that each added a feature (geometry features, then per-choice directions with the residual shot)
  as the rules were recalibrated. Its `config.json` holds the last stage's flags.

## Practical notes
- **Speed:** about 50–65k game steps per second on a laptop RTX 4070 (8 GB) at 4v4 with macro-actions. The first
  3 minutes go to `torch.compile` and CUDA-graph capture.
- **One GPU job at a time.** Two jobs on an 8 GB card spill into shared memory and stall without an error.
- **Long runs on 8 GB:** by default snapshots play eagerly (`--graphed-snapshots` is off), because their CUDA graphs
  fill the card after about an hour. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The 500M-step runs were
  resumed every 45 min with `--init <last>/model.pt --continue-step`.
- **Training-time scores against the league stay near 0.5 in every run.** They are not a progress signal. Use the
  deterministic evaluations in [evaluation.md](evaluation.md).

## Cloud (optional)
- **Launcher:** [marl/cloud/](../../marl/cloud/) runs sweeps on [Modal](https://modal.com). Install with `pip install -e .[cloud]`.
- **Sweeps:** a sweep file lists `name | gpu | marl.train flags`:
  ```bash
  modal deploy marl/cloud/run.py
  python -m marl.cloud.run marl/cloud/sweeps/ablations.txt
  ```
- **Cost:** about $30 of credit over the whole project, covering two long runs on an H100.

## Single-agent learners
- **Learners:** [rl/](../../rl/) holds single-file PPO, SAC and DDPG for the single-agent tasks (`keeper`, `defender`; [env/tasks.py](../../env/tasks.py)):
  ```bash
  python -m rl.sac.train --env-id keeper --run-name sac_s0
  python -m rl.analysis.final_eval --runs runs/sac/sac_s0
  ```
- **Results:** final evaluations in [docs/logs/evals/](../logs/evals/); the story is stage 1 of the [journey](journey.md).

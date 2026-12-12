# Training

All self-play training goes through one entry point, [marl/train.py](../../marl/train.py). Its module docstring and `--help` describe every flag.

## The league
- **Blocks of games:** 4096 games run in parallel, split into 32 blocks. A block lasts one game (`--game-time`, 60 s) and then redraws its opponent.
- **Sides:** side 0 is always the learner. Side 1 is drawn from:

  | Opponent | Share | How it is chosen |
  |---|---|---|
  | the learner itself | `--p-self` 0.5 | — (both sides produce training data) |
  | a scripted team from `--bots` | `--p-bot` 0.2 | PFSP over the bots |
  | a frozen snapshot from the pool | the remaining 0.3 | PFSP, `--pfsp hard`: weight (1 − score)² |

- **Snapshots:** one is taken every `--snapshot-every` updates. `--pool-max` caps the pool.
- **Drills:** `--drills` with `--p-drill` makes the first games of each block drills, scheduled by a learning-progress teacher (`--teacher lp`). At 4v4 under real6 they hurt: the run without them is the strongest of the project. Leave them off unless you are studying them.

## The learner
- **Algorithm:** PPO with GAE: γ 0.995, λ 0.95, 4 epochs, 65k minibatches, clip 0.2.
- **Networks:** one shared actor and one critic for all players, two hidden layers of 256 units each ([marl/nets.py](../../marl/nets.py)).
- **Inputs:** a running-normalised observation plus a one-hot player index.
- **`--actions high`** (macro-actions, [gameai/macro.py](../../gameai/macro.py)):
  - each player outputs a choice among MOVE, GET_BALL, DRIBBLE, SHOOT or PASS-to-teammate-k, plus a direction (tx, ty), and a scripted controller executes it;
  - `--heads 3` gives one direction mean each to move, dribble and shoot;
  - `--shot residual` lets the policy correct the scripted shot: aim within a quarter of the goal mouth, power ±0.15;
  - `--shot learned` lets it aim freely (worse in every test).
- **`--actions low`:** the five motor commands directly, as a Gaussian.
- **`--obs-features geo`** (either action space) appends geometry features to each player's input (`gameai.macro.geo_features`): its own shot chance, the pass chance to each teammate, the nearest opponent, and its time to the ball.
- **`--mirror`** makes the actor exactly equivariant and the critic invariant under the pitch's left–right reflection.
- **`--arch entity`:** an attention network over players that plays any team size (low-level actions only).

## Reward
- **Shaping:** set with flags such as `--proximity`, `--spacing`, `--keeper-shaping`, `--possession-shaping` and `--touch-reward`.
- **Annealing:** `--anneal-shaping N` multiplies every shaping potential and event reward (not the goal reward) by max(`--shaping-floor`, 1 − step/N). With N = 80M and floor 0.25 the weight reaches 0.25 at 60M steps and stays there.

## Resuming and staging
- **What `--init ckpt` restores:** actor, critic, observation and return normalisers, Adam's moments, and the newest `--init-pool` snapshots of the parent run.
- **Growing a checkpoint:** new inputs (geo features) and new heads start at zero, so a grown checkpoint computes exactly what its parent did. A smaller team is grown to a bigger one with `marl.transfer.grow`.
- **Step counter:** `--continue-step` continues it, so successive legs plot as one curve.
- **Critic warm-up:** `--critic-warmup N` trains only the critic for N steps, for checkpoints saved without a return normaliser.

## The recommended recipe: from scratch, without drills
The strongest team of the project, `docs/logs/marl/abl_nodrills/model.pt`, took 100M steps from scratch (about 50 min on a laptop RTX 4070). It beats r7 0.78 and all four pros in 10-minute games ([results.md](results.md#from-scratch-ablations)):
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m marl.train --run-name my_team \
  --team-size 4 --rules real6 --total-steps 100e6 --seed 11 \
  --actions high --obs-features geo --heads 3 --shot residual --mirror \
  --p-self 0.5 --pfsp hard --p-bot 0.2 --bots pro_possession,pro_direct,pro_counter,pro_press \
  --proximity 1 --progress 0 --spacing 1 --keeper-shaping 1 --possession-shaping 1 --touch-reward 0.5 \
  --anneal-shaping 80e6 --shaping-floor 0.25 \
  --num-envs 4096 --num-steps 64 --snapshot-every 40 --pool-max 8 --no-pool-graphs
```

## The staged recipe (r7)
r7, `docs/logs/marl/r7/model.pt`, was trained in stages. Each stage uses `--init` with the previous stage's `model.pt`:
```bash
BASE="--team-size 4 --rules real4 --mirror --seed 11 --actions high --proximity 1.0 --progress 0 --spacing 1.0
      --keeper-shaping 1.0 --possession-shaping 1.0 --touch-reward 0.5 --pass-reward 0 --shot-shaping 0
      --anneal-shaping 1 --shaping-floor 0.25 --p-self 0.5 --pfsp hard --p-bot 0.2
      --bots pro_possession,pro_direct,pro_counter,pro_press
      --drills shot_1v1,counter_2v1,final_third,keeper_shot,build_up --p-drill 0.15 --teacher lp
      --num-envs 4096 --num-steps 64 --snapshot-every 80"
# final_high (1B steps, real3) -> final_real4 (+0.9B, real4, H100): marl/cloud/sweeps/final.txt, real4_ft.txt
python -m marl.train --run-name r0 $BASE --init runs/marl/final_real4/model.pt --total-steps 50e6 --critic-warmup 5e6
python -m marl.train --run-name r4 $BASE --init runs/marl/r0/model.pt --total-steps 100e6 --obs-features geo --critic-warmup 3e6
python -m marl.train --run-name r7 $BASE --init runs/marl/r4/model.pt --total-steps 100e6 --obs-features geo --heads 3 --shot residual
```
- **Under real6:** train with the same flags and `--rules real6`. That is how the from-scratch ablations run ([results.md](results.md#from-scratch-ablations)), with `--anneal-shaping 80e6` from step 0.

## Practical notes
- **Speed:** about 50–65k game steps per second on a laptop RTX 4070 (8 GB) at 4v4 with macro-actions. The first 3 minutes go to `torch.compile` and CUDA-graph capture.
- **One GPU job at a time.** Two jobs on an 8 GB card spill into shared memory and stall without an error.
- **Runs longer than about 1 h on 8 GB slow from 50k to under 3k steps/s,** as pool opponents meet new batch shapes. The fix:
  - use `--pool-max 8 --no-pool-graphs` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
  - resume every 40 min with `--init <last>/model.pt --continue-step`.
- **Training-time scores against the league stay near 0.5 in every run.** They are not a progress signal. Use the deterministic evaluations in [evaluation.md](evaluation.md).

## Cloud (optional)
- **Launcher:** [marl/cloud/](../../marl/cloud/) runs sweeps on [Modal](https://modal.com). Install with `pip install -e .[cloud]`.
- **Sweeps:** the files in [marl/cloud/sweeps/](../../marl/cloud/sweeps/) list `name | gpu | marl.train flags`:
  ```bash
  modal deploy marl/cloud/run.py
  python -m marl.cloud.run marl/cloud/sweeps/final.txt
  ```
- **Cost:** about $30 of credit over the whole project, covering the 1B-step and 0.9B-step runs on an H100.

## Single-agent learners
- **Learners:** [rl/](../../rl/) holds single-file PPO, SAC and DDPG for the single-agent tasks (`keeper`, `defender`; [env/tasks.py](../../env/tasks.py)):
  ```bash
  python -m rl.sac.train --env-id keeper --run-name sac_s0
  python -m rl.analysis.final_eval --runs runs/sac/sac_s0
  ```
- **Results:** final evaluations in [docs/logs/evals/](../logs/evals/); the story is stage 1 of the [journey](journey.md).

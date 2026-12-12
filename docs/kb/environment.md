# Environment

Two implementations of the same game share one set of constants ([env/config.py](../../env/config.py)):

| | Reference env | Batched env |
|---|---|---|
| Code | [env/environment.py](../../env/environment.py), [env/engine.py](../../env/engine.py) | [env/batched.py](../../env/batched.py) (`BatchedMatch`) |
| API | PettingZoo `ParallelEnv` (numpy, one game) | PyTorch tensors, thousands of games at once, CUDA-graph capturable |
| Used by | single-agent learners (`rl/`), rendering | self-play league (`marl/`), scripted teams (`gameai/`), evaluation |

`tests/test_batched.py` checks that the two step identically, to 1e-6, under the reference rules.

## The game
- **Pitch and players:** players are discs of 1 m radius, the ball is a 0.5 m disc, and time advances in steps of 0.1 s. The 4v4 pitch is 73 × 47 m and scales with the team size.
- **Action:** each player sends a 5-d action in [-1, 1]: forward, lateral and turn acceleration, kick power and kick angle. A power ≤ 0 means no kick.
- **Observation:** each player sees the pitch in its own team's frame, rotated 180° for team 1, so one policy can play both sides. The vector holds 7 features per player (self first, then teammates, then opponents), the ball, the ball and both goals in egocentric form, a can-kick flag and the time left, plus one feature per rule that adds state. That is 76 numbers in 4v4 under real6.
- **Reward:** ±10 per goal, plus optional shaping terms, all potential-based with the learner's discount (`REWARDS` in [env/batched.py](../../env/batched.py)):

  | Term | Meaning |
  |---|---|
  | `ball_proximity` | team distance to the ball |
  | `ball_progress` | ball distance to the goal |
  | `spacing` | crowding of teammates |
  | `keeper` | keeper on the goal–ball line |
  | `possession` | holding the ball, weighted by field position |
  | `shot` | ball rolling on target |
  | `pass`, `touch` | completed-pass events (not potential-based) |

## Rules and presets
Every rule is a key of `RULES` in [env/batched.py](../../env/batched.py), documented in the comment above it. `PRESETS` names the rule sets used over the project. Each later preset adds to the one before it:

| Preset | Adds | Why (measurement) |
|---|---|---|
| `reference` | the original game | — |
| `v4` / `v3` | out of bounds with throw-ins, corners and goal kicks; keeper reach; stamina; goal 11 m (v3: 8 m) | under v3 even scripted teams hardly scored |
| `control` | first touch, carrying, tackles, kickoffs, power-dependent kick noise, set-piece repositioning | football needs holding the ball |
| `real` | 8 m goal, diving keeper, keepers smother carried balls | unpressured shot success by distance, scaled to the pitch |
| `real2` | 10 m goal, kick noise 0.25 | in-game goals per shot on target: under `real` nobody could finish |
| `real3` | the ball runs ahead of a fast carrier and can be stolen | walking the ball into the net paid |
| `real4` | thinner keeper hands, less kick noise, keeper dives only at shots on target | lone striker against a set keeper: central shots converted worse than wide ones |
| `real5` | the bots' shot model shifted +1.06 logits (`xg_shift`) | the bots' estimate was half the measured conversion rate |
| **`real6`** | the restarting team waits 1.5 s at set pieces (`set_wait`) | 29% of the best team's goals came right after its own set pieces (18% base rate) |

**`real6` is the final rule set.** Calibration principle: change a rule only to match a measurement that involves no learned policy. The measuring tools are `marl.eval.scoring` (lone-shooter conversion rates), `marl.eval.setpieces` and `marl.eval.funnel`.

## Scripted teams
- **Core** ([gameai/strong_bots.py](../../gameai/strong_bots.py)): each step, the player who can reach the ball compares a shot, a pass to each teammate, a clearance and a dribble in expected-value terms.
  - The shot model is `_xg`; pass interception is `_passes`.
  - Without the ball, players support, mark goal-side, press and cover lanes.
  - The keeper holds the goal–ball line.
- **Styles:** four parameter settings (`Style`) give `pro_possession`, `pro_direct`, `pro_counter` and `pro_press`. They are registered in [gameai/batched_bots.py](../../gameai/batched_bots.py), and pro_possession is the strongest.
- **Tensor code:** the teams are written as tensor code, so they play inside CUDA graphs alongside the learner.

## Drills
- **What they are:** randomised start states in [env/scenarios.py](../../env/scenarios.py): `shot_1v1`, `counter_2v1`, `final_third`, `keeper_shot`, `build_up`, `pass_2v1`. Each has a time cap.
- **How they run:** drill games restart from a bank of sampled states instead of a kickoff. `marl/curriculum.py` picks drills by learning progress.

## Watching a game
```bash
python -m env.simulation --red pro_possession --blue pro_press --rules real6          # live window
python -m env.simulation --red docs/logs/marl/r7/model.pt --blue pro_possession \
       --rules real6 --deterministic --seconds 600 --out docs/media/x.mp4               # mp4 via ffmpeg
python -m env.simulation --list                                                        # teams and presets
```

## Extending
- **A rule:** add a key with a no-op default to `RULES`, implement it in `BatchedMatch`, add a test in `tests/test_rules.py`, and name a preset if it is meant to be used. Rules that add observations must also extend `mirror_signs`.
- **A scripted team:** write `fn(bm) -> team(obs) -> actions` and register it in `BOTS` ([gameai/batched_bots.py](../../gameai/batched_bots.py)).
- **A drill:** add a generator and its time cap to `TASKS` in [env/scenarios.py](../../env/scenarios.py).

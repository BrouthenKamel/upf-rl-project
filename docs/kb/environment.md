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
- **Observation:** each player sees the pitch in its own team's frame, rotated 180° for team 1, so one policy can play both sides. The vector holds 7 features per player (self first, then teammates, then opponents), the ball, the ball and both goals in egocentric form, a can-kick flag and the time left, plus one feature per rule that adds state. That is 76 numbers in 4v4 under the standard rules.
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

## Rules
Every rule is a key of `RULE_SPECS` in [env/rules.py](../../env/rules.py), with a one-line description and its basic
value. Two rule sets are named:

- **`basic`**: the reference env's game, with walls around the pitch and no ball control. The two implementations are
  tested against each other under it.
- **`standard`**: the game every published team was trained and evaluated in, and the default everywhere.

`--rules standard|basic` picks a set, and one flag per rule overrides it (`--goal-width 8`, `--no-kickoff`, …). The
same flags work in `marl.train`, `env.simulation` and the evaluation tools.

### How the standard rules were reached
The rules grew in steps. Each step changed a rule only to match a measurement that involves no learned policy:

| Step | What changed | The measurement behind it |
|---|---|---|
| Set pieces | the ball leaves the pitch: throw-ins, corners and goal kicks; keepers get a reach; stamina | with walls, the ball never stopped and play had no structure |
| Ball control | first touch, carrying, tackles, kickoffs, kick noise that grows with power, players reposition at set pieces | football needs holding the ball |
| Finishing | a 10 m goal and kick noise fitted to in-game goals per shot on target by distance | an earlier fit to best-case unpressured shots left every team unable to score |
| Dribbling | the ball runs ahead of a fast carrier and can be stolen | walking the ball into the net paid |
| Keepers | thinner keeper hands, less kick noise, keepers dive only at shots on target | a lone striker against a set keeper converted central shots worse than wide ones |
| Scripted shot model | the scripted teams' shot model shifted by +1.06 logits (`xg_shift`) | their estimate was half the measured conversion rate |
| Set-piece wait | the restarting team waits 1.5 s (`set_wait`) | 29% of the best team's goals came right after its own set pieces (18% base rate) |

The measuring tools are `marl.eval.scoring` (lone-shooter conversion by distance) and `marl.eval.setpieces`.
The lab notebook ([notebook/](notebook/)) records each measurement as it was made.

## Scripted teams
- **Core** ([gameai/teams.py](../../gameai/teams.py)): each step, the player who can reach the ball compares a shot, a
  pass to each teammate, a clearance and a dribble in expected-value terms.
  - The shot model is `shot_chance`; pass interception is `pass_options`.
  - Without the ball, players support, mark goal-side, press and cover lanes.
  - The keeper holds the goal–ball line.
- **Styles:** four parameter settings (`STYLES`) give `possession`, `direct`, `counter` and `press`. `possession` is the
  strongest. `make_team(match, style)` builds one.
- **Tensor code:** the teams are written as tensor code ([gameai/tensor_ops.py](../../gameai/tensor_ops.py)), so they
  play inside CUDA graphs alongside the learner.
- **Shared with the learner:** the macro-action controller ([gameai/controller.py](../../gameai/controller.py)) and
  the geometry features ([gameai/features.py](../../gameai/features.py)) reuse their shot and pass estimates.

## Drills
- **What they are:** randomised start states in [env/scenarios.py](../../env/scenarios.py): `shot_1v1`, `counter_2v1`, `final_third`, `keeper_shot`, `build_up`, `pass_2v1`. Each has a time cap.
- **How they run:** drill games restart from a bank of sampled states instead of a kickoff. `marl/curriculum.py` picks drills by learning progress.

## Watching a game
```bash
python -m env.simulation --red possession --blue press                                 # live window
python -m env.simulation --red docs/logs/teams/motor_500m/model.pt --blue possession \
       --deterministic --seconds 600 --out docs/media/x.mp4                            # mp4 via ffmpeg
python -m env.simulation --list                                                        # teams and rule sets
```

## Extending
- **A rule:** add it to `RULE_SPECS` in [env/rules.py](../../env/rules.py) with a value that changes nothing, implement
  it in `BatchedMatch`, and add a test in `tests/test_rules.py`. Rules that add observations must also extend
  `mirror_signs`.
- **A scripted team:** add a `Style` to `STYLES` in [gameai/teams.py](../../gameai/teams.py), or write any
  `fn(match) -> team(obs) -> actions`.
- **A drill:** add a generator and its time cap to `TASKS` in [env/scenarios.py](../../env/scenarios.py).

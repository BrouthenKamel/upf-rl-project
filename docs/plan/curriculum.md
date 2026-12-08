# Teaching football to RL agents with a curriculum

The next research step after the league self-play work in `research_plan.md`, `behaviour_analysis.md` and `env_realism.md`.

## Where we are

### The behaviour problem
League PPO self-play (`marl/train.py`) settles on swarming the ball and shooting from range, then stops improving. These are the results of the q8 queue: 3v3, 100M steps, one seed, scored with `marl.suite` against held-out opponents.

| Arm | Suite score | vs scripted | Spread (m) | Role R² | Keeper guard | Passes ≥5 m completed |
|---|---|---|---|---|---|---|
| v2: 6 m goal, out-of-bounds | **0.57** | 0.50 | 3.5 | 0.02 | 0.00 | 27% |
| v3: 8 m goal, out-of-bounds, keeper hands, stamina | 0.31 | 0.07 | 5.0 | 0.04 | 0.00 | 41% |
| v3 + bots in pool | 0.41 | 0.31 | 8.9 | 0.19 | 0.00 | 39% |
| v3 + bots + trap | 0.44 | 0.29 | 8.9 | 0.23 | 0.01 | 31% |
| v3 + min log-std −3 | 0.41 | 0.22 | 6.9 | 0.11 | 0.00 | 38% |

- **Changing the rules alone does not produce football.** Under v3, organised bots beat the rusher about 80% of the time, so the rules do make football the better strategy. Learners still do not find it in 100M steps.
- **Bots in the pool spread the team out and give it some roles.** They are the only lever so far that does. Bots are opponents that punish swarming.
- **No arm learns a goalkeeper or reliable passing.**

### The hypothesis
Football is a sparse, narrow region of joint-policy space. Its coordination only pays off when teammates do it too. Self-play is an implicit curriculum that follows whatever opponent weakness is easiest to exploit, not the skills that build into football.

### Env status: ready for large training
These changes landed in commits `eded7f3` and `e7326c0`. All 102 tests pass.

- **Swept ball collisions** in `env/batched.py` (`_sweep`) and in `env/engine.py`. The ball no longer passes through players: tunnelling dropped from 0.22% of steps to 0.006%. A ball driven into a player it is already touching stops instead of passing through. Goals in crowds drop, which is realistic.
- **Real set pieces** (`out_of_bounds`; `_out_of_bounds`, `_hold`, `_push`):
  - The ball restarts 3 m inside the line. The restarting team's nearest player is placed behind it, facing in.
  - The other team is held `set_distance` (5 m) away until the restart is played or `restart_hold` (3 s) passes.
  - A set-piece observation is appended: +1 ours, −1 theirs, 0 in open play. It comes after the reference features and before stamina.
- **Keeper hands** (`keeper_reach`, `_contact`): a passive block only, active only while the keeper is inside its own penalty area (`dims.penalty_area_*`). Kick reach is unchanged.
- **Kickoff** (`env.environment.kickoff_positions`): team 1 mirrors team 0, and each keeper (slot 0) starts in front of its own goal.
- **Smaller fixes:** the kick cooldown now counts whole steps, and `set_state` clears the clock and stats.
- **Audit:** observation and action mirroring, zero-sum goals, shaping telescoping and truncation bootstrapping were all verified numerically.
- **Effect on bots (v3):** scripted, passer and wall beat the rusher 0.81, 0.77 and 0.76 (were 0.78, 0.77, 0.67).
- **Video:** `docs/media/rules/set_pieces_3v3.mp4`, recorded with the game renderer.

Breaking change: checkpoints trained with out-of-bounds rules before `eded7f3` have a different observation size. The q8 runs must be retrained.

Known minor issues, left on purpose:
- About 7% of random starts overlap for one step.
- When both teams touch the ball in the same step, the last-toucher credit goes to team 0.
- The pygame renderer draws the default goal width. Scripts override `env.dimensions` instead.

## The idea: a co-evolving curriculum over scenarios and rules
A **task** is a pair (scenario, rules):

- **Scenario:** a start state placed with `BatchedMatch.set_state`, such as a 1v0 run at goal, a 2v1 counter, a 3v2 overload, a keeper facing a shot, build-up from the back under pressure, throw-ins and corners, the full kickoff, or a random start.
- **Rules:** a point in the `env.batched.RULES` space: goal width, keeper hands, stamina, out-of-bounds, trap, kick noise.

A **teacher** samples tasks for the league learners by **learning progress**: |fast EMA − slow EMA| of each task's return, as in ALP-GMM, PLR and ACCEL. It adds **target anchoring**: the share of full-game tasks (`p_target`) rises with the learner's full-game score against the pool.

What is new:
1. Prior unsupervised environment design varies layouts or physics for one agent. This varies the **rules of a multi-agent game**, and rule changes change which strategies are equilibria, not only how hard the task is.
2. An optional **behaviour-transfer term** credits a task with the gain it brings to football metrics (spread, role R², guard, completed passes) in the full game. The curriculum targets *how* the team plays, not only whether it wins.
3. Scenarios and rules co-evolve **inside league self-play**, where opponents also change. Google Research Football's academy scenarios, by contrast, were fixed and trained in isolation.

Generality: the method only needs `reset_to(state)`, rule or physics parameters, and a few behaviour probes. Google Research Football, MuJoCo soccer and other sports simulators expose all three, and no demonstrations are needed.

## Hypotheses
- **H1:** The scenario curriculum gets keeper guard above 0.3 and over 60% completion on passes of 5 m or more. The league baseline has about 0 guard.
- **H2:** Annealing the rules (v3 rules that favour football → target rules) beats training on the target rules directly, in both suite score and football metrics.
- **H3:** The learning-progress teacher beats uniform task sampling and a hand-ordered curriculum.
- **H4:** The behaviour-transfer term improves football metrics at the same suite score.

## Plan

### Phase A: scenario library
New file `env/scenarios.py` with one function per scenario: `name(bm, idx, gen) -> (pos, ori, ball, ball_vel)`, fed to `set_state`. Each is randomized and fixed-shape.

Scenarios: `kickoff`, `counter_2v1`, `overload_3v2`, `keeper_shot`, `build_up`, `throw_in` and `corner` (reuse the `_out_of_bounds` placement), and `random`.

A scenario ends on a goal, when possession is lost past halfway, or after a short time cap.

Tests go in `tests/test_scenarios.py`: shapes, everything inside the pitch, no overlaps, CUDA-graph capture.

### Phase B: teacher (`marl/curriculum.py`) and per-env tasks
- Each task keeps return EMAs. Sampling is a softmax over learning progress, mixed with ε-uniform sampling and with the full game at rate `p_target`.
- **The one env refactor:** per-env rules, so the rule entries become `(B,)` tensors and stay fixed-shape. Fallback: change rules per block of envs (training already uses 32 blocks).
- In `marl/train.py`, `teacher.assign(env_idx)` runs at each auto-reset.
- Log the task distribution over time. This is a paper figure.
- Optional H4 credit: a bandit over the change in full-game football metrics per sampled task.

### Phase B': learning aids found by the env audit (ablate each)
1. Relative features: teammate and opponent positions in the player's own frame. Also kick-cooldown time remaining (instead of a yes/no flag) and rule flags.
2. A keeper potential: positioning between ball and goal. Today keepers are rewarded for chasing the ball through the team-minimum proximity term.
3. Sparse event rewards: winning the ball, completing a pass, a shot on target. Anneal `ball_progress`. Keep `--shaping-gamma` at 1.0: 0.995 collapsed training, with teams that never kick.
4. Rule domain randomization per block.
5. Privileged critic inputs: opponent stamina and cooldowns.

### Phase C: experiments
Setup for every arm:
- 3v3 league with bots in the pool (`--bots rusher,wall,passer --p-bot 0.1`), 3 seeds.
- Evaluation always on the **target** rules: `marl.suite` plus football metrics.

| Arm | What changes | Tests |
|---|---|---|
| B0 | Baseline: target rules only | — |
| S-uni | Scenarios, uniform sampling | H1 |
| S-hand | Scenarios, hand-ordered schedule | H3 |
| S-LP | Scenarios, learning-progress teacher | H1, H3 |
| R-anneal | Rule annealing only | H2 |
| SR-LP | Scenarios and rules, learning-progress teacher (the main method) | — |
| SR-LP+B | Main method plus the behaviour-transfer term | H4 |

That is 21 runs at about 12 minutes per 100M steps, roughly 4.5 GPU hours. Next step after this: 5v5, grown with `--init`.

### Phase D: write-up
Method, results, the task-distribution figure and before/after videos go in this file and in `docs/paper/`.

## Verification
- `pytest tests/` passes, including the scenario tests and per-env rules under CUDA-graph capture.
- Smoke tests of about 10 minutes each:
  - On `keeper_shot`, the save rate rises.
  - On `counter_2v1`, completed passes rise.
- The Phase C table reports the mean ± SE over 3 seeds. A claim needs non-overlapping 95% CIs on suite score or a football metric.

## Risks
- **Scenario overfitting:** the agent plays scenarios well but the full game badly. `p_target` and target-rule evaluation guard against it.
- **Per-env rules slow the CUDA graph.** Fall back to per-block rules.
- **Noisy learning-progress signal with sparse goals.** Mitigation: shaped scenario returns and EMAs.
- **Fewer goals since the swept-collision fix:** sparser reward. Mitigation: event rewards (Phase B' item 3).

## Operating notes
- **GPU:** run ONE training at a time. Each run uses about 4.5 GB, the laptop 4070 has 8 GB, and two runs together stall. One run reaches 120–175k steps/s.
- **Queue pattern:** see `runs/_logs/queue8.sh`. It runs `marl.train` for each arm, then `marl.suite --ckpt runs/marl/<name>/model.pt`. Logs go to `runs/_logs/<name>.log`.
- **Rule flags** (`marl.gpu_eval.add_rule_args`): `--goal-width --kick-noise --kick-scale --out-of-bounds --keeper-reach --stamina --trap --kick-lockout`.
  - v2 = `--goal-width 6 --out-of-bounds`
  - v3 = `--goal-width 8 --out-of-bounds --keeper-reach 1 --stamina 1`
- **Bots** read the reference observation layout. `gameai.batched_bots._reference_obs` strips the appended features. The entity net now takes stamina and the football features through `extra_dim`.
- **Killing jobs:** kill training processes by PID. `pkill -f` with a pattern matching the command line also kills the calling shell.

## Pre-curriculum screen: reward shaping and inductive biases (q9, 2026-12-06)
Setup:
- 3v3, v3 rules, bots in the pool, 100M steps, one seed per arm.
- Metrics are from `marl.suite`, averaged over the three scripted levels, 256 games each.
- One seed means this is a screen, not a claim.

| Arm | vs scripted | W / L | GF / GA | spread (m) | guard | role R² | pass ok | shots |
|---|---|---|---|---|---|---|---|---|
| R0 baseline | 0.28 | .01 / .45 | .02 / .48 | 16.4 | .67 | .38 | .19 | 0.9 |
| R1 `--spacing 1` | 0.14 | .00 / .72 | .01 / 1.06 | 22.1 | .34 | .57 | .54 | 1.0 |
| R2 `--pass-reward 1` | 0.09 | .02 / .85 | .05 / 1.12 | 9.2 | .12 | .14 | .38 | 5.3 |
| **R3 spacing + pass + keeper** | **0.47** | .01 / **.07** | .01 / **.07** | 24.3 | **1.00** | .65 | .15 | 2.2 |
| N1 football features | 0.03 | .00 / .94 | .05 / 1.64 | 20.6 | .22 | .54 | .14 | 1.9 |
| **N2 mirror-symmetric MLP** | 0.33 | .00 / .34 | .00 / .35 | **33.0** | .73 | **.68** | **.46** | 1.4 |
| N3 entity + features | 0.15 | .00 / .70 | .00 / .96 | 13.6 | .66 | .40 | .18 | 0.5 |
| N4 grid CNN | 0.00 | .00 / .99 | .00 / 2.82 | 13.4 | .48 | .40 | .11 | 0.3 |
| **R5 = R3 + mirror** (follow-up) | 0.46 | .01 / .09 | .01 / .09 | **36.3** | **1.00** | **.82** | .22 | 0.9 |

Readings:
- **Nobody beats the scripted team.** Every arm scores at most 0.05 goals per game against it. The gains are all defensive, so the curriculum's attacking scenarios (break-aways, 2v1, shooting) are the gap to close.
- **The keeper term is the key shaping term.**
  - With it, R3 has a keeper in front of goal in 100% of frames and concedes 0.07 goals per game (R0: 0.48). It draws 92% of games.
  - Spacing alone or pass reward alone hurts. Pass reward alone collapses into a ball-chasing scrum: spread 9 m and 5.3 shots per game at 0.1 accuracy.
  - The keeper term frees the outfielders to spread out and pass safely.
- **Mirror symmetry is the inductive bias that pays.** N2 has the most football-like shape: spread 33 m, role R² 0.68, and 46% pass completion. It keeps R0's strength at no extra compute.
- **Hand-made features, the entity net and the grid CNN do not pay at 100M steps.** N1 overfits the features to the pool and loses to the held-out scripted team. N3 and N4 are slower and weaker. The obs encoder is not the bottleneck; credit for attacking is.
- **Video:** [`docs/media/selfplay/q9_best_arms_vs_scripted_3v3.mp4`](../media/selfplay/q9_best_arms_vs_scripted_3v3.mp4) shows R3, then N2 (red), against scripted (blue).

**Baseline for the curriculum:**
- v3 rules + bots.
- `--mirror --keeper-shaping 1 --spacing 1`. The pass reward stays optional, because only the combination helped.
- Arch: MLP, no features. R3 + mirror (R5) is confirmed: it keeps R3's strength (0.46) with the best shape so far (36 m spread, role R² .82). Run 2 more seeds before relying on it.

## Overnight run, 2026-12-07

### Drill curriculum (`env/scenarios.py`, `marl/curriculum.py`, `--drills`)
Five drills:
- `shot_1v1`: one attacker against the keeper.
- `counter_2v1`
- `final_third`
- `keeper_shot`: a shot already on its way to goal.
- `build_up`: playing out from the keeper.

Setup:
- Each drill is a bank of randomized start states. Half of them are mirrored, so either team attacks.
- The first `--p-drill` share of each block's games restarts from the bank instead of from a kickoff. That happens at the game start, after a goal, and when the drill's time cap runs out.
- Restarts run inside the CUDA graph, with no slowdown. Drill games don't count toward PFSP results.
- A teacher picks each drill game's next drill, either uniformly (`--teacher uniform`) or by learning progress (`--teacher lp`). Learning progress is |fast EMA − slow EMA| of the attacker goal rate minus the defender goal rate.

All runs below use v3 rules, the R5 recipe, 100M steps and 768 suite games against the scripted levels.

| Arm | vs scripted | GF / GA | spread | guard | role R² |
|---|---|---|---|---|---|
| B0 (R5), seeds 0/1/2 | 0.46 / 0.50 / 0.42 | ≤.01 / .09, .01, .19 | 36 / 27 / 21 | 1.00 | .82 / .74 / .62 |
| S-uni (drills, uniform) | 0.23 | .01 / .76 | 29 | .99 | .65 |
| S-LP (drills, LP teacher) | 0.23 | .01 / .64 | 37 | .98 | .74 |
| B0 + `--shot-shaping 2` | 0.49 | .01 / .04 | 37 | 1.00 | .78 |

- **H1 and H3 are not supported at 100M steps.** Drills halve full-game strength under both teachers.
  - The drill goal rates rise slowly: `shot_1v1` goes from 0.14 to 0.25 over the run. Scripted bots score 0.48 on it.
  - The LP teacher moves toward `shot_1v1` (60% of drills by the end) but does not beat uniform sampling.
- **The shot potential** is neutral to positive. `--shot-shaping` is a potential: +w to the team whose attacked goal mouth the rolling ball will reach, so a saved shot gives the reward back.

### Root cause of "no goals": the v3 rules
Noisy scripted teams against each other (256 games, `goals/game` is the total for both teams):

| goal width | keeper reach | scr-scr goals/game | draws | scripted vs rusher |
|---|---|---|---|---|
| 8 | 0 | 0.52 | .58 | 0.71 |
| 8 | 0.5 | 0.38 | .66 | 0.76 |
| **8 (v3)** | **1** | **0.11** | **.89** | **0.85** |
| 11 | 0.5 | 0.88 | .39 | 0.64 |
| **11 (v4)** | **1** | **0.58** | **.51** | **0.75** |
| 14 | 1 | 0.88 | .40 | 0.66 |

- Under v3, even the hand-written team almost never scores against itself. The learners (0.42–0.50 against scripted, at about 0.01 goals per game) are therefore already at the scripted team's level.
- With no goals there is no attacking signal: the defend-and-draw equilibrium is a property of the rules, not a failure of the learner.
- **v4 = 11 m goal with keeper reach 1.**
  - Goals between competent teams rise 5× and half the games are decisive.
  - Organised play still beats swarming (0.75).

### Long run on v4: a team that plays football and wins
Recipe:
- v4 rules: `--goal-width 11 --out-of-bounds --keeper-reach 1 --stamina 1`, with bots in the pool.
- R5: `--mirror --keeper-shaping 1 --spacing 1 --pass-reward 1`, plus `--shot-shaping 2`.
- No drills. Trained from scratch for about 1.07B steps over 4.3 h.

The run crashed twice with a CUDA illegal memory access inside `torch.normal`, at 190M and 126M steps. It resumed each time from the last checkpoint through the `runs/_logs/queue12.sh` auto-resume loop. Checkpoints now keep the critic. After the non-finite guards were added (env state reset in the graph, skipped non-finite PPO steps, `nan_to_num` on network input), there were no crashes for 3 h and the guards never fired (0 / 0). The cause is still unknown.

Held-out `marl.suite`, 768 games against the scripted levels:

| Checkpoint | vs scripted | W / D / L | GF / GA | spread | guard | role R² | shots | vs random |
|---|---|---|---|---|---|---|---|---|
| 184M (first leg) | 0.67 | .39 / .56 / .05 | 0.46 / 0.07 | 29.3 | .995 | .77 | 1.3 | 0.93 |
| **≈890M (`long_v4_best`, snap 577M of the last leg)** | **0.85** | **.72 / .26 / .02** | **1.26 / 0.03** | 28.8 | .996 | .77 | 3.3 | 0.96 |
| final (≈1.07B) | 0.82 | .67 / .30 / .03 | 1.09 / 0.06 | 29.9 | .998 | .76 | 3.7 | 0.95 |

- For reference, the scripted team scores 0.50 against itself under v4, at 0.58 goals per game.
- The learned team beats it about 3 to 1 in wins and scores twice as often as two scripted teams combined, while conceding almost nothing.
- It keeps the football structure from the screen: a keeper in goal (guard ≈ 1.0), 29 m spread and stable roles (R² ≈ 0.77).
- Score against scripted kept rising through the run: 0.53 at 79M, 0.74 at 157M, then 0.84–0.89 from about 750M steps.
- **Video:** [`docs/media/selfplay/football_v4_vs_scripted_3v3.mp4`](../media/selfplay/football_v4_vs_scripted_3v3.mp4) shows two games against scripted (2–0, 2–0) and one self-play game.

**Takeaways:**
1. The missing ingredient was rules that let competent attacking pay off. Under v3 not even scripted teams score.
2. The R5 shaping and mirror symmetry give the structure: keeper, spacing, roles.
3. Scale does the rest: most of the attacking skill arrives after 400M steps.
4. Drills did not help at 100M steps. They are worth re-testing on v4 and at 500M+ steps, where attacking is learnable at all.

**Next:**
- More seeds of the v4 long run.
- Grow to 5v5 with `--init`.
- Find the root cause of the CUDA fault.

## Ball control, set pieces, kickoffs and tactic bots (control preset, 4v4)
What changed in the rules and the tooling:
- **Kick accuracy.** Kick noise std grows with power: `kick_noise · power^kick_noise_exp`. The `control` preset uses exponent 2 and a 0.8 kick scale, so full-power shots from long range are inaccurate.
- **Set pieces.** On a restart everyone jogs from their current position toward a role spot (`set_shift`). Defenders mark where the attackers will arrive, each attacker taken by one defender. Keepers step out on the goal–ball line.
- **Kickoffs.** The team that kicks off at the start is random. After a goal the conceding team kicks off, and kickoffs are held like set pieces.
- **Ball control.** A player can trap a loose ball within reach. Below `trap_speed` they always can; a keeper in their own box can trap a ball at any speed. The carrier dribbles at 0.8× speed. Tackles are an opponent's kick: success probability 0.5, halved from behind. A failed tackle adds a cooldown. A carrier who has just trapped is immune for a short time. A new observation feature tells each player who controls the ball.
- **Tactic bots.** `tiki` (short passes), `press` (high press), `block` (low block) and `wing` (wide play), all aware of ball control. `tactical` stays held out with `scripted`.
- **Preset.** `--rules control` = v4 + control + kickoff, 11 m goal, tackle 0.5. In a tuning sweep, goal width had a large effect: goals per game were 0.46 at 11 m and 0.78 at 14 m. Tackle strength barely mattered.
- **Speed.** Training runs at about 107k steps/s, up from 55k. The sources: a CUDA graph for each bot and pool opponent, a `torch.compile`d env step and PPO loss, bf16 autocast for network passes, and fused Adam. Requires torch ≥ 2.6.
- **Tools.** `python -m env.simulation --red <bot|ckpt|random> --blue ...` gives live or mp4 viewing. Media is reorganized under `docs/media/<topic>/`, indexed in `docs/media/README.md`.

Round robin among the bots under 4v4 control, before kickoffs: block 0.58, press 0.58, scripted 0.53, tactical 0.47, wing 0.47, tiki 0.45, rusher 0.43. No bot dominates, which makes them a useful opponent curriculum. Videos: [`docs/media/control_4v4/`](../media/control_4v4/).

## Final run and demo (Dec 8)
- **R6** (`real_r6_curriculum`): 4v4, 1B steps from scratch. Rules curriculum from `control` to `real` (`--anneal-to real`: goal 11 → 8 m, keeper dive, smother) between 100M and 600M steps, then 400M steps on `real`. Run A's recipe otherwise; the launch script is `runs/_logs/r6.sh`.
- **Results under `real`:**
  - 0.50 vs scripted and tactical (never loses);
  - 0.46–0.49 vs the four held-out pro bots, conceding 0.02–0.09 goals per game against Run A's 0.28–0.42;
  - 0.94 vs random.
  - Analysis and the runs that failed: `docs/plan/checkpoint_2026_12_07.md`, "Closure".
- **Demo:**
  ```
  python -m env.simulation --red docs/logs/marl/real_r6_curriculum_r2/model.pt --blue pro_possession     # live window, `real` rules
  python -m env.simulation --red docs/logs/marl/real_r6_curriculum_r2/model.pt --blue random
  python -m marl.real_table R6=docs/logs/marl/real_r6_curriculum_r2/model.pt > table.csv                 # the final table
  ```
- **Videos:** `docs/media/learned_4v4/r6_1B_*.mp4`.

## Attacking team and demo (Dec 8, afternoon)
- **ATK** (`atk_real2_long`): R6 fine-tuned 400M steps on the recalibrated `real2` rules. Close chances convert like real football; long shots stay near-worthless.
- **Results under `real2`:**
  - 0.60 vs scripted and tactical (0.22 goals for, 0.01–0.02 against);
  - 0.38–0.42 vs the four pro bots (R6: 0.26–0.29), scoring 0.10–0.13 per game.
  - Why `real` stopped every attack, the recalibration, and the table: `docs/plan/checkpoint_2026_12_07.md`, "Attack".
- **Demo:**
  ```
  python -m env.simulation --red docs/logs/marl/atk_real2_long/model.pt --blue scripted --seed 20    # live window, `real2` rules, a 1-0
  python -m env.simulation --red docs/logs/marl/atk_real2_long/model.pt --blue pro_direct --seed 11  # defends, then scores on the counter
  python -m env.simulation --red docs/logs/marl/atk_real2_long/model.pt --blue pro_possession --seed 13  # 1-0 vs the strongest bot
  python -m marl.real_table --rules=real2 ATK=docs/logs/marl/atk_real2_long/model.pt > table.csv     # the final table
  python -m marl.funnel ATK=docs/logs/marl/atk_real2_long/model.pt                                   # attack funnel (`real` rules)
  ```
- **Videos:** `docs/media/learned_4v4/atk_real2_*.mp4`.


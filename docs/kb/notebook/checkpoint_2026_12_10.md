# Research checkpoint, Dec 10: calibrated finishing, a fair yardstick, and the final 4v4 team

## Summary
- **Finishing was miscalibrated: keepers saved almost every central shot.** `real4` recalibrates it from policy-free measurements (§1). Close-range finishing roughly tripled; 30 m shots still never score.
- **Our 3-minute evaluation compressed every result toward 0.5.** In 10-minute games, playing the policy's mode, the picture is clear (§3): the learned team beats three of the four pro bots 0.56–0.77 and is level with the strongest, pro_possession.
- **Warm-started fine-tunes were silently damaged.** `--init` reset the return normaliser, Adam and the opponent pool, so every continuation lost about 0.15 to its own parent. The full-state resume fixes it (§4).
- **Overnight ablation ladder (§5):**
  - **Kept:** geometry features (each player's shot chance, pass chance per teammate, pressure, time to the ball). They are the only change that improved on every measure.
  - **Neutral:** held decisions, controlled carry, a shooting training bot.
  - **Harmful:** 4× more gradient steps per batch, and a freely learned shot.
- **Final team: `r7`.** In 10-minute games it beats every pro bot, including pro_possession (0.61, 1.59–1.05 goals), and every earlier learned team (+28 Elo). Details and recipe: §6.

## 1. real4: finishing calibrated on a lone shooter against a set keeper
A lone attacker shoots against the pro_press keeper, with nothing fitted from our own games (`marl.scoring_check.shot_rate`):

| Central shot from | 8 m | 12 m | 16 m | 20 m | 25 m | 30 m |
|---|---|---|---|---|---|---|
| real3 | 0.16 | 0.13 | 0.12 | 0.05 | 0.01 | 0.00 |
| real4 | 0.48 | 0.29 | 0.19 | 0.14 | 0.08 | 0.00 |

- **Cause:** the keeper's 1 m "hands" blocked central shots, so a central shot converted worse than a wide one.
- **real4 = real3 plus:**
  - hands cut to 0.5 m;
  - kick noise 0.20 instead of 0.25;
  - a keeper 1.3× faster, but only while a shot rolls on target. Long shots fly longer, so they stay saved.
- **Effect without any retraining:** the 1B-step team's goals against the pros doubled (0.27 → 0.55 per 3 minutes), with goals coming from about 12 m. Shot distance did not grow, so long shots still don't pay.

## 2. Shaping floor under real4 (warm start from final_high, 100M steps)
| Floor | Score vs pros | Goals for / against | Completed passes | Elo |
|---|---|---|---|---|
| 0 | 0.57 | 0.51 / 0.32 | 3.7 | 0 |
| 0.25 | 0.61 | 0.49 / 0.21 | 5.6 | −11 |
| 0.5 | 0.55 | 0.47 / 0.32 | 7.3 | −20 |

- Floor 0.25 was chosen. Then **final_real4** was trained: final_high + 900M steps under real4 on an H100, with shaping annealed to 0.25.

## 3. A fair yardstick: 10-minute games, mode play
- **3-minute games end in a draw 40–65% of the time,** even pro against pro, so every score sits between 0.45 and 0.65.
- **Sampling the policy costs points.** It redraws its choice every 0.1 s; playing its mode scores +0.10 against pro_possession.
- **Pros against each other (10-minute games):** pro_possession beats pro_direct 0.78, pro_counter 0.76 and pro_press 0.66. It is the strongest scripted team.
- **Learned teams against the pros (10-minute games, mode play, 128 games):**

| Team | pro_possession | pro_direct | pro_counter | pro_press |
|---|---|---|---|---|
| C (final_real4 + 100M, old resume) | 0.36 | 0.75 | 0.61 | 0.59 |
| B1 (held decisions) | 0.40 | 0.76 | 0.73 | 0.56 |
| B1+B2 (held decisions + controlled carry) | 0.46 | 0.76 | 0.77 | — |

## 4. The warm-start bug
- **What `--init` did:** it restored the actor, critic and observation normaliser, but reset:
  - the return normaliser, so the critic's scale was suddenly wrong;
  - Adam's moments;
  - the opponent pool (back to its own snapshots only).
- **Measured damage:** 100M steps of the *same* recipe (arm C) lost 0.35 to its starting point.
- **Fix:** checkpoints now save `ret_rms` and the optimizer state. `--init` restores them and seeds the pool with the init run's newest snapshots. Old checkpoints get `--critic-warmup`, where only the critic learns for N steps.
- **Verification:** the same continuation (R0) now plays its parent to 0.49.
- Every earlier fine-tune result was handicapped by this bug: real4_ft, the floor ablation, B1 and B1+B2.

## 5. Overnight ablation ladder
- **Setup:** each arm is 100M steps, warm-started with full state from the current best. Ladder eval: 5-minute games, mode play, 256 games, plus a pro_possession check.

| Arm | Change | vs predecessor | vs final_real4 | vs pro_possession | Verdict |
|---|---|---|---|---|---|
| R0 | full-state resume of final_real4 (50M) | — | 0.49 | 0.52 | the fix works |
| R1 | + hold 3 steps + controlled carry | 0.51 | 0.50 | 0.49 | neutral, dropped |
| R2 | + learned shot (shared mean) | 0.46 | 0.44 | 0.40 | worse |
| R3 | + pro_shooter training bot | 0.51 | 0.49 | 0.52 (concedes 0.61 vs 0.77) | neutral, dropped |
| **R4** | **+ geometry features** | **0.525** | **0.51** | **0.54 (concedes 0.55)** | **kept** |
| R5 | R4 + per-choice heads + learned shot | 0.43 | 0.42 | 0.41 | worse |
| R6 | R4 + 8 epochs, 32k minibatch | 0.45 | 0.45 | 0.48 | worse |
| **R7** | **R4 + per-choice heads + residual shot** | **0.52** | **0.58** | **0.56 (concedes 0.52)** | **best arm** |

**What we learned:**
- **Geometry features help:** the same quantities the pro bots weigh, computed from geometry, not fitted from games.
- **A learned shot needs a starting point.** With one Gaussian mean shared by move, dribble and shoot, the shot inherits a running direction (R2). Per-choice heads fix the sharing, but a freely learned aim still loses to the scripted aim within 100M steps (R5). The residual shot (R7) starts as the scripted shot and learns only a correction (aim offset up to a quarter of the goal mouth, power ±0.15). It is the best arm of the night: 0.58 against final_real4 and 0.56 against pro_possession.
- **Larger policy updates hurt.** The PPO update size was not the bottleneck.
- **Held decisions and controlled carry are neutral once warm starts are fixed.** Their earlier +45 Elo reflected the broken resume.

## 6. Final team
**The final team is `r7`** (`docs/logs/marl/r7/model.pt`). Its lineage:
final_high (1B, real3)
→ final_real4 (+0.9B, real4, H100)
→ r0 (+50M, full-state resume)
→ r4 (+100M, geometry features)
→ r7 (+100M, per-choice heads + residual shot).

**Round robin** (10-minute games, mode play, 128 games per pair; `docs/logs/marl/final_rr_2026_12_10.csv`):

| Team | Elo | r7's score against it |
|---|---|---|
| r7 | +28 | — |
| r4 | +5 | 0.52 |
| final_v2 (r4 + 350M H100 steps) | 0 | 0.53 |
| final_real4 | −17 | 0.59 |
| final_high_ft | −46 | 0.61 |

- 150M more steps on r7 (r8) did not beat it: 0.46.

**Against the pros** (10-minute games, mode play, 128 games; `docs/logs/marl/final_r7_pros_2026_12_10.csv`):

| Opponent | r7 score | W / D / L | Goals for–against | final_real4 score |
|---|---|---|---|---|
| pro_possession | **0.61** | 0.48 / 0.24 / 0.27 | 1.59–1.05 | 0.48 |
| pro_direct | **0.86** | 0.80 / 0.13 / 0.07 | 2.45–0.65 | 0.79 |
| pro_counter | **0.84** | 0.77 / 0.16 / 0.08 | 2.02–0.55 | 0.71 |
| pro_press | **0.80** | 0.74 / 0.12 / 0.14 | 1.91–0.58 | 0.70 |

- **r7 is the first learned team to beat every scripted team.** That includes pro_possession, which beats the other pros 0.66–0.78.

**How its attacks end against pro_possession** (`marl.scoring_check`):
- 35% of possessions reach the box.
- 2.9 shots per game come from inside 12 m.
- 1.7% of possessions end in a goal.

The remaining leaks:
- carriers tackled (32%);
- about 11 shots per game from beyond 30 m, which real4 never lets score.

**Recipe to reproduce it** (each step uses `--init` with the previous step's `model.pt`; local, 4096 envs × 64 steps):
```
BASE="--team-size 4 --rules real4 --mirror --seed 11 --actions high --proximity 1.0 --progress 0 --spacing 1.0
      --keeper-shaping 1.0 --possession-shaping 1.0 --touch-reward 0.5 --pass-reward 0 --shot-shaping 0
      --anneal-shaping 1 --shaping-floor 0.25 --p-self 0.5 --pfsp hard --p-bot 0.2
      --bots pro_possession,pro_direct,pro_counter,pro_press
      --drills shot_1v1,counter_2v1,final_third,keeper_shot,build_up --p-drill 0.15 --teacher lp
      --num-envs 4096 --num-steps 64 --snapshot-every 80"
python -m marl.train --run-name r0 $BASE --init runs/marl/final_real4/model.pt --total-steps 50e6 --critic-warmup 5e6
python -m marl.train --run-name r4 $BASE --init runs/marl/r0/model.pt --total-steps 100e6 --obs-features geo --critic-warmup 3e6
python -m marl.train --run-name r7 $BASE --init runs/marl/r4/model.pt --total-steps 100e6 --obs-features geo --heads 3 --shot residual
```
- `sweeps/final.txt` and `sweeps/real4_ft.txt` hold the earlier H100 legs. The first leg anneals the shaping from 1 to 0.25 over 600M steps.
- **Videos:** `docs/media/final/`:
  - a 10-minute game against pro_possession, won 2–0;
  - a 3-minute game against pro_possession, lost 0–1;
  - r7 against itself.

## 7. Cost
- About $30 of Modal credit in total. That covers:
  - the GPU benchmark;
  - the 100M-step ablation batches;
  - final_high (1B steps);
  - final_real4 (0.9B steps);
  - the real4 fine-tunes;
  - final_v2 (0.35B steps).
- Local runs (an RTX 4070 laptop GPU, about 65k steps/s) cost nothing.

Next steps: `next_steps.md`.

## 8. Dec 10 (day): set pieces, the bots' shot model, and a unified from-scratch run
All numbers use the final rules, **`real6`**, unless noted. Logs: `docs/logs/marl/final_unified_summary_2026_12_10.txt`, `final_pros_real6_2026_12_10.csv` and `final_unified_h2h_real6_2026_12_10.csv`.

**Two rule fixes, both policy-free:**
- **`real5`: the bots' shot model.** Under real4, the bots' chance estimate (`gameai.strong_bots._xg`, fitted under real2) gave about half the measured lone-shooter goal rate at every distance. A logit shift of +1.06 (slope 1.00 against `marl.scoring_check.shot_rate`) fixes it. It is a rule key (`xg_shift`), so only the bots change; the policy's geometry features keep the uncalibrated value.
- **`real6`: set pieces.** In real4 and real5, the restarting team could play a set piece on the first step, while defenders were still being moved halfway to their marks (`set_shift 0.5`). r7 exploited this:
  - 29% of its goals against pro_possession came within 10 s of its own set piece (base rate 18%), mostly corners;
  - bots almost never score that way (4%) (`marl.setpiece_check`).

  `set_wait 1.5` makes the restarting team wait 1.5 s while both teams reposition, with defenders held 5 m from the ball. The wait shows in the `can_kick` observation. Under real6, r7's set-piece share falls to 11% (base rate 15%).

**r7 under the final rules** (10-minute games, mode play, 128 games each; under real4 in brackets):

| Opponent | Score | Goals for–against |
|---|---|---|
| pro_possession | 0.42 (0.61) | 1.02–1.28 |
| pro_direct | 0.75 (0.86) | 1.84–0.74 |
| pro_counter | 0.70 (0.84) | 1.45–0.77 |
| pro_press | 0.79 (0.80) | 1.64–0.52 |

- r7 still beats three of the four pros clearly.
- Its edge over pro_possession came partly from quick corners and from bots that rarely shot. pro_possession is the open gap.

**Action-space adjustments** (warm starts from r7, 50–100M steps; 5-min ladder):

| Option | vs r7 |
|---|---|
| residual pass (`--heads 4`) | 0.49 |
| frame delta (`--frame-delta`) | 0.51 |
| entropy + λ 0.98 | 0.49 |
| tackle on demand (`--tackle-mode choice`) | 0.51 |
| free KICK choice (`--free-kick`) | 0.48 |

- All within noise.
- The warm-started policy barely used the new options. Its possession outcomes were unchanged: 32% lost while carrying.

**Unified from-scratch run** (`runs/_logs/final/unified.cmd` plus resumes):
- **Recipe:** every option from step 0 under real6. Geometry features and frame delta; four direction heads; residual shot and pass; the KICK choice; tackle on demand; entropy 0.005; shaping annealed 1 → 0.25 over 600M steps.
- **Length:** 795M steps on the laptop GPU.
- **Restarts:** the run stalled three times on GPU memory and was resumed with its full state each time (`--pool-max`, `--no-pool-graphs`, then 40-min legs).
- **Results:**
  - **Head to head:** r7 beats it 0.63.
  - **Against the pros:** 0.24 / 0.33 / 0.31 / 0.42, conceding 1.6–2.4 goals per game.
  - **Possessions:** 65% of them end with the carrier tackled (r7: 32%). It has twice as many possessions as r7 and scores on 0.4% of them.
  - **Set pieces:** it does not exploit them, with 2% of its goals within 10 s of an own set piece.
- **Reading:**
  - Under half of r7's training (2.15B steps in stages), plus a larger action space, is not enough. The team learns to defend to a draw in training, but not when to keep the ball.
  - Training-game scores against the bots stay flat near 0.5 in every run, final_high included. They are not a progress signal; only mode-play evaluations are.
- **Learning curve** (`docs/logs/marl/final_unified_curve_real6_2026_12_10.csv`: snapshots against final_high and r7, real6, 5-min games, 128 per pair; Elo of the round robin):

  | Team | Elo | vs r7 |
  |---|---|---|
  | unified 294M | 0 | 0.31 |
  | unified 592M | +65 | 0.40 |
  | unified 776M | +16 | 0.42 |
  | unified final (795M) | +80 | 0.51 |
  | final_high (1B, real3) | +110 | 0.36 |
  | r7 | +125 | — |

  - The run improved from 294M to 592M (+65 Elo), then flattened within noise (±0.045 per pair).
  - It ended below final_high, the 1B-step ancestor of r7.
  - The 5-minute games narrow the gaps (more draws). Over 10 minutes, r7 beats the final model 0.63.

**Final team: r7**, unchanged. On equal rules it beats every other team we trained, and the unified run is the documented negative result.

**Infrastructure note:** on the 8 GB laptop GPU, runs longer than about 1 h stall. GPU memory slowly fills from varying batch sizes against league opponents, then spills, and speed falls from 50k to under 3k steps/s with no error. Use `--pool-max 8 --no-pool-graphs` and restart from the latest checkpoint every 40 minutes (`--init … --continue-step`).

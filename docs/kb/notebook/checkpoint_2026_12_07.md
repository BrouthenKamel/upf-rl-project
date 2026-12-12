# Research checkpoint, Dec 7: reward study and next directions (4v4, control rules)

## Where we are
- **Run A** (`ctrl4_a`): from scratch, R5 shaping (progress, proximity, spacing, keeper, pass and shot terms) with bots and drills. It stopped at 500M steps on a plateau.
  - Score: 0.64–0.68 vs scripted and about 0.64 vs tactical since 150M steps.
  - Defence is strong (0.02–0.05 goals conceded per game) and the shape is intact (keeper home, 28 m spread).
  - Attack is weak: 0.09 goals per self-play game, 79% of kicks at full power, and the ball under control only 1.3% of the time.
  - Videos: `docs/media/learned_4v4/`.
- **Reward study.** About 7,000 logged games (learned checkpoints and bots, 2,961 goals) compared the empirical value of each action with what the shaping pays for it:
  - Outside of goals, the shaping and the real value of a kick agree in sign only 52% of the time.
  - Full-power non-shots are paid +0.42 and worth +0.03; 46% of them lose the ball.
  - Losing control costs 0.24–0.5 of value and is charged nothing.
  - Carrying is worth about 4× more per metre than kicking, but both are paid the same.
  - The shaping discount (1.0) didn't match the learner's (0.995). That added a hidden territory reward, about 3× territory's real worth.
  - The pass bonus is an event reward. It isn't potential-based, so it changes the optimal policy, and it overpays passes 4–10×.
  - Credit reaches back only about 1.2 s (λ 0.95), while the action before the shot is a median 5.7 s before the goal.
- **No dribbling** is mainly an exploration trap. Any positive kick output kicks the ball, so holding it for 1 s has about a 0.1% chance and is never explored.
- **Principle adopted.** The sparse goal reward is the objective. Shaping is only allowed in the potential-based form F = γΦ(s′) − Φ(s), with γ matched to the learner and Φ = 0 at segment ends. This leaves the optimal policies and Nash equilibria unchanged (Ng et al. 1999; Devlin & Kudenko 2011), and with PPO it is equivalent to starting the critic at V − Φ.
  - Done: `--shaping-gamma` now defaults to γ.
  - Done: drill timeouts now zero the potential, as goals do.
  - Learner-side additions: a `--kick-bias` start (holding becomes the default; the objective is unchanged) and λ 0.98.
- **E1** (`rw_e1_sparse`): sparse goals only, kick bias −1, λ 0.98, with bots and drills.
  - By 68M steps it already beats Run A's plateau: 0.73 vs scripted, 0.72 vs tactical.
  - It dribbles: the ball is under control 60% of the time, and 0% of kicks are at full power.
  - It started as a swarm, and structure is emerging: keeper guard 0.14 → 0.46, spread 9.6 → 16 m.
  - It barely passes.

## Open directions
1. **Realistic kicking: agents must not score from anywhere.**
   - Unpressured shots against the scripted keeper score:

     | Distance | Our goal rate | Real football, scaled to this pitch (×0.7) |
     |---|---|---|
     | 5–12 m | 0.36 | about 0.45 at 5 m |
     | 20 m | 0.39 | — |
     | 30 m | 0.27 | under 0.01 |

   - The cause: an 11 m goal (like a 15.8 m real goal) against a keeper with no dive, whose coverage barely grows with the ball's flight time.
   - Plan: calibrate goal width and keeper coverage so shot success by distance matches real data. This is a rule change, not a reward change.
2. **Team structure: ablate it, then shape it if needed.**
   - First, check whether keeper, shape and passing emerge from the sparse reward alone (E1, continued).
   - If they don't, add shaping that encourages structure and passing, potential-based with the discount matched to the learner's, and test whether it improves realism and strength against sparse.
3. **Credit assignment.** A counterfactual per-player baseline (COMA-style, Foerster et al. 2018) instead of team-shared advantages. It is unbiased and reduces the teammate noise in each player's learning signal.

## Artifacts
- Code: `env/batched.py` (shaping discount matched, potential at segment ends, optional `xt` potential), `marl/train.py` (`--kick-bias`, `--xt-*`, `--continue-step`, tactical and self-play evals), `marl/metrics.py` (`control`, `carries`).
- Runs: `runs/marl/ctrl4_a_r0`, `runs/marl/rw_e1_sparse`. Logs are in `runs/_logs/`.

## Closure, Dec 8: realistic rules, rules curriculum, final 1B-step team

### Realistic kicking (done)
The `real` preset is calibrated so shot success by distance follows real football scaled to this pitch:
- 8 m goal;
- the keeper is 1.75× faster inside its box (a dive);
- the keeper smothers a ball an opponent carries within reach (p 0.3 per step);
- kick noise grows with power².

Unpressured shot success: 0.28 at 5 m, 0.13 at 8 m, about 0.07 at 12–16 m, 0.04 at 20 m, about 0.01 from 25 m and 0 from 40 m (target: 0.38/0.18/0.07/0.035/0.02/0.01). Under these rules even the pro bots score only 0.03–0.2 goals per 60 s game, about the per-minute rate of real football.

### Runs under `real`, all from scratch

| Run | Recipe | Result |
|---|---|---|
| R1 | sparse goals only | flat at 0.16 vs scripted, no keeper, kick spam; stopped at 115M |
| R2 | + keeper / spacing / support potentials (matched γ) | structure learned (guard 0.96, spread 31 m), attack dead; stopped at 215M |
| R3 | R2 + hybrid kick (Bernoulli kick decision, masked when the ball is out of reach) | carried the ball early (6% control at 5M), then learned to kick it away; 0.33 vs scripted at 150M |
| R4 | R3 + rules curriculum | no attack even on the generous rules at 42M (self-play 0.14 goals per game); stopped |
| R5 | R4 + progress / proximity / on-target potentials | same; stopped at 42M |
| ablation | R5 without the hybrid kick | same: the kick head is not the cause |
| **R6** | **Run A's recipe + rules curriculum** | **trained to 1B steps; the final team** |

**What made the difference (R6 vs R4/R5).** The opponent mix and Run A's shaping:
- weak, exploitable training bots (rusher, wall, passer, tiki, press, block, wing) instead of the pro bots;
- 15% drills;
- λ 0.95;
- the pass bonus;
- shaping discount 1.0.

Under PFSP, R4/R5 met the pro bots most and lost almost every game against them, which teaches clearing the ball. With beatable opponents, R6 learned at Run A's pace.

Two caveats on R6's reward, both from the reward study:
- Shaping discount 1.0 with learner γ 0.995 is not strictly potential-based. It adds a small territory reward.
- The pass bonus is an event reward.
R6 uses them because they are the recipe that learns. The strictly potential-based recipes (R2–R5) did not attack.

**The rules curriculum** (`--rules control --anneal-to real`). It moves goal width (11 → 8 m), keeper dive (1 → 1.75) and smother (0 → 0.3) linearly in-graph:
- `BatchedMatch(anneal=...)` and `set_alpha`, with 0-d device tensors, so captured CUDA graphs and the bots read the live values;
- α = 0 until 100M steps, 1 at 600M, then 400M steps on `real`;
- the training objective at the end is the `real` game; every evaluation was under `real` throughout.

**Run notes.** The first leg's α gate (0.5 training goals per game) was set above what this team scores, so it was resumed at 73M with the gate off. At 687M the leg was restarted from its checkpoint because the league pool's CUDA graphs (117 snapshots) filled GPU and host memory, which cut throughput from about 75k to about 24k steps/s. Both resumes continue the step counter; the second costs a dip that recovered within about 40M steps.

### Final numbers (`real` rules, 512 games per row, `python -m marl.real_table`)

Score = win + draw/2. Goals are per 60 s game. The four pro bots and scripted/tactical are held out: R6 never trained against them.

| Opponent | R6 1B score | R6 goals for–against | R6 at 100M (α = 0) | Run A 500M (control-trained) |
|---|---|---|---|---|
| random | 0.94 | 1.41–0.00 | 0.92 | 0.94 |
| scripted | 0.50 (99% draws) | 0.006–0.006 | 0.48 | 0.50 |
| tactical | 0.50 | 0.008–0.002 | 0.49 | 0.51 |
| pro_possession | 0.49 | 0.002–0.020 | 0.42 | 0.37 (0.28 conceded) |
| pro_direct | 0.48 | 0.010–0.061 | 0.42 | 0.37 (0.31) |
| pro_counter | 0.46 | 0.004–0.084 | 0.40 | 0.34 (0.36) |
| pro_press | 0.46 | 0.002–0.086 | 0.39 | 0.33 (0.42) |

Behaviour of R6 at 1B, vs scripted:
- keeper guard 1.00, spread 30 m;
- 1.2 completed passes per game (0.85 forward);
- 1.6 shots per game.
- Mean shot distance against defending teams fell: vs scripted 29 → 24 m, vs the pro bots 35–38 → 29–32 m (Run A and R6 at 100M → R6 at 1B). Long blasts no longer pay under `real`, and the team learned that.

### Conclusions
1. **A team learned from scratch to play the realistic game defensively.**
   - It never loses to the held-out scripted and tactical teams (0.6% losses).
   - It holds the four strongest game-AI teams, which beat every earlier learned team 0.62–0.88, to 0.02–0.09 goals per game.
   - The control-trained Run A concedes 0.28–0.42 to them, so the gain comes from the curriculum and the time on `real`.
2. **The attack under realistic rules is the open problem.**
   - The team scores at will against a team that does not defend (1.4 per game vs random), but almost never against one that does.
   - Goals in this game are about as rare as in real football (bots: 0.03–0.2 per 60 s game), so the learning signal for attacking is very sparse. Strictly potential-based shaping did not supply it.
3. **What I'd try next**, for the record:
   - a counterfactual per-player baseline (COMA) for credit;
   - longer games or a goal-rich drill share annealed with the rules;
   - training against the pro bots only once the attack exists.

## Attack, Dec 8: the `real` rules were miscalibrated; recalibrated `real2` and an attacking team

### Diagnosis: R6 attacks, nobody can finish
`marl/funnel.py` (attack funnel and drill success, `docs/logs/marl/attack_funnel_real.txt`), under `real`, per 60 s game:
- R6 vs scripted: 5.6 final-third entries, 3.7 box entries, 2.0 shots (0.7 from 12 m or closer), 0.008 goals. pro_possession vs scripted: 2.5 box entries, 0.18 shots.
  - R6 does reach the box and shoot. Its shots do not go in.
- Clear-chance drills (`shot_1v1`) convert 0.5–10% for every team, the scripted and pro bots included. Real 1v1s convert about 30–40%.
- Rule ablations on the 1v1 drill: the keeper dive is the cause (pro_direct 0.005 with it, 0.15 without). Without the smother (`keeper_claim`) the rate is unchanged.
- **Why `real` was off:** it was fitted to best-case unpressured shots against real football's *average* xG. The best case was the maximum over 18 power/aim cells of 48 noisy shots each, which reads high, so the keeper was tuned against inflated long-shot rates.

### Recalibration on in-game conversion
New target: goals per on-target shot in real games, by distance band (`marl.metrics` `shots_b*` / `goals_b*`), summed over R6, Run A and pro-bot matches (`docs/logs/marl/conversion_by_rules.txt`):

| Rules | ≤ 12 m | 12–20 m | > 20 m |
|---|---|---|---|
| real | 0.05 | 0.03 | 0.001 |
| control (11 m goal) | 0.35 | 0.15 | 0.036 |
| **real2** (10 m goal, kick noise 0.25) | **0.26** | **0.10** | **0.027** |
| real football (scaled pitch, approx.) | 0.3 | 0.15 | 0.03–0.05 |

- `real2` is `control` with a 10 m goal and more kick noise at power (noise grows as power²): close chances convert as in real football, long blasts stay near-worthless. No dive, no smother.
- A dive limited to shots (`dive_on_shot`, kept as an option) did not separate distances: a faster keeper saves close shots as well as long ones.
- So `control` was already realistic in games; its long-shot problem came from the same biased best-case measurement.

### Fine-tuning R6 on `real2`
- **Probes, 60M steps from R6:**
  - P0, R6's recipe: 0.15 goals per game vs scripted at 58M.
  - P1, plus a points rule (+1 win, −1 loss, −0.5 draw at the final whistle; `--win-reward` / `--draw-penalty`, an objective change, not shaping): no gain. Self-play games opened up (0.19 goals per game) but it conceded more to the pro bots.
- **ATK** (`atk_real2_long`): P0 continued to 400M steps (`runs/_logs/atk_long.sh`).

Final table, `real2` rules, 512 games per row (`python -m marl.real_table --rules=real2 ...`, `docs/logs/marl/atk_real2_table.csv`):

| Opponent | ATK score | ATK goals for–against | R6 score (goals) | Run A score (goals) |
|---|---|---|---|---|
| random | 0.98 | 1.81–0.00 | 0.95 (1.53–0) | 0.95 (1.64–0) |
| scripted | 0.60 (W/D/L 22/77/1%) | 0.23–0.02 | 0.53 (0.11–0.05) | 0.61 (0.26–0.02) |
| tactical | 0.60 | 0.22–0.01 | 0.55 (0.13–0.02) | 0.59 (0.22–0.02) |
| pro_possession | 0.40 | 0.10–0.32 | 0.29 (0.01–0.44) | 0.30 (0.01–0.46) |
| pro_direct | 0.42 | 0.12–0.29 | 0.26 (0.01–0.58) | 0.22 (0.01–0.71) |
| pro_counter | 0.38 | 0.10–0.37 | 0.26 (0.02–0.56) | 0.20 (0.01–0.73) |
| pro_press | 0.40 | 0.13–0.37 | 0.27 (0.02–0.58) | 0.20 (0.01–0.75) |

- **Against the pro bots** (all held out), ATK scores about 10× what R6 and Run A do (0.10–0.13 vs 0.01–0.02 goals per game) and concedes about a third less.
- **Shooting:** shots from 12 m or closer vs scripted: 1.04 per game (R6 0.73, Run A 0.45). Mean shot distance 22.5 m (Run A 29.5 m).
- **Shape and defence:** keeper guard 1.00 and spread 30 m are kept. It loses 1% of games to scripted.
- **Open:** the pro bots still win about 30% of games against it, and most games are still draws.
- **Videos:** `docs/media/learned_4v4/atk_real2_*.mp4`, picked from wins.

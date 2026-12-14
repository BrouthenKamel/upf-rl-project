# Next steps after the Dec 10 close (4v4, real4, high-level actions)

The results this plan builds on are in `checkpoint_2026_12_10.md`. Items are ranked by the evidence we have and by cost. Each one is judged under the same protocol:
- real4 rules;
- policies play their mode;
- 10-minute games (5-minute games for quick ladder checks);
- 256 games per pair;
- head-to-head Elo (`marl.ablate_cross --deterministic --game-time 600`) plus the table against the 4 pros (`marl.ablate_eval`).
- **Keep a change only if** it beats its predecessor ≥ 0.53 and does not lose to the current best.

Every warm-started arm uses the full-state resume (`--init` restores the return normaliser, Adam and the pool). Before Dec 10 every fine-tune silently lost about 0.15 to its own parent.

## 1. What limits the team now (Dec 10 evidence)
- **Possession defence.**
  - pro_possession is the only opponent we don't beat. It wins 0.54–0.64 against our teams in 10-minute games and scores 1.4–2.0 goals per game against us.
  - The other pros lose 0.56–0.77.
  - Our training opponents rarely shoot. pro_possession needs a 6% chance to shoot and squares shots to better-placed mates. So our defence and keeper are trained mostly against our own long shots.
- **Scripted execution.** The pass power and the controller's movement are scripted, and so was the shot before `--shot learned`. The scripted shot aims at one of five fixed points near the posts, so central shots go wide.
- **Plateau.** More of the same recipe doesn't help head to head. final_v2 (R4 + 350M H100 steps) is level with R4. Every gain came from changing what the policy sees or can express:
  - real4;
  - geometry features (R4);
  - a residual shot on its own head (R7, the best team: +28 Elo; 0.59 vs final_real4; 0.56 vs pro_possession).
- **What did not help:**
  - **4× gradient steps per batch** (R6, worse);
  - **a freely learned shot** (R2, R5, worse);
  - **held decisions and controlled carry** (neutral);
  - **a shooting training bot** (neutral head to head; it concedes fewer goals but scores fewer).

## 2. Ranked work items
| # | Item | Why | How | Verify |
|---|---|---|---|---|
| 1 | Train defence against shooters | the pro_possession gap | `pro_shooter` (added Dec 10) plus a refit of the bots' shot model on real4. Their `XG_W` was fitted under real2's harder keeper and underestimates real4 chances. Refit from the policy-free finishing table (`marl.scoring_check.shot_rate`), not from our games | 10-min score vs pro_possession ≥ 0.55; goals conceded per game |
| 2 | Residual pass | the residual shot worked (R7) where a free one failed | a 4th mean head for PASS choices: (tx, ty) = power offset and lead along the receiver's run, added to `_passes`' scripted pass, head zero-initialised | completed passes, interceptions (`scoring_check`), Elo |
| 3 | Temporal inductive bias | the observation has velocities, but not intent or acceleration | (a) stack 2–4 frames (cheap); (b) a GRU actor (needs a recurrent rollout and BPTT in PPO) | Elo at equal steps; learning speed over the first 100M |
| 4 | Entity / attention encoder | coordinates in an MLP ignore that players are interchangeable | a 1-layer attention encoder over players and the ball, kept lighter than `--arch entity` (9k SPS); `--arch grid` exists as a baseline | Elo at equal wall-clock (SPS matters) |
| 5 | Centralized critic | team reward, but a per-player value | critic input = the whole team's observations (MAPPO); the actor unchanged | value explained variance; Elo |
| 6 | PPO update efficiency | R6 (8 epochs × 32k minibatch, 4× the gradient steps) was worse: 0.45 vs its parent | do not grow the update; instead test an entropy bonus on the choice head, and λ 0.98 for longer credit | Elo at equal steps |
| 7 | Algorithm check: SAC | settles whether PPO is the bottleneck | multi-agent SAC (shared actor, twin critics with the team's state) on the low-level actions, where SAC is natural; the same league and bots; equal wall-clock. About a day of work: replay at 16k envs needs a tuned replay ratio and GPU memory | Elo vs the PPO team at equal wall-clock; vs the pros |
| 8 | Decision timing | held decisions plus controlled carry were neutral with the fixed resume (R1: 0.51) | low priority; retest only with a recurrent policy (item 3), where commitment can be learned | ladder |

## 3. Protocol and infrastructure notes
- **The 8 GB laptop GPU:** never run an eval next to training. A VRAM spill on WSL slows both by 100× with no error.
- **Modal:** an H100 runs 16384 envs × 16 steps at about 290k SPS for about $4.8/h. 100M-step ablations are cheaper locally (≈ 70k SPS) or on an L4 (≈ $0.5 per 100M).
- **Shots per game:** report the opponents' too, so a passive opponent is visible.

## 4. Dec 10 (day) round: items 1, 2, 3a and 6 tested
- **Setup:**
  - each arm is r7 + one change, 100M steps locally, with the full-state warm start;
  - evaluation: a 5-min ladder against r7 (256 games, mode play), plus 256 games against pro_possession under `real5`;
  - log: `docs/logs/marl/next_steps_2026_12_10.txt`.
- **Item 1: the bots' shot model was miscalibrated.**
  - Under real4, `_xg` gave about half the measured lone-shooter goal rate at every distance (`marl.scoring_check.shot_rate`). For example, central 12 m: 0.20 estimated vs 0.34 measured; 20 m: 0.05 vs 0.11.
  - The policy-free fit is a logit shift of +1.06 (slope 1.00). The new preset `real5` (real4 + `xg_shift`) applies it to the bots only; the policy's geo features keep the uncalibrated value.
  - With it, pro_possession shoots from about 22 m and pro_direct from about 27 m. Real4 still gives about 9% there, so this does not turn into shooting from everywhere.
- **Results:**

| Arm | Change | vs r7 (h2h) | vs pro_possession (real5) | Goals for–against |
|---|---|---|---|---|
| r7 | — | — | 0.568 | 0.66–0.48 |
| n1 | trained against the calibrated bots | 0.443 | 0.537 | 0.66–0.50 |
| n2 | residual pass (`--heads 4`) | 0.490 | 0.561 | 0.81–0.60 |
| n3 | frame delta (`--frame-delta`, a 2-frame stack) | 0.514 | 0.559 | 0.61–0.46 |
| n4 | entropy 0.005 on the choice head (`--ent-coef`) + λ 0.98 | 0.492 | 0.570 | 0.67–0.47 |

- **Reading:**
  - **No arm passes the keep rule; r7 stays the final team.**
  - Shooting bots don't trouble r7: under real5 it concedes 0.48 goals per 5-min game, as against the old pros. So the pro_possession gap is on our attack (carriers tackled 32%, long-shot volume), not on our defence against shots.
  - The residual pass makes games more open: more goals both ways, the same score.
  - Frame delta is the closest to a gain (0.514, within noise).
  - **Next:** a recurrent policy (item 3b) and the attention encoder (item 4) remain the structural options. A centralized critic (item 5) is lower value than listed: every player's observation already holds all players and the ball. SAC (item 7) is unchanged.

## 5. Dec 10 (evening): final rules and the unified run
Details: `checkpoint_2026_12_10.md` §8.
- **Final rules are `real6`:** calibrated bot shots plus a 1.5 s set-piece wait. Under them r7 scores 0.42 / 0.75 / 0.70 / 0.79 against the four pros. Its quick-corner exploit is gone (11% of its goals from own set pieces, base rate 15%).
- **Action-space options** (tackle on demand, free kick, residual pass, frame delta, entropy) were all neutral as warm starts.
- **The unified from-scratch run** (every option, 795M steps) loses to r7 0.37 and to every pro, with 65% of its possessions lost while carrying.
- **Re-ranked next work:**
  1. **Carrying under pressure.** The dribble is a full-speed scripted run, so losing the ball while carrying is the largest loss in every team. Candidates: a learned "shield / turn back" option, or low-level control only for the carrier.
  2. **Staged training is a feature, not an accident.** Train the r7 recipe under real6 from final_real4 (warm start), rather than adding options from scratch.
  3. **Build the pro_possession gap into evaluation:** a 2v1 counter conversion target (now 4–10%).
  4. **Long local runs:** cap the pool (`--pool-max 8 --no-pool-graphs`) and restart every 40 minutes (§8 infrastructure note).

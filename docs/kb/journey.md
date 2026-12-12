# Development journey

How the project got from "PPO and SAC don't learn" to a 4v4 team that beats all four scripted teams. Each stage lists what we tried, what we learned, and where the evidence lives. Dates are from December 2026. The raw lab notebook, unedited, is in [notebook/](notebook/).

| # | Stage | One-line lesson |
|---|---|---|
| 1 | [Audit and single-agent baselines](#1-audit-and-single-agent-baselines-dec-4) | The learners were fine; the environment was broken |
| 2 | [CPU self-play](#2-cpu-self-play-dec-5) | A pool of past selves beats playing only the latest one |
| 3 | [GPU league](#3-gpu-league-dec-5) | Batched simulation turns days into hours; seed variance hides scheme differences |
| 4 | [The blob](#4-the-blob-dec-56) | Teams swarmed the ball because the rules and a shaping bug rewarded it |
| 5 | [Realism audit and screens](#5-realism-audit-and-screens-dec-67) | Mirror symmetry and the keeper term help; fancier networks don't at 100M steps |
| 6 | [Rules v4 and a long 3v3 run](#6-rules-v4-and-a-long-3v3-run-dec-7) | When nobody can score, nothing can be learned |
| 7 | [4v4, control rules and the reward study](#7-4v4-control-rules-and-the-reward-study-dec-7) | Shaping that disagrees with the game misleads |
| 8 | [Realistic rules, curriculum and attack](#8-realistic-rules-curriculum-and-attack-dec-8) | Calibrate rules on in-game behaviour, not best cases |
| 9 | [Macro-actions](#9-macro-actions-dec-89) | Let the policy choose football actions; script their execution |
| 10 | [Finishing calibration and fair evaluation](#10-finishing-calibration-and-fair-evaluation-dec-910) | Short games and sampled play hide differences |
| 11 | [The warm-start bug](#11-the-warm-start-bug-dec-10) | Resume everything, or every fine-tune is handicapped |
| 12 | [The ablation ladder and r7](#12-the-ablation-ladder-and-r7-dec-10) | Geometry features and a residual shot made the final team |
| 13 | [Set pieces and the unified run](#13-set-pieces-and-the-unified-run-dec-10) | The learner found a loophole; one long run from scratch fell short |
| 14 | [Closure: from-scratch ablations and the paper](#14-closure-from-scratch-ablations-and-the-paper-dec-1011) | Symmetry, shaping and scripted opponents matter; the drills we had kept were holding the team back |

## 1. Audit and single-agent baselines (Dec 4)
- **Starting point:** PPO and SAC had failed on the original environment.
- **The audit found seven defects.** The two that explained the failures:
  - any player–ball contact counted as a kick and paid +0.1, so kick rewards were 12× the goal rewards;
  - actions were bounded in [0, 1], so a Gaussian policy could widen its variance for free.
- **After the fixes,** on the *keeper* task (score against a scripted goalkeeper):
  - SAC reaches 96% and PPO 88%;
  - a scripted striker with privileged state reaches 50%;
  - DDPG needed four stabilisers and stays seed-dependent.
- **Evidence:** final evaluations in [docs/logs/evals/](../logs/evals/); [video](../media/single_agent/compare.mp4).

## 2. CPU self-play (Dec 5)
- **Setup:** shared-parameter PPO for 3v3 and 5v5 teams.
- **Opponent pool:** a pool of past snapshots beats latest-only self-play 0.69 at equal steps.
- **Player IDs:** without them, the team collapses into a blob.
- **5v5:** training from scratch failed. A 3v3 policy grown to 5v5 was the best 5v5 team, but only reached 0.23 against the scripted team.
- **Evidence:** [notebook/football_marl.md](notebook/football_marl.md).

## 3. GPU league (Dec 5)
- **Simulator:** a batched PyTorch re-implementation. It is exact to 1e-6 against the reference and about 400× faster.
- **League:** a PFSP league plays 130M steps of full games in 1–1.6 h.
- **Scores:** against the scripted team, scores rose from 0.23 to 0.48–0.66.
- **Seed variance:** ±0.15 across seeds, larger than any difference between opponent-selection schemes.
- **Entity network:** trained on 3v3 only, it plays 1v1 to 5v5 zero-shot.
- **Evidence:** [notebook/research_plan.md](notebook/research_plan.md), [video](../media/selfplay/league_3v3.mp4).

## 4. The blob (Dec 5–6)
- **Symptoms:** teammates stood 3–4 m apart (the scripted team keeps 21 m), and a purely defensive "wall" bot beat every learned team.
- **Causes:**
  - kick-and-rush beat structured play under those rules; a scripted rusher won 0.71;
  - a shaping bug paid both teams at every goal.
- **Evidence:** [notebook/behaviour_analysis.md](notebook/behaviour_analysis.md).

## 5. Realism audit and screens (Dec 6–7)
- **Shooting:** shots were limited by accuracy, not power.
- **3v3 screens, 100M steps each:**
  - the keeper-positioning term and mirror symmetry were the best additions;
  - an entity network, a grid CNN and hand-made features did not pay at that budget;
  - drills halved full-game strength at 100M steps.
- **Evidence:** [notebook/env_realism.md](notebook/env_realism.md), [notebook/curriculum.md](notebook/curriculum.md).

## 6. Rules v4 and a long 3v3 run (Dec 7)
- **Root cause of "no goals":** under the v3 rules even the scripted teams barely scored. v4 widened the goal and shortened the keeper's reach.
- **Long run:** a 1.07B-step 3v3 run reached 0.85 against the scripted team, with a keeper and visible roles. The score kept rising long after 100M steps: 0.53 at 79M, 0.74 at 157M, 0.85 after 750M.
- **Evidence:** [notebook/curriculum.md](notebook/curriculum.md).

## 7. 4v4, control rules and the reward study (Dec 7)
- **Control rules:** first touch, carrying and tackles, plus scripted tactic teams.
- **Reward study:** we logged about 7,000 games. Our shaping agreed in sign with the real value of an action only 52% of the time. We adopted potential-based shaping with the learner's discount.
- **Evidence:** [notebook/checkpoint_2026_12_07.md](notebook/checkpoint_2026_12_07.md).

## 8. Realistic rules, curriculum and attack (Dec 8)
- **The `real` rules:** an 8 m goal, a diving keeper.
  - A 1B-step run with a rules curriculum (R6) reached 0.46–0.49 against four "pro" scripted teams.
  - Runs from scratch under `real` failed.
- **Why nobody could finish:** `real` had been calibrated on best-case unpressured shots. `real2` was calibrated on in-game conversion instead, and the attacking fine-tune ATK then reached 0.38–0.42 against the pros.
- **Evidence:** [notebook/curriculum.md](notebook/curriculum.md), [notebook/checkpoint_2026_12_07.md](notebook/checkpoint_2026_12_07.md).

## 9. Macro-actions (Dec 8–9)
- **The action space:** the policy picks MOVE, GET_BALL, DRIBBLE, SHOOT or PASS-to-k, and a scripted controller executes it ([gameai/macro.py](../../gameai/macro.py)).
- **`real3`:** the ball runs ahead of a fast carrier and can be stolen.
- **Cloud batches:** on Modal, a minimal reward (goal plus keeper shaping) was best at 100M steps.
- **final_high:** trained for 1B steps.
- **Evidence:** [notebook/checkpoint_2026_12_10.md](notebook/checkpoint_2026_12_10.md).

## 10. Finishing calibration and fair evaluation (Dec 9–10)
- **Keeper "hands":** they blocked central shots, so a lone striker scored from 8 m only 16% of the time. `real4` lifts this to 48% and keeps 30 m shots at 0.
- **Evaluation:** 3-minute games end in a draw 40–65% of the time, and sampled play costs about 0.1. From here on, evaluation uses 10-minute games with the policy's mode.
- **Evidence:** [notebook/checkpoint_2026_12_10.md](notebook/checkpoint_2026_12_10.md) §1–3.

## 11. The warm-start bug (Dec 10)
- **The bug:** `--init` restored the networks but reset the return normaliser, Adam's moments and the opponent pool. Every fine-tune lost about 0.15 to its own parent.
- **The fix:** checkpoints carry the full training state; the continuation now scores 0.49 against its parent.
- **Evidence:** checkpoint §4.

## 12. The ablation ladder and r7 (Dec 10)
- **Setup:** 100M-step warm-started arms from final_real4.
- **Kept:**
  - geometry features (R4);
  - per-choice direction heads with a residual shot (R7).
- **Rejected:**
  - a freely learned shot;
  - four times more gradient steps;
  - held decisions;
  - a controlled carry.
- **Result:** **r7** beats every pro team under real4, including pro_possession 0.61, and every earlier learned team.
- **Evidence:** [docs/logs/marl/ladder_2026_12_10.txt](../logs/marl/ladder_2026_12_10.txt), [final_rr_2026_12_10.csv](../logs/marl/final_rr_2026_12_10.csv), [a full game](../media/final/r7_vs_pro_possession_10min.mp4).

## 13. Set pieces and the unified run (Dec 10)
- **`real5`:** the bots' shot model is recalibrated with one logit shift.
- **The set-piece loophole:**
  - Watching videos, we noticed many goals from set pieces: 29% of r7's goals came within 10 s of its own set piece, against an 18% base rate.
  - `real6` makes the restarting team wait 1.5 s, which removed the excess.
  - r7 under real6 scores 0.42 / 0.75 / 0.70 / 0.79 against possession / direct / counter / press.
- **Five action-space options were all neutral** when added to r7: residual pass, free kick, tackle on demand, frame delta, entropy.
- **The unified run:** a from-scratch run with every option (795M steps) lost to r7 0.37.
- **Evidence:** checkpoint §8, [docs/logs/marl/paper/unified_curve.csv](../logs/marl/paper/unified_curve.csv), [notebook/next_steps.md](notebook/next_steps.md).

## 14. Closure: from-scratch ablations and the paper (Dec 10–11)
- **Ablations:** eight runs of 100M steps each, all from scratch under real6. Each removes one key decision: macro-actions, geometry features, mirror symmetry, scripted opponents, drills, shaping. A second seed of the full recipe gives the noise level (10 Elo). The residual-shot arm was dropped after an overnight shutdown.
- **What matters:** mirror symmetry (−126 Elo), shaping (−221 Elo) and scripted opponents (−63 Elo, and much weaker against the pros).
- **Style, not strength:** low-level actions (level head to head, 2.7 times as many goals at both ends) and geometry features (weaker against the pros, level head to head).
- **Drills hurt:** without them a 100M-step run is the strongest team of the project. It beats r7 0.78 and every pro in 10-minute games, possession included (0.64). This repeats, at 4v4 and under the final rules, what the 3v3 screen of stage 5 had found.
- **Code:** cleaned and pruned to what results depend on. `--p-drill 0` now disables drills (it crashed before).
- **Paper:** [docs/paper/main.pdf](../paper/main.pdf).
- **Results:** [results.md](results.md#from-scratch-ablations).

# Development journey

How the project got from "PPO and SAC don't learn" to a 4v4 team that wins a league against all four scripted teams. Each stage lists what we tried, what we learned, and where the evidence lives. Dates are from December 2026. The raw lab notebook, unedited, is in [notebook/](notebook/).

| # | Stage | One-line lesson |
|---|---|---|
| 1 | [Audit and single-agent baselines](#1-audit-and-single-agent-baselines-dec-4) | The learners were fine; the environment was broken |
| 2 | [CPU self-play](#2-cpu-self-play-dec-5) | A pool of past selves beats playing only the latest one |
| 3 | [GPU league](#3-gpu-league-dec-5) | Batched simulation turns days into hours; seed variance hides scheme differences |
| 4 | [The blob](#4-the-blob-dec-56) | Teams swarmed the ball because the rules and a shaping bug rewarded it |
| 5 | [Realism audit and screens](#5-realism-audit-and-screens-dec-67) | Mirror symmetry and the keeper term help; fancier networks don't at 100M steps |
| 6 | [Set-piece rules and a long 3v3 run](#6-set-piece-rules-and-a-long-3v3-run-dec-7) | When nobody can score, nothing can be learned |
| 7 | [4v4, ball control and the reward study](#7-4v4-ball-control-and-the-reward-study-dec-7) | Shaping that disagrees with the game misleads |
| 8 | [Realistic rules, curriculum and attack](#8-realistic-rules-curriculum-and-attack-dec-8) | Calibrate rules on in-game behaviour, not best cases |
| 9 | [Macro-actions](#9-macro-actions-dec-89) | Let the policy choose football actions; script their execution |
| 10 | [Finishing calibration and fair evaluation](#10-finishing-calibration-and-fair-evaluation-dec-910) | Short games and sampled play hide differences |
| 11 | [The warm-start bug](#11-the-warm-start-bug-dec-10) | Resume everything, or every fine-tune is handicapped |
| 12 | [The ablation ladder and the staged team](#12-the-ablation-ladder-and-the-staged-team-dec-10) | Geometry features and a residual shot made the final team |
| 13 | [Set pieces and one run with everything](#13-set-pieces-and-one-run-with-everything-dec-10) | The learner found a loophole; one long run with every option fell short |
| 14 | [From-scratch ablations](#14-from-scratch-ablations-dec-1011) | Symmetry, shaping and scripted opponents matter; the drills we had kept were holding the team back |
| 15 | [A league, and 500M steps per action space](#15-a-league-and-500m-steps-per-action-space-dec-1112) | Macro-actions learn fast; motor control learns further and wins |

## 1. Audit and single-agent baselines (Dec 4)
- **Starting point:** PPO and SAC had failed on the original environment.
- **The audit found seven defects.** The two that explained the failures:
  - any player–ball contact counted as a kick and paid +0.1, so kick rewards were 12× the goal rewards;
  - actions were bounded in [0, 1], so a Gaussian policy could widen its variance for free.
- **After the fixes,** on the *keeper* task (score against a scripted goalkeeper):
  - SAC reaches 96% and PPO 88%;
  - a scripted striker with privileged state reaches 50%;
  - DDPG needed four stabilisers and stays seed-dependent.
- **Evidence:** final evaluations in [docs/logs/evals/](../logs/evals/); [video](../media/history/single_agent_compare.mp4).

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
- **Evidence:** [notebook/research_plan.md](notebook/research_plan.md), [video](../media/history/league_3v3.mp4).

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

## 6. Set-piece rules and a long 3v3 run (Dec 7)
- **Root cause of "no goals":** with walls around a narrow goal, even the scripted teams barely scored. New rules let the
  ball leave the pitch (throw-ins, corners, goal kicks), widened the goal and shortened the keeper's reach.
- **Long run:** a 1.07B-step 3v3 run reached 0.85 against the scripted team, with a keeper and visible roles. The
  score kept rising long after 100M steps: 0.53 at 79M, 0.74 at 157M, 0.85 after 750M.
- **Evidence:** [notebook/curriculum.md](notebook/curriculum.md).

## 7. 4v4, ball control and the reward study (Dec 7)
- **Ball control:** first touch, carrying and tackles, plus scripted tactic teams.
- **Reward study:** we logged about 7,000 games. Our shaping agreed in sign with the real value of an action only 52%
  of the time. We adopted potential-based shaping with the learner's discount.
- **Evidence:** [notebook/checkpoint_2026_12_07.md](notebook/checkpoint_2026_12_07.md).

## 8. Realistic rules, curriculum and attack (Dec 8)
- **Realistic finishing, first attempt:** an 8 m goal and a diving keeper, fitted to how often unpressured shots score
  in real football at each distance.
  - A 1B-step run with a rules curriculum reached 0.46–0.49 against four stronger scripted teams (the four styles used
    ever since).
  - Runs from scratch under these rules failed.
- **Why nobody could finish:** the fit used best-case unpressured shots. Refitting the goal width and kick noise to
  in-game goals per shot on target fixed it, and an attacking fine-tune then reached 0.38–0.42 against the scripted teams.
- **Evidence:** [notebook/curriculum.md](notebook/curriculum.md), [notebook/checkpoint_2026_12_07.md](notebook/checkpoint_2026_12_07.md).

## 9. Macro-actions (Dec 8–9)
- **The action space:** the policy picks MOVE, GET_BALL, DRIBBLE, SHOOT or PASS-to-k, and a scripted controller
  executes it ([gameai/controller.py](../../gameai/controller.py)).
- **Dribbling rule:** the ball runs ahead of a fast carrier and can be stolen, so walking it into the net stops paying.
- **Cloud batches:** on Modal, a minimal reward (goal plus keeper shaping) was best at 100M steps.
- **A 1B-step macro-action run** became the base of the staged team.
- **Evidence:** [notebook/checkpoint_2026_12_10.md](notebook/checkpoint_2026_12_10.md).

## 10. Finishing calibration and fair evaluation (Dec 9–10)
- **Keeper "hands":** they blocked central shots, so a lone striker scored from 8 m only 16% of the time. Thinner hands,
  less kick noise and a keeper that dives only at shots on target lift this to 48% and keep 30 m shots at 0.
- **Evaluation:** 3-minute games end in a draw 40–65% of the time, and sampled play costs about 0.1. From here on,
  evaluation uses long games with the policy's mode.
- **Evidence:** [notebook/checkpoint_2026_12_10.md](notebook/checkpoint_2026_12_10.md) §1–3.

## 11. The warm-start bug (Dec 10)
- **The bug:** `--init` restored the networks but reset the return normaliser, Adam's moments and the opponent pool.
  Every fine-tune lost about 0.15 to its own parent.
- **The fix:** checkpoints carry the full training state; the continuation now scores 0.49 against its parent.
- **Evidence:** [notebook/checkpoint_2026_12_10.md](notebook/checkpoint_2026_12_10.md) §4.

## 12. The ablation ladder and the staged team (Dec 10)
- **Setup:** 100M-step warm-started arms from the macro-action team.
- **Kept:**
  - geometry features;
  - per-choice direction means with a residual shot.
- **Rejected:**
  - a freely learned shot;
  - four times more gradient steps;
  - held decisions;
  - a controlled carry.
- **Result:** the **staged team** (2.15B steps in five stages) beat every scripted team, the possession team 0.61, and
  every earlier learned team.
- **Evidence:** [notebook/checkpoint_2026_12_10.md](notebook/checkpoint_2026_12_10.md), [a full game](../media/history/staged_vs_possession_10min.mp4).

## 13. Set pieces and one run with everything (Dec 10)
- **Scripted shot model:** recalibrated with one logit shift to the measured conversion rates.
- **The set-piece loophole:**
  - Watching videos, we noticed many goals from set pieces: 29% of the staged team's goals came within 10 s of its own
    set piece, against an 18% base rate. It struck while defenders were still walking to their marks.
  - A 1.5 s wait before a set piece may be played removed the excess, and these became the **standard rules**.
  - Under them the staged team scores 0.42 / 0.75 / 0.70 / 0.79 against possession / direct / counter / press.
- **Five action-space options were all neutral** when added to the staged team: residual pass, free kick, tackle on
  demand, frame differences, an entropy bonus.
- **One run with every option** (795M steps from scratch) lost to the staged team 0.37. The options were removed.
- **Evidence:** [notebook/checkpoint_2026_12_10.md](notebook/checkpoint_2026_12_10.md) §8, [notebook/next_steps.md](notebook/next_steps.md).

## 14. From-scratch ablations (Dec 10–11)
- **Ablations:** eight runs of 100M steps each, all from scratch under the standard rules. Each removes one key
  decision: macro-actions, geometry features, mirror symmetry, scripted opponents, drills, shaping. A second seed of the
  full recipe gives the noise level.
- **What matters:** mirror symmetry, shaping and scripted opponents.
- **Style, not strength:** motor control (twice as many goals in its games) and geometry features.
- **Drills hurt:** without them a 100M-step run beats the staged team and every scripted team. This repeats, at 4v4 and
  under the final rules, what the 3v3 screen of stage 5 had found.
- **An annealing study** compared shaping schedules: decaying to a quarter stays the default.
- **Evidence:** [results.md](results.md#ablations-at-100m-steps), [docs/logs/ablations/](../logs/ablations/).

## 15. A league, and 500M steps per action space (Dec 11–12)
- **Evaluation as a league:** every pair of teams plays many games; 3 points for a win, 1 for a draw, goal difference
  breaks ties. Unlike a single rating, the table shows how a team gets its points, and its head-to-head matrix keeps
  non-transitive cycles visible.
- **Two 500M-step runs without drills,** one per action space (now in
  [docs/logs/teams/first_recipe/](../logs/teams/first_recipe/)):
  - **macro-actions** peaked at 100M steps and declined slowly, passing more while its players drew closer together;
  - **motor control** stayed behind for 300M steps, then learned to carry the ball past opponents and won that league,
    ahead of the 100M macro-action team, the staged team and all four scripted teams.
- **Paper:** [docs/paper/main.pdf](../paper/main.pdf). **Results:** [results.md](results.md).

## 16. Why long training degraded, and the fix (Dec 12–13)
- **The question:** why did the 500M macro-action team end weaker than its own 100M checkpoint? No bug: resumes were
  clean and PPO's statistics stable. Checkpoints about every 85M steps, replayed against the scripted teams, gave three causes:
  - **game length:** in one-minute games, the length it trained on, it never declined (0.55 throughout); in five-minute
    games it fell from 0.62 to 0.51, mostly by scoring less;
  - **collapse of the choice:** without an entropy bonus the entropy of the football action fell from 0.34 to 0.15 nats,
    and GET_BALL rose from 33% to 60% of choices;
  - **forgetting:** with only the eight newest snapshots in the league, the 497M team lost to its 94M self (0.47).
- **The fix** ([training.md](training.md#the-league)): games of 1–5 minutes, an entropy bonus of 0.001 on the choice
  (0.005 kept it near uniform and slowed learning, so that run was stopped at 100M steps), a league whose older half is
  a reservoir sample of the whole run and survives resumes, and evaluation on five-minute games with `best.pt`.
- **Macro-actions again, 500M steps:** above 0.5 against the scripted teams by 120M steps, then flat at 0.57–0.60 to
  500M, with no decline. Head to head it still loses to the 100M team (0.25): with macro-actions, extra training
  stops paying off after about 200M steps.
- **Motor control again, 500M steps:** defends first, scores almost nothing until 150M steps, then carries the ball
  into the goal more and more: 0.79 at 260M, 0.94–0.98 from 360M, four to five goals per game. It reaches the old
  run's final level 200M steps earlier and beats it 0.63 head to head. Its goals come from carrying, not shooting
  (two shots, four goals per game against possession); the keeper cannot smother a carried ball under the standard
  rules, which helps.
- **The final league** (256 ten-minute games per pair): motor control first with 4579 points, beating the scripted
  teams 0.99–1.00 and drawing with the 100M macro-action team (0.50); the 100M macro team second, unbeaten head to
  head; the new 500M macro team fifth.
- **Evidence:** [results.md](results.md), the paper's long-training section, `docs/logs/teams/`.


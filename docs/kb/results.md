# Results

Unless stated otherwise, every number here was measured the same way:
- final rules (`real6`);
- greedy (mode) play;
- 128 games per pair, sides alternating;
- score = P(win) + ½ P(draw);
- the standard error of a score is at most 0.045.

## The best team: no drills (100M steps from scratch)
`docs/logs/marl/abl_nodrills/model.pt`: the full recipe without drills, trained from scratch for 100M steps under real6 ([training.md](training.md#the-recommended-recipe-from-scratch-without-drills)). In 10-minute games:

| Opponent | Score | W / D / L | Goals for – against |
|---|---|---|---|
| r7 (256 games) | 0.78 | 0.65 / 0.25 / 0.10 | 1.72 – 0.54 |
| pro_possession | 0.64 | 0.52 / 0.23 / 0.24 | 1.76 – 1.13 |
| pro_direct | 0.88 | 0.81 / 0.14 / 0.05 | 2.64 – 0.52 |
| pro_counter | 0.80 | 0.73 / 0.13 / 0.13 | 2.35 – 0.75 |
| pro_press | 0.82 | 0.72 / 0.20 / 0.09 | 2.06 – 0.52 |

Source: `docs/logs/marl/paper/nodrills_confirm_10min.csv`. It is a single run; a second seed has not been trained.

## The staged team: r7
`docs/logs/marl/r7/model.pt`. Lineage, each step a full-state resume:

> final_high (1B steps, real3) → final_real4 (+0.9B, real4) → r0 (+50M) → r4 (+100M, geometry features) → r7 (+100M, per-choice heads with a residual shot)

**Against the scripted teams** (10-minute games). In brackets, under real4, before the bots' shot model was recalibrated (`real5`) and the set-piece wait added (`real6`):

| Opponent | Score | Goals for – against |
|---|---|---|
| pro_possession | 0.42 (0.61) | 1.02 – 1.28 |
| pro_direct | 0.75 (0.86) | 1.84 – 0.74 |
| pro_counter | 0.70 (0.84) | 1.45 – 0.77 |
| pro_press | 0.79 (0.80) | 1.64 – 0.52 |

Sources: `docs/logs/marl/final_pros_real6_2026_12_10.csv` and `final_r7_pros_2026_12_10.csv`.

**Against earlier learned teams** (real4, 10-minute games): Elo +28 over r4 (+5), final_v2 (0), final_real4 (−17) and final_high_ft (−46). Source: `docs/logs/marl/final_rr_2026_12_10.csv`.

**How its possessions end against pro_possession** (`marl.eval.scoring`):
- 35% reach the box;
- 32% end with the carrier tackled;
- 2.9 shots per game come from inside 12 m.

## From-scratch ablations
- **Setup:** 100M steps per run (40–50 min each), 4v4, `real6`, all from scratch. Each run removes one decision from the full recipe; `full_s12` repeats the full recipe with another seed.
- **Deviations:** the laptop shut down overnight, so `full_s12` stopped at 94M steps and is evaluated at that checkpoint. `nodrills` first crashed at start (`--p-drill 0` with drills listed; fixed in `marl/train.py`) and was rerun with `--drills ""`. The scripted-shot arm (`--heads 1 --shot scripted`) was dropped for time.
- **Evaluation:**
  - 5-minute games against each pro team;
  - a round robin of all runs plus r7.
- **Data:** `docs/logs/marl/paper/`; runs listed in `docs/logs/manifest.txt`.

| Run | Mean | possession | direct | counter | press | Goals for – against | Elo vs full |
|---|---|---|---|---|---|---|---|
| no drills | **0.68** | 0.60 | 0.69 | 0.76 | 0.69 | 1.04 – 0.44 | +203 |
| low-level actions | **0.46** | 0.41 | 0.45 | 0.46 | 0.52 | 1.39 – 1.55 | +9 |
| full recipe (seed 11) | **0.48** | 0.35 | 0.53 | 0.50 | 0.54 | 0.53 – 0.58 | +0 |
| no geometry features | **0.39** | 0.24 | 0.43 | 0.45 | 0.44 | 0.67 – 1.06 | -3 |
| full recipe (seed 12, 94M steps) | **0.49** | 0.35 | 0.54 | 0.50 | 0.58 | 0.62 – 0.65 | -10 |
| no scripted opponents | **0.36** | 0.22 | 0.38 | 0.37 | 0.48 | 0.77 – 1.39 | -63 |
| no mirror symmetry | **0.30** | 0.20 | 0.29 | 0.36 | 0.36 | 0.64 – 1.38 | -126 |
| sparse reward (goals only) | **0.32** | 0.23 | 0.39 | 0.34 | 0.34 | 0.95 – 1.69 | -221 |

r7, for reference, rates +45 Elo in the same round robin; no drills beats it 0.66 (5-minute games). Scores against the pros: 128 five-minute games each, mode play. Elo: Bradley–Terry fit to the round robin (`ablation_cross.csv`, 128 games per pair).

**Reading:**
- **Matter:** mirror symmetry, reward shaping and scripted opponents in the league. The two seeds of the full recipe are 10 Elo apart.
- **Change the style, not the strength (at 100M steps):** low-level actions (about 2.7 times as many goals at both ends) and geometry features (worse against the pros, level head to head).
- **Hurt:** the drill curriculum. Without it the run is the strongest team trained in the project. The cause is not isolated.

## Staged training against one long run
- **The unified run:** every option, including a residual pass, a free-kick choice, tackling on demand and frame differences. It trained from scratch under real6 for 795M steps.
  - r7 beats it 0.63 (10-minute games).
  - Against the pros it scores 0.24 / 0.33 / 0.31 / 0.42.
  - 65% of its possessions end with the carrier tackled.
- **Its snapshots** (`docs/logs/marl/paper/unified_curve.csv`) improve over the first few hundred million steps and then plateau below r7.
- **Each of those options was also neutral when added to r7** (scores against r7 after 50–100M steps):

  | Option | Score vs r7 |
  |---|---|
  | residual pass | 0.49 |
  | frame delta | 0.51 |
  | entropy bonus with λ 0.98 | 0.49 |
  | tackle on demand | 0.51 |
  | free kick | 0.48 |

- The options were removed from the code after this study. The unified run's checkpoints, which are not published, load only with the code from before that cleanup.

## Evaluation effects
- **Game length:** see `docs/logs/marl/paper/horizon.csv`. r7 against pro_possession was measured at 1, 3, 5 and 10 minutes, with mode and with sampled play.
- **Set pieces:** see the table below.

  | Rules | r7's goals within 10 s of its own set piece | Share of game time there | Bots' goals scored this way |
  |---|---|---|---|
  | real5 (immediate restarts) | 29% | 18% | 4% |
  | real6 (1.5 s wait) | 11% | 15% | — |

## Negative results worth knowing
- **Learned aim:** a freely learned shot, with aim and power from the policy, lost to the scripted aim at every budget. The residual shot did not lose.
- **Larger updates:** 4× more gradient steps per batch (8 epochs, 32k minibatches) hurt (0.45).
- **Held decisions and a controlled carry:** neutral once warm starts were fixed. Their earlier gain came from the warm-start bug.
- **Drills:** they halved full-game strength at 100M steps on 3v3. The final recipe keeps them at 15% of games.
- **League schemes:** in 3v3, seed variance (±0.15) exceeded the differences between PFSP, uniform and recent-only pools ([notebook/curriculum.md](notebook/curriculum.md)).

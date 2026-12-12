# Results

Every comparison is a football league: every pair of teams plays many games with sides alternating, a win is worth
3 points and a draw 1, and ties are broken by goal difference. Unless stated otherwise the games are played under the
standard rules, with each learned team playing its most likely action (mode play). The data behind every table is in
[docs/paper/data/](../paper/data/), and the trained teams are in [docs/logs/](../logs/README.md).

## The final league
Each pair plays 256 ten-minute games.

| Pos | Team | P | W | D | L | GF | GA | GD | Pts |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Motor control, 500M steps | 1792 | 1214 | 246 | 332 | 5222 | 2356 | +2866 | 3888 |
| 2 | Macro-actions, 100M steps | 1792 | 1166 | 309 | 317 | 3823 | 1799 | +2024 | 3807 |
| 3 | Possession (scripted) | 1792 | 873 | 408 | 511 | 2659 | 2018 | +641 | 3027 |
| 4 | Staged (macro-actions, 2.15B steps) | 1792 | 808 | 438 | 546 | 2459 | 1832 | +627 | 2862 |
| 5 | Macro-actions, 500M steps | 1792 | 439 | 435 | 918 | 1843 | 3242 | −1399 | 1752 |
| 6 | Counter (scripted) | 1792 | 377 | 417 | 998 | 1431 | 2969 | −1538 | 1548 |
| 7 | Direct (scripted) | 1792 | 356 | 451 | 985 | 1470 | 3110 | −1640 | 1519 |
| 8 | Press (scripted) | 1792 | 340 | 486 | 966 | 1195 | 2776 | −1581 | 1506 |

- **Motor control wins.** It beats each scripted team 0.82–0.89 (score = P(win) + ½ P(draw)) and the macro-action
  team trained alongside it 0.96.
- **Strength is not transitive.** The winner loses 0.26 to the staged team, which the runner-up beats 0.81, while
  the winner beats the runner-up 0.63. The table weighs this cycle against the whole field.

Teams: `docs/logs/teams/{motor_500m,macro_500m,staged}` and `docs/logs/ablations/no_drills` (the macro-action recipe at
100M steps). Matches: [final_league_matches.csv](../paper/data/final_league_matches.csv).

## Macro-actions learn fast, motor control learns further
Both 500M-step runs use the same recipe without drills; only the action space differs
([learning_curves_500m.csv](../paper/data/learning_curves_500m.csv),
[training_diagnostics_500m.csv](../paper/data/training_diagnostics_500m.csv)).

- **Macro-actions** peak at the first checkpoint (0.58 against the scripted teams at 96M steps) and decline slowly to
  0.48 at 500M. While declining the team passes more and its players draw closer together (team spread 24 m → 19 m).
  The action noise sits at its floor early and the policy barely moves (approximate KL near 0).
- **Motor control** stays below the macro team for 300M steps (0.38 at 158M, 0.44 at 311M), then rises to 0.73 and
  0.80. The rise coincides with a new skill: carrying the ball past opponents, from about one carry per game against
  the possession team to three, and from no goals against it to one every two games.
- Wall-clock: 4.4 h for macro-actions, 2.5 h for motor control on a laptop RTX 4070.

## Ablations at 100M steps
Each run removes one component of the full macro-action recipe and trains from scratch for 100M steps; a second seed of
the full recipe measures run-to-run variation. 128 five-minute games per pair.

| Pos | Team | W | D | L | GF | GA | GD | Pts |
|---|---|---|---|---|---|---|---|---|
| 1 | No drills | 980 | 385 | 171 | 2320 | 658 | +1662 | 3325 |
| 2 | Possession (scripted) | 793 | 479 | 264 | 1789 | 800 | +989 | 2858 |
| 3 | Staged | 609 | 602 | 325 | 1245 | 786 | +459 | 2429 |
| 4 | Motor control | 654 | 324 | 558 | 2676 | 2240 | +436 | 2286 |
| 5 | Full recipe | 524 | 539 | 473 | 1170 | 1062 | +108 | 2111 |
| 6 | No geometry features | 515 | 487 | 534 | 1375 | 1411 | −36 | 2032 |
| 7 | Counter (scripted) | 503 | 510 | 523 | 1207 | 1203 | +4 | 2019 |
| 8 | Full recipe, second seed | 444 | 582 | 510 | 1012 | 1095 | −83 | 1914 |
| 9 | Direct (scripted) | 457 | 535 | 544 | 1225 | 1340 | −115 | 1906 |
| 10 | Press (scripted) | 445 | 528 | 563 | 1089 | 1241 | −152 | 1863 |
| 11 | No scripted opponents | 432 | 416 | 688 | 1268 | 1764 | −496 | 1712 |
| 12 | No mirror symmetry | 343 | 357 | 836 | 1180 | 2116 | −936 | 1386 |
| 13 | Goals only (no shaping) | 268 | 290 | 978 | 1393 | 3233 | −1840 | 1094 |

**Reading:**
- **Run-to-run variation is large:** the two seeds of the full recipe are 197 points apart. Only gaps well beyond that
  are interpreted.
- **Matter:** mirror symmetry, reward shaping and scripted opponents in the league. Without scripted opponents the
  team concedes twice as many goals to the possession team (1.77 against 0.81 per game).
- **Hurt:** the drill curriculum. Without it the run is the strongest of the ablations, ahead of the staged team,
  which trained twenty times longer with drills. The cause is not isolated.
- **Change the style, not the strength (at 100M steps):** motor control (twice as many goals in its games) and the
  geometry features.

## Shaping schedule
Four from-scratch runs of the macro-action recipe that differ only in how the shaping weight evolves
([annealing_league_table.csv](../paper/data/annealing_league_table.csv)).

| Pos | Schedule | Pts |
|---|---|---|
| 1 | Decay to a quarter over 80M steps (second run) | 1522 |
| 2 | Decay to a quarter over 80M steps | 1117 |
| 3 | Decay to zero over 80M steps | 895 |
| 4 | Constant | 744 |

The two runs of the same schedule are 405 points apart, so the ranking between schedules is weak evidence. Constant
shaping finishes last, and the default stays decay to a quarter.

## Evaluation effects
- **Game length** ([game_length.csv](../paper/data/game_length.csv)): 85% of one-minute games between the staged team
  and the possession team are draws, against 27% of ten-minute games. Short games push every score toward a half.
- **Mode against sampled play:** a sampled policy redraws its choice every 0.1 s and scores 0.01–0.07 lower than mode play (the gap grows with game length).
- **Set pieces** ([set_piece_goals.csv](../paper/data/set_piece_goals.csv)): before the set-piece wait, 29% of the
  staged team's goals against the possession team came within 10 s of its own set piece, where it spent 18% of game
  time. A 1.5 s wait removed the excess (11% of goals in 15% of the time) and lowered its score against that team from
  0.61 to 0.42.

## Negative results worth knowing
- **Learned aim:** a freely learned shot, with aim and power from the policy, lost to the scripted aim at every budget.
  The residual shot did not lose.
- **Larger updates:** 4× more gradient steps per batch (8 epochs, 32k minibatches) hurt.
- **Many options at once:** a run from scratch with every option of the time (a residual pass, a free-kick choice,
  tackling on demand, frame differences) trained for 795M steps and plateaued below the staged team, which beat it
  0.63. Each option was also neutral when added to the staged team, and all were removed from the code.
- **Held decisions and a controlled carry:** neutral once warm starts restored the full optimizer state; their earlier
  gain came from a warm-start bug.
- **League schemes:** in 3v3, seed variance (±0.15) exceeded the differences between prioritized, uniform and
  recent-only snapshot pools ([notebook/curriculum.md](notebook/curriculum.md)).

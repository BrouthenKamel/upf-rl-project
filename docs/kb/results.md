# Results

Every comparison is a football league: every pair of teams plays many games with sides alternating, a win is worth
3 points and a draw 1, and ties are broken by goal difference. Unless stated otherwise the games are played under the
standard rules, with each learned team playing its most likely action (mode play). The data behind every table is in
[docs/paper/data/](../paper/data/), and the trained teams are in [docs/logs/](../logs/README.md).

## The final league
Each pair plays 256 ten-minute games.

| Pos | Team | P | W | D | L | GF | GA | GD | Pts |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Motor control, 500M steps | 1792 | 1488 | 115 | 189 | 13025 | 2717 | +10308 | 4579 |
| 2 | Macro-actions, 100M steps | 1792 | 1218 | 312 | 262 | 4140 | 1806 | +2334 | 3966 |
| 3 | Possession (scripted) | 1792 | 797 | 369 | 626 | 2629 | 3459 | −830 | 2760 |
| 4 | Staged (macro-actions, 2.15B steps) | 1792 | 751 | 444 | 597 | 2408 | 2204 | +204 | 2697 |
| 5 | Macro-actions, 500M steps | 1792 | 551 | 378 | 863 | 2194 | 3641 | −1447 | 2031 |
| 6 | Direct (scripted) | 1792 | 349 | 368 | 1075 | 1448 | 5121 | −3673 | 1415 |
| 7 | Press (scripted) | 1792 | 304 | 439 | 1049 | 1237 | 4582 | −3345 | 1351 |
| 8 | Counter (scripted) | 1792 | 300 | 395 | 1097 | 1326 | 4877 | −3551 | 1295 |

- **Motor control wins by breadth.** It beats the possession team 0.99 and the other three scripted teams in all
  256 games each (8–11 goals per game), and the macro-action team trained alongside it 0.98 (score = P(win) +
  ½ P(draw)).
- **Head to head, the best teams are level.** Motor control draws with the 100M macro-action team (0.50, 2.9 goals
  to 2.8) and beats the staged team 0.57. The 100M macro-action team is the only team nobody beats; it ranks second
  because it beats the scripted teams by less (0.63–0.90).
- **The 500M macro-action team** finishes fifth, behind the possession team, and loses 0.17 to the 100M team.

Teams: `docs/logs/teams/{motor_500m,macro_500m,staged}` and `docs/logs/ablations/no_drills` (the macro-action recipe at
100M steps). Matches: [final_league_matches.csv](../paper/data/final_league_matches.csv).

## Macro-actions learn fast, motor control learns further
Both 500M-step runs use the long-training recipe (games of 1–5 minutes, a league sampled over the whole run); only the
action space differs, plus an entropy bonus on the macro choice. Scores are in 5-minute games against the four
scripted teams, measured during training
([learning_curves_500m.csv](../paper/data/learning_curves_500m.csv)).

- **Macro-actions** pass 0.5 by about 120M steps, reach 0.59 at 183M and then hold 0.57–0.60 to 500M steps (0.595
  at the end). The controller bounds what the team can do with the ball, and it plateaus there.
- **Motor control** spends its first 200M steps learning to defend (0.23–0.30), then climbs quickly: 0.51 at 217M,
  0.80 at 293M, 0.96 at 472M, scoring 4.5 goals a game and conceding 0.7. It learns to carry the ball into the goal:
  against the possession team it scores 3.9 goals from 2 shots a game, the last touch 28 m out on average, after 15
  carries.
- Wall-clock on a laptop RTX 4070: about 6 h for macro-actions (with evaluations), 3.4 h for motor control.

## Training for long horizons
The first 500M-step runs ([teams/first_recipe](../logs/teams/first_recipe/)) were trained on 1-minute games with a
league of the 8 most recent snapshots. The macro-action team got weaker as it trained when judged in 5-minute games,
although not in 1-minute ones ([long_training_diagnosis.csv](../paper/data/long_training_diagnosis.csv), 256 games
per opponent and length):

| Checkpoint | 94M | 181M | 265M | 348M | 432M | 497M |
|---|---|---|---|---|---|---|
| 1-minute games | 0.549 | 0.541 | 0.557 | 0.563 | 0.557 | 0.554 |
| 5-minute games | 0.616 | 0.538 | 0.577 | 0.545 | 0.540 | 0.505 |

- **Mismatch:** the policy kept improving at the game it trained on; the 5-minute game rewards a different balance.
- **Collapse:** the entropy of the macro choice fell from 0.34 to 0.15 nats, and "get ball" rose from 33% to 60% of
  decisions.
- **Forgetting:** the 500M team lost 0.47 to its own 94M checkpoint, outside the league's recent memory.

**The fix:** games of random length between 1 and 5 minutes per block of games, an entropy bonus of 0.001 on the
choice, and a league whose older half is a reservoir sample of the whole run. With it the macro-action curve no longer
declines, and the new motor-control team reaches the first run's final level about 200M steps earlier and beats it
0.63 head to head. The new macro team loses 0.43 to the first one and 0.25 to the 100M team in 5-minute head-to-head
games: a stable curve against the scripted teams does not make it the strongest macro-action team.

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

# Media

Newest first. Red is team 0 (attacks right), blue is team 1.

## learned_4v4/: RL teams trained from scratch (4v4, Dec 7-8)
Attacking team, ATK (`atk_real2_long`): R6 fine-tuned 400M steps on the recalibrated `real2` rules (10 m goal, no keeper
dive: close chances convert like real football, long shots stay near-worthless). Games picked from wins; it wins about
21% of games vs scripted/tactical and about 10% vs the pro bots, most others are draws.
| Video | Match |
|---|---|
| [atk_real2_vs_pro_possession.mp4](learned_4v4/atk_real2_vs_pro_possession.mp4) | ATK vs held-out pro_possession (the strongest bot), 1-0: defends its box, wins the ball, carries it through the middle and scores |
| [atk_real2_vs_scripted.mp4](learned_4v4/atk_real2_vs_scripted.mp4) | ATK (red) vs held-out scripted, 1-0: a worked move into the box and a close-range finish, keeper home all game |
| [atk_real2_vs_pro_direct.mp4](learned_4v4/atk_real2_vs_pro_direct.mp4) | ATK vs held-out pro_direct, 1-0: absorbs sustained pressure in its own box, then a counter carried into the box |
| [atk_real2_vs_tactical.mp4](learned_4v4/atk_real2_vs_tactical.mp4) | ATK vs held-out tactical, 1-0 |

Final team, R6 (`real_r6_curriculum`): 1B steps from scratch, rules curriculum control -> real, every game below under the
`real` rules (8 m goal, keeper dive, smother). Shaded disc: keeper reach; white ring: ball carrier.
| Video | Match |
|---|---|
| [r6_1B_vs_pro_possession.mp4](learned_4v4/r6_1B_vs_pro_possession.mp4) | R6 (red) vs held-out pro_possession, 0-0: keeper home, man-marking, the pro bot's passing kept away from goal |
| [r6_1B_vs_pro_press.mp4](learned_4v4/r6_1B_vs_pro_press.mp4) | R6 vs held-out pro_press, 0-0 |
| [r6_1B_vs_scripted.mp4](learned_4v4/r6_1B_vs_scripted.mp4) | R6 vs held-out scripted, 0-0 |
| [r6_1B_vs_random.mp4](learned_4v4/r6_1B_vs_random.mp4) | R6 vs random, 2-0: the attack against a team that does not defend |
| [r6_1B_selfplay.mp4](learned_4v4/r6_1B_selfplay.mp4) | R6 vs itself, 0-0 |

Earlier runs (Run A `ctrl4_a` at 241M: control rules, league self-play with tactic bots and drills):
| Video | Match |
|---|---|
| [r3_150M_vs_pro_possession.mp4](learned_4v4/r3_150M_vs_pro_possession.mp4) | R3 (`real` rules, hybrid kick, structure potentials), 150M (red) vs held-out pro_possession, 0-0: shape held, ball kicked away |
| [r3_150M_selfplay.mp4](learned_4v4/r3_150M_selfplay.mp4) | R3 vs itself, 0-0: no passes, the ball is left idle for long spells |
| [e1_sparse_vs_tactical.mp4](learned_4v4/e1_sparse_vs_tactical.mp4) | E1, pure sparse reward + kick-bias start, 142M steps (red) vs tactical (blue), 1-0: carries and swarms |
| [e1_sparse_selfplay.mp4](learned_4v4/e1_sparse_selfplay.mp4) | E1 vs itself, 0-0: dribbling, no passes, defenders pack the goal |
| [ctrl4_241M_vs_tactical.mp4](learned_4v4/ctrl4_241M_vs_tactical.mp4) | learned (red) vs held-out tactical bot (blue), 1-0 |
| [ctrl4_241M_selfplay.mp4](learned_4v4/ctrl4_241M_selfplay.mp4) | learned vs itself, 0-0 |

## control_4v4/: ball control, tackles and game-AI tactics (4v4, Dec 7)
Control rule on: a white ring marks the ball carrier; tackles, traps and set pieces (orange ring: 5 m hold) are visible.
| Video | Match |
|---|---|
| [press_vs_block.mp4](control_4v4/press_vs_block.mp4) | high press (red) vs low block and counter (blue) |
| [block_vs_wing.mp4](control_4v4/block_vs_wing.mp4) | low block and counter (red) vs wing play (blue) |
| [tiki_vs_press.mp4](control_4v4/tiki_vs_press.mp4) | short passing (red) vs high press (blue) |

## rules/: env rule checks (3v3)
| Video | Shows |
|---|---|
| [set_pieces_repositioning_3v3.mp4](rules/set_pieces_repositioning_3v3.mp4) | everyone jogs to role spots at a restart (grey: where they were) |
| [set_pieces_3v3.mp4](rules/set_pieces_3v3.mp4) | throw-ins, corners, goal kicks (taker only) |

## selfplay/: learned teams (3v3 / 5v5)
| Video | Shows |
|---|---|
| [football_v4_vs_scripted_3v3.mp4](selfplay/football_v4_vs_scripted_3v3.mp4) | v4 champion vs scripted (2-0, 2-0) and a self-play game |
| [q9_best_arms_vs_scripted_3v3.mp4](selfplay/q9_best_arms_vs_scripted_3v3.mp4) | shaping screen: R3 then N2 vs scripted |
| [league_3v3.mp4](selfplay/league_3v3.mp4), [league_5v5.mp4](selfplay/league_5v5.mp4) | league self-play |
| [selfplay_3v3.mp4](selfplay/selfplay_3v3.mp4), [selfplay_5v5.mp4](selfplay/selfplay_5v5.mp4) | first self-play runs |

## single_agent/: PyTorch PPO / SAC / DDPG
| Video | Shows |
|---|---|
| [compare.mp4](single_agent/compare.mp4) | keeper task, the three algorithms side by side |
| [defender.mp4](single_agent/defender.mp4) | defender task |

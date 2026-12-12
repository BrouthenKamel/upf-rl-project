# Media

Videos referenced by the paper and the README, newest first. Red is team 0 (attacks right), blue is team 1.

## highlights/: goal reels of the best teams (real6, mode play)
Only the last 8 s before each goal (and 1.5 s after it) of a full game, rendered with `python -m env.simulation ... --highlights 8`.
| Video | Match |
|---|---|
| [nodrills_vs_pro_possession_goals.mp4](highlights/nodrills_vs_pro_possession_goals.mp4) | the 100M-step no-drills team (red) vs pro_possession, the strongest scripted team, in a 15-minute game: 3-1 |
| [nodrills_vs_r7_goals.mp4](highlights/nodrills_vs_r7_goals.mp4) | the no-drills team (red) vs r7 (blue), 15 minutes: r7 wins this one 3-2, though over 256 ten-minute games the no-drills team wins 0.78 |
| [r7_vs_pro_possession_goals.mp4](highlights/r7_vs_pro_possession_goals.mp4) | r7 (red) vs pro_possession, the strongest scripted team |
| [r7_vs_pro_direct_goals.mp4](highlights/r7_vs_pro_direct_goals.mp4) | r7 (red) vs pro_direct in a 25-minute game, won 5-0 |
| [r7_vs_pro_press_goals.mp4](highlights/r7_vs_pro_press_goals.mp4) | r7 (red) vs pro_press |
| [r7_goals.gif](highlights/r7_goals.gif) | the README's opening clip: r7's fourth goal against pro_direct, after a passing move |

## final/: the staged team, r7 (Dec 10), real4, mode play
r7 = final_real4 + full-state resume + geometry features + per-choice heads with a residual shot, about 0.25B steps beyond final_real4 (`docs/kb/notebook/checkpoint_2026_12_10.md`). Under the older real4 rules, in 10-minute games, it beats pro_possession 0.61, pro_direct 0.86, pro_counter 0.84 and pro_press 0.80 (the README's numbers are under the final real6 rules).

| Video | Shows |
|---|---|
| [r7_vs_pro_possession_10min.mp4](final/r7_vs_pro_possession_10min.mp4) | a full 10-minute game against the strongest bot: 2-0, 19 completed passes to 26 |
| [r7_vs_self.mp4](final/r7_vs_self.mp4) | r7 against itself over 3 minutes: 1-0 |

## selfplay/: where the multi-agent work started (3v3, Dec 5)
| Video | Shows |
|---|---|
| [league_3v3.mp4](selfplay/league_3v3.mp4) | an early league team against a scripted team: the "blob" that swarms the ball |

## single_agent/: PyTorch PPO / SAC / DDPG
| Video | Shows |
|---|---|
| [compare.mp4](single_agent/compare.mp4) | keeper task, the three algorithms side by side |

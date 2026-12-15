# Media

The slides website (`docs/site/`) plays these clips in place.

Every video is rendered with the game's own pygame viewer (`python -m env.simulation`), learned teams playing their
most likely action under the standard rules. Red is team 0 (attacks right), blue is team 1. Goal reels keep the last
8 s before each goal and 1.5 s after it (`--highlights 8`); event clips are cut the same way (`--events`) and labelled
in the top-left corner.

## league/: the final league's teams
| File | Shows |
|---|---|
| [motor_500m_goal.gif](league/motor_500m_goal.gif) | the README's opening clip: the motor-control team carries the ball from the halfway line into the possession team's goal |
| [motor_500m_vs_possession_goals.mp4](league/motor_500m_vs_possession_goals.mp4) | motor control at 500M steps against the strongest scripted team, a 10-minute game: 7-1 |
| [motor_500m_vs_direct_goals.mp4](league/motor_500m_vs_direct_goals.mp4) | … against the direct team |
| [motor_500m_vs_counter_goals.mp4](league/motor_500m_vs_counter_goals.mp4) | … against the counter team |
| [motor_500m_vs_press_goals.mp4](league/motor_500m_vs_press_goals.mp4) | … against the press team |
| [motor_500m_vs_macro_100m_goals.mp4](league/motor_500m_vs_macro_100m_goals.mp4) | motor control against the macro-action recipe stopped at 100M steps |
| [motor_500m_vs_macro_500m_goals.mp4](league/motor_500m_vs_macro_500m_goals.mp4) | the two 500M-step teams: motor control against macro-actions |
| [motor_500m_vs_itself.mp4](league/motor_500m_vs_itself.mp4) | self-play: the 500M motor-control team against itself, one minute |
| [macro_500m_vs_possession_goals.mp4](league/macro_500m_vs_possession_goals.mp4) | the 500M-step macro-action team against the possession team, 30 minutes |
| [macro_100m_vs_possession_goals.mp4](league/macro_100m_vs_possession_goals.mp4) | the 100M-step macro-action team against the possession team, 15 minutes: 3-1 |
| [macro_100m_vs_staged_goals.mp4](league/macro_100m_vs_staged_goals.mp4) | the 100M-step macro-action team against the staged team, 15 minutes (the staged team wins this one 3-2, though over 256 games the macro-action team scores 0.81) |

## progression/: one run learning
| File | Shows |
|---|---|
| [motor_10m_250m_500m.mp4](progression/motor_10m_250m_500m.mp4) | the motor-control run at 10M, 250M and 500M steps (top to bottom), each in the same minute against the possession team: no plan, then the first carries, then the finished team |
| [motor_10m_250m_500m.gif](progression/motor_10m_250m_500m.gif) | 12 s of the same, side by side |
| [motor_10m.mp4](progression/motor_10m.mp4), [motor_250m.mp4](progression/motor_250m.mp4), [motor_500m.mp4](progression/motor_500m.mp4) | 15 s of each published `motor_500m` checkpoint against the possession team, picked from 16 recorded games (`docs/site/viz.py progression`): at 10M a goal conceded, at 250M first dribbling goal after locking down defense, at 500M a dominant goal scored |

## slides/: short reels for the slides
The first three goals of a few recorded games (`docs/site/viz.py reels`), 8 s before each and 1.5 s after, with the teams named in the bottom-left corner.

| File | Shows |
|---|---|
| [motor_500m_vs_macro_500m.mp4](slides/motor_500m_vs_macro_500m.mp4) | motor control against macro-actions, both at 500M steps |
| [motor_500m_vs_possession.mp4](slides/motor_500m_vs_possession.mp4), [motor_500m_vs_direct.mp4](slides/motor_500m_vs_direct.mp4), [motor_500m_vs_counter.mp4](slides/motor_500m_vs_counter.mp4), [motor_500m_vs_press.mp4](slides/motor_500m_vs_press.mp4) | motor control at 500M steps against each scripted team |
| [macro_500m_vs_possession.mp4](slides/macro_500m_vs_possession.mp4) | macro-actions at 500M steps against the possession team |
| [motor_500m_vs_itself.mp4](slides/motor_500m_vs_itself.mp4) | self-play: the 500M motor-control team against itself |

## game/: the rules in play (motor control at 500M steps against the possession team; saves against the direct team)
| File | Shows |
|---|---|
| [saves.mp4](game/saves.mp4) | keepers reaching shots on target; inside its box a keeper dives (faster) and blocks with its hands |
| [tackles.mp4](game/tackles.mp4) | the ball changing hands from a carrier to an opponent: tackles and steals |
| [set_pieces.mp4](game/set_pieces.mp4) | throw-ins, corners and goal kicks: the restarting team waits 1.5 s while both teams reposition |

## scripted/: the four scripted styles
| File | Shows |
|---|---|
| [possession_vs_press.mp4](scripted/possession_vs_press.mp4) | 90 s: patient build-up against a high press |
| [direct_vs_counter.mp4](scripted/direct_vs_counter.mp4) | 90 s: long balls forward against a deep block that breaks fast |

## ablations/: what the components look like (100M steps each)
| File | Shows |
|---|---|
| [full_vs_no_mirror_goals.mp4](ablations/full_vs_no_mirror_goals.mp4) | the full recipe against the run without mirror symmetry |
| [goals_only_vs_possession.mp4](ablations/goals_only_vs_possession.mp4) | 3 minutes of the run trained on goals alone, against the possession team |
| [motor_vs_macro_100m.mp4](ablations/motor_vs_macro_100m.mp4) | 3 minutes of motor control against macro-actions at 100M steps: open, end-to-end football |
| [drills_showcase.mp4](ablations/drills_showcase.mp4) | 2×2 pygame showcase (`docs/site/viz.py drills`) of the hand-crafted training drills from `env/scenarios.py` (`1v1 shot`, `2v1 counter`, `keeper save`, `build-up`) played by the 100M full-recipe policy against the possession team |
| `duel_{mirror,shaping,opponents,drills,style}.mp4` | side by side, two 100M-step runs, each in its own game against the possession team (`docs/site/viz.py duels`): the full recipe and the run without the component (mirror symmetry; shaping, i.e. goals only; scripted opponents; for drills, the run without drills on the left and the full recipe with them on the right; for style, motor control on the left, macro-actions on the right). Each side is a 20 s excerpt of one of 32 recorded games that shows the difference the league measured: a goal scored or conceded (ending 2 s after it, the 2 s before it at half speed), or, for the side that concedes less, the longest spell of defending in its own third without conceding. A run shown on several slides shows a different game on each |

## history/: earlier stages of the project
| File | Shows |
|---|---|
| [staged_vs_possession_10min.mp4](history/staged_vs_possession_10min.mp4) | the staged team (2.15B steps) in a full 10-minute game against the possession team, under the rules before the set-piece wait |
| [staged_vs_itself.mp4](history/staged_vs_itself.mp4) | the staged team against itself, 3 minutes |
| [staged_vs_direct_goals.mp4](history/staged_vs_direct_goals.mp4), [staged_vs_possession_goals.mp4](history/staged_vs_possession_goals.mp4), [staged_vs_press_goals.mp4](history/staged_vs_press_goals.mp4) | the staged team's goal reels |
| [staged_goal.gif](history/staged_goal.gif) | a staged-team goal after a passing move against the direct team |
| [league_3v3.mp4](history/league_3v3.mp4) | an early 3v3 league team against a scripted team: the "blob" that swarms the ball |
| [single_agent_compare.mp4](history/single_agent_compare.mp4) | the single-agent keeper task: PPO, SAC and DDPG side by side |
| [single_agent_defender.mp4](history/single_agent_defender.mp4) | the single-agent defender task: SAC (top) and PPO (bottom) from the first report, 2× speed |

## striker/: one striker against defenders that learn (Part A)
Rendered with `python experiments/before_after_video.py` on branch `experiment-single-agent-diego` (the single-agent viewer, `rl.analysis.video`): red striker, blue
keeper and defender.

| File | Shows |
|---|---|
| [before_after_d2.mp4](striker/before_after_d2.mp4) | against D2, the self-play defender that stops every striker: the first report's striker (left) freezes, the striker trained with noise on the defender's features (right) scores in 4 of the same 5 episodes |

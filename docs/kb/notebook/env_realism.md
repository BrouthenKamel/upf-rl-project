# Environment realism audit and "rules v3" proposal

Question: which realism gaps make "swarm the ball and shoot from distance" the winning strategy, and which changes make
football-like play (keeper, roles, spacing, build-up, passing) pay? Builds on `behaviour_analysis.md` (diagnosis) and
`research_plan.md` §2/§5. Everything here is measured on `env.batched.BatchedMatch` (GPU) with bots; **repo code was not
modified**. Scratch extension (stamina, keeper reach, trap, kick cone, substeps) and all logs:
`/tmp/claude-1000/s/000796411712/scratchpad/realism/` (`xmatch.py` = the engine patch, `screen.py`, `screen2.py`,
`shot_probe.py`, `recv_probe.py`, `duel.py`, `tunnel.py`, `adapt.py`, `pvs.py`, `log_*.txt`).

## 1. Summary

1. **The user's hypothesis is half right.** The goal is wide (10 m = 15% of length, 24% of width; real 7% / 11%) and
   the keeper is a 2 m disc with no reach, so a *perfectly aimed* shot scores 76-88% from 10-30 m against the scripted
   keeper (corner aim, no noise). But **accuracy, not power, is what limits shots**: with the learned teams' action noise
   (kick angle sigma 0.1 = 9 deg) the same shots score 28-64%, and a naive centre shot is saved 67-100% of the time beyond
   15 m. Power is not penalised anywhere: 91% of learned kicks are at full power because nothing is lost by it.
2. **No variable we found makes passing pay by itself.** The passer bot scores 0.45-0.50 against the dribble-and-shoot
   scripted bot in *every* variant we tried (3v3 and 5v5; table 4). What the rules can do is (a) make pure
   kick-and-rush lose (structured bots beat the rusher 0.6-0.9), and (b) make a **keeper** and **position holding**
   valuable. Passing and spreading are then a plausible *consequence*, not something we have shown the rules reward.
3. **Why the blob wins today, in realism terms** (all measured): tackling is free and omnidirectional (a dribbler is
   robbed 100% of duels), players accelerate to 90% speed in 0.6 s and never tire (running at the ball costs nothing),
   the keeper cannot reach, walls return every long ball, and kicks take full control of a ball of any incoming speed
   (reception needs no skill, so there is nothing to practise by passing).
4. **Ranked recommendation** (3v3 score of scripted / passer / wall vs the rusher, 512 games, SE 0.012-0.018, goals per
   game in brackets; reference rules 0.25 / 0.22 / 0.38 [2.05]; rules v2 = goal 6 m + out of bounds, 0.55 / 0.57 / 0.61 [0.82]):

| rank | change | evidence | cost |
|---|---|---|---|
| 1 | **Keeper reach**: +1.0 m contact and kick radius for slots 0 and n ("hands") | v2 + hand: 0.69 / 0.73 / 0.69 [0.53]; scripted vs swarm 0.84 -> 0.96 (with stamina); best-aimed shots from 10-30 m with sigma 0.1 fall from 0.28-0.56 to 0.18-0.39 | goals -35%; keeper must be learned (good) |
| 2 | **Stamina**: speed and acceleration scale 0.5 + 0.5 s, drain 0.05 u^2 /s, regen 0.025 (1-u)^2 /s | v2 + stamina: 0.76 / 0.68 / 0.57 [0.80]; with hand 0.82 / 0.79 / 0.64 [0.56]; 5v5 0.81 / 0.83 / 0.60 | new observation feature; learned players may simply jog (untested) |
| 3 | **Out of bounds** (already implemented) | alone 0.34 / 0.25 / 0.48; +goal 6 0.55 / 0.57 / 0.61 | none |
| 4 | **Goal 8 m (3v3), 8-9 m (5v5)** instead of 6 m, to keep goals up | with 2 + 1 + 3: 0.79 / 0.73 / 0.67 [0.67]; 5v5 0.77 / 0.79 / 0.59 [0.80] | goal-width flag exists |
| opt | trap (player-ball restitution 0) | controlled receptions 0% -> 100% in the probe; no effect on bots (0.55 -> 0.55) | decide by an RL A/B, not by bots |
| reject | kick cone, kick scale 0.6, kick noise on top | cone 0.33 / 0.34 / 0.58; scale 0.6 0.71 / 0.63 / 0.49 at 0.51 goals; noise halves goals again | |

   **Recommended "rules v3"** = out of bounds + goal 8 m (5v5: 9 m) + keeper reach 1.0 m + stamina 1.0, no kick noise.
   3v3: 0.79 / 0.73 / 0.67 vs the rusher at 0.67 goals/game; 5v5: 0.77 / 0.79 / 0.59 at 0.80.
5. **Warning (measured):** a rusher that keeps one player home as keeper (`rusher+keeper`, `swarm+keeper`) holds the
   scripted team to 0.45-0.52 under *every* variant, including v3. So v3 makes keepers and holding positions pay and kills
   the pure blob, but "two chasers plus a keeper" is still as good as the scripted structure. Whether anything beyond
   that (spread, passing) emerges is a question for RL, not for these bots (section 6).

## 2. Realism audit

Scale facts: 3v3 pitch 65 x 42 m (2730 m^2, 455 m^2 per player; real 7140 / 22 = 325), dt = 0.1 s. Physics scale with
pitch length (`env/utils.py`: scale = L / 105).

| aspect | this env (3v3) | real football | consequence | measured |
|---|---|---|---|---|
| goal | 10 m = 15% L, 24% W (5v5: 11 m, 14% / 21%) | 7.32 m = 7% / 11% | shooting target 2x too big | shot probe, section 3.1 |
| keeper | 2 m disc, same speed as everyone, no reach, no hands; blocks 3 m of 10 m statically | arm span + dive covers ~75% of the goal | keeper rarely decisive; selected out in self-play | hand reach: section 3.1 |
| shot speed | full kick 24.8 m/s (0.38 L/s); real 30 m/s on 105 m (0.29 L/s) | | normalised, only 30% faster; fine | |
| ball vs player speed | 24.8 / 4.33 = 5.7x (power 0.4 = 2.3x) | shot 3.5x, pass 1.5-2x | long balls outrun everyone; interception by running is impossible | |
| ball roll | 0.96 per 0.1 s: halves in 1.7 s, rolls 2.5 v0 (62 m full power); real ball has far less drag | | any kick reaches anywhere; 15 m pass at power 0.5 takes ~1.5 s | |
| ball vs walls | restitution 0.7, no out of bounds | throw-ins, corners, goal kicks | long ball costs nothing, keeps territory | screen: out of bounds alone +0.1 |
| kick | ball velocity is **set**, not added; any direction within +-90 deg of heading, **even with the ball behind**; reach 1.8 m centre to ball; cooldown 0.5 s; simultaneous kickers average | foot contact, facing, first touch | the incoming speed is irrelevant: a 20 m/s pass is returned or shot first time without skill | recv probe |
| kick accuracy | none beyond action noise | error grows with power and with distance | full power is free | shot probe |
| reception | player-ball e = 0.3, player mass 10x ball: ball bounces off a non-kicking receiver | trap | 1 s after a power >= 0.5 pass the ball is typically 2.5-6 m from the receiver; control is mostly 0% | recv probe |
| dribbling | pushing the ball (no kick) keeps it glued ahead (contact for 97% of steps over 8 s at full speed) | needs touches | solo dribble is perfect and free | duel probe |
| tackling | any player within 1.8 m of the ball may kick it, any facing, no foul, no cost | contested, foul risk | a dribbler is robbed in 100% of 1v1 duels (2000 duels, never got past); a body-only blocker also stops the carrier (0% got past) but cannot take the ball | duel probe |
| body block | player-player e = 0.1, equal mass: bodies stop each other | | blocking works, shielding does not exist (ball is not shielded by facing) | |
| agility | 90% of top speed in 0.6 s, coasts 6 m after release, 180 deg turn 1.6 s | 3-4 s to top speed | players start and stop almost instantly; pitch-normalised accel 2.5x real | `dyn.py` |
| top speed | 4.33 m/s = 0.067 L/s; real 8.5 m/s on 105 m = 0.081 L/s | | 83% of real, pitch-normalised; fine | |
| stamina | none: constant sprint | sprint ~10% of the time, fatigue | chasing is free, so all players chase | stamina screen |
| offside | none | yes | no line to hold; irrelevant for a blob | not tested |
| observation | full state of all players and ball, noiseless, plus time left | partial | no scouting, no cost for leaving the ball | |
| time-space | 455 m^2 per player; crossing time 15 s (real 12 s) | 325 m^2 | similar; a 1.5x pitch did not help (previous doc) | |
| restarts | kickoff only; wall bounce otherwise | set pieces | no free possession after the ball leaves play | |
| tunnelling | ball moves up to 2.5 m per 0.1 s step vs a 3 m contact window | | **not an issue**: stationary blocker hit 100% (b <= 1.25 m) at all powers >= 0.4, 92% at b = 1.25 and p = 1; 4 substeps give the same | `tunnel.py` |

## 3. Experiments

All bots with action noise 0.1 unless noted. Scores are the structured team's score (win 1, draw 0.5) over 512 games of
60 s, alternating sides; SE of the score 0.012-0.018. Learned rows use the checkpoints of the earlier analysis.

### 3.1 Shots against the scripted keeper (`shot_probe.py`)

A shooter 6-40 m from goal (angle 0, 30, 60 deg), 4 powers, 5 aim points across the mouth, 24 reps each (8640 shots per
variant and sigma), only the keeper moves (scripted keeper policy, noise 0.05). Probability of a goal, by distance
6 / 10 / 15 / 20 / 30 / 40 m, full power, averaged over angles.

| variant | kick-angle sigma | centre aim | mean over 5 aims | best aim |
|---|---|---|---|---|
| reference | 0 | .35 .31 .15 .00 .19 .00 | .43 .50 .53 .60 .48 .26 | .61 .78 .76 .85 .86 .67 |
| reference | 0.1 | .36 .31 .33 .28 .28 .17 | .44 .41 .36 .27 .22 .18 | .54 .56 .50 .42 .28 .31 |
| goal 6 m | 0.1 | .35 .26 .22 .14 .03 .01 | .37 .29 .21 .11 .03 .02 | .44 .42 .28 .18 .06 .04 |
| keeper reach +1 m | 0 | .01 .03 .00 .00 .11 .00 | .23 .30 .34 .32 .24 .18 | .38 .53 .68 .72 .68 .46 |
| keeper reach +1 m | 0.1 | .06 .11 .14 .10 .12 .07 | .24 .22 .16 .14 .09 .05 | .36 .39 .25 .25 .18 .11 |
| goal 8 m + reach | 0.1 | .06 .11 .10 .04 .03 .00 | .21 .15 .10 .06 .02 .00 | .33 .26 .17 .10 .04 .00 |

- Power: with sigma 0.1 and the reference goal, mean goal probability from 20 m is 0.01 / 0.19 / 0.22 / 0.27 at power
  0.4 / 0.6 / 0.8 / 1.0 (30 m: 0 / 0.02 / 0.18 / 0.22). Power below 0.8 never reaches the goal beyond 20 m, so full
  power is simply the dominant strategy; there is no accuracy price for it.
- A **keeper with reach 1 m** saves a centre shot 97-100% from 6-20 m (86-94% with sigma 0.1). The remaining goals need corner placement:
  best aim with sigma 0.1 is 0.36-0.39 from 6-10 m and 0.11-0.25 from 20-40 m. This is the football-like regime
  (close, placed shots).
- "catch" (player-ball e = 0 for keepers) changed nothing in goal probability (keepers clear by kicking); it was dropped.
- Caveat: aim points are open-loop; a human-like shooter would shoot at the far post, so "best aim" is an upper bound.

### 3.2 Reception and control (`recv_probe.py`)

Kicker passes to a teammate at 8 / 15 / 25 m, powers 0.3-1.0, receiver running at the ball or standing, with or without
an interceptor 3 m off the line (200 reps per cell). "Control" = ball within 2.5 m of the receiver 1 s after the first
touch.

- Reference (e = 0.3), no angle noise: control is mostly **0%** for powers >= 0.5 (ball 2.5-5 m from the receiver after
  1 s, 15 m at power 1 over 25 m); only power 0.3 passes are reliably controlled (1.5-1.9 m).
- Player-ball e = 0: control **100%** for standing receivers at every power and distance, and 100% for running
  receivers without an interceptor (ball glued, 1.5 m). With sigma 0.1 the pass itself fails (receiver touches first
  only 23-80%).
- But kicks do not need control: the ball's incoming velocity is overwritten by a kick, so a receiver can always play
  the ball first time. That is why trap changes nothing at bot level (screen: 0.55 -> 0.55 with v2, 0.25 -> 0.21
  reference) and why "touch-on" passing inside the blob has no cost today.

### 3.3 Dribbling and duels (`dribble.py`, `duel.py`, 2000 reps each)

- Lone player pushing the ball for 8 s: the ball stays within 2.5 m for 97% of steps, equal to player speed. Dribbling
  with small kicks (power 0.35) is *worse* (13% of steps, ball 3.9 m ahead).
- 1v1, attacker pushes toward goal from 20 m behind a pressing defender: defender that kicks wins the ball in **100%**
  of duels (attacker never gets past); a defender that only uses its body is passed 0%, ball ends 29 m vs 21 m.
  The ball cannot be shielded (kicks work from 1.8 m, regardless of facing).
- Implication: ball progress comes from kicking, never from beating a man. That favours long balls (no cost of loss)
  over combination play.

### 3.4 Bot screens (`screen.py`, 3v3, 512 games per pairing)

Structured bot vs `rusher`; "goals" per game averaged over the three pairings; outs per game in brackets for the first.
v2 = goal 6 m + out of bounds; `hand` = keeper reach 1.0 m; `stam` = stamina 1.0; `trap` = player-ball e 0.

| variant | scripted | passer | wall | goals/g | outs/g |
|---|---|---|---|---|---|
| reference | 0.25 | 0.22 | 0.38 | 2.05 | 0 |
| v2 | 0.55 | 0.57 | 0.61 | 0.82 | 6.2 |
| trap | 0.21 | 0.21 | 0.36 | 2.16 | 0 |
| stam | 0.43 | 0.35 | 0.37 | 1.58 | 0 |
| hand | 0.40 | 0.46 | 0.58 | 1.21 | 0 |
| v2 + trap | 0.55 | 0.51 | 0.60 | 0.91 | 6.1 |
| v2 + stam | 0.76 | 0.68 | 0.57 | 0.80 | 4.4 |
| v2 + stam (x2 rates) | 0.80 | 0.75 | 0.54 | 0.77 | 3.8 |
| v2 + hand | 0.69 | 0.73 | 0.69 | 0.53 | 6.8 |
| v2 + hand 0.5 m / 1.5 m | 0.66 / 0.68 | 0.67 / 0.75 | 0.67 / 0.67 | 0.56 / 0.46 | 6.7 |
| v2 + stam + hand | 0.82 | 0.79 | 0.64 | 0.56 | 4.8 |
| v2 + trap + stam + hand | 0.83 | 0.80 | 0.65 | 0.59 | 4.9 |
| oob + hand + stam (goal 10 m) | 0.69 | 0.59 | 0.61 | 0.90 | 4.4 |
| g8 + oob + hand | 0.63 | 0.65 | 0.72 | 0.69 | 6.6 |
| **g8 + oob + stam + hand (v3)** | **0.79** | **0.73** | **0.67** | **0.67** | 4.6 |
| g8 + oob + trap + stam + hand | 0.75 | 0.71 | 0.67 | 0.71 | 4.7 |
| v2 + cone (kick only if ball within +-92 deg) | 0.33 | 0.34 | 0.58 | 1.05 | 6.0 |
| v2 + kick scale 0.6 | 0.71 | 0.63 | 0.49 | 0.51 | 5.0 |

5v5 (goal 6 -> 7 m in the v2 rows; the g8 row uses 8 m; reference goal 11 m; same bots):

| variant | scripted | passer | wall | goals/g |
|---|---|---|---|---|
| reference | 0.17 | 0.20 | 0.26 | 2.19 |
| v2 | 0.38 | 0.33 | 0.44 | 1.35 |
| v2 + stam | 0.63 | 0.51 | 0.42 | 1.28 |
| v2 + hand | 0.63 | 0.70 | 0.62 | 0.67 |
| v2 + stam + hand | 0.81 | 0.83 | 0.60 | 0.72 |
| **g8 + oob + stam + hand (v3)** | **0.77** | **0.79** | **0.59** | 0.80 |
| g8 + oob + hand | 0.61 | 0.65 | 0.62 | 0.76 |
| oob + hand + stam (goal 11 m) | 0.50 | 0.34 | 0.36 | 1.70 |

Notes: stamina is the lever against the rusher (it sprints continuously), keeper reach the lever against swarms and
long shots. At 5v5 the goal must also shrink (11 m -> 8): with the reference goal the same rules give 0.50 / 0.34 / 0.36.
Slowing the rusher does not rescue it (scripted vs rusher at speed x1 / 0.7 / 0.5: v2 0.54 / 0.62 / 0.60, v2 + stam
0.77 / 0.81 / 0.73).

### 3.5 Does passing pay? (`pvs.py`, `adapt.py`)

| variant | passer vs scripted, 3v3 | 5v5 | passes >= 5 m per game (3v3 / 5v5), success |
|---|---|---|---|
| reference | 0.45 | 0.39 | 1.1 / 2.8, 0.26-0.29 |
| v2 | 0.48 | 0.45 | 1.3 / 2.9, 0.27-0.35 |
| oob + hand + stam | 0.49 | 0.47 | 1.4 / 3.0 |
| g8 + oob + stam + hand | 0.49 | 0.50 | 1.4 / 3.1, 0.28-0.37 |

The passing bot never beats the dribble-and-shoot bot (SE 0.01-0.02). Scripted vs adaptive blobs (384 games):

| variant | rusher | rusher p0.6 | rusher+keeper | rusher+keeper p0.6 s0.7 | swarm | swarm+keeper |
|---|---|---|---|---|---|---|
| reference | 0.21 | 0.50 | 0.23 | 0.42 | 0.59 | 0.50 |
| v2 | 0.55 | 0.68 | 0.41 | 0.49 | 0.81 | 0.49 |
| oob + hand + stam | 0.66 | 0.88 | 0.45 | 0.51 | 0.83 | 0.52 |
| g8 + oob + stam + hand | 0.78 | 0.92 | 0.49 | 0.52 | 0.94 | 0.50 |

A chaser squad that keeps a keeper home matches the scripted structure everywhere. Our bots do not exploit the new
rules with passes, so these screens bound what bots can show, not what RL can find.

### 3.6 Earlier learned blobs under the new rules (`screen2.py`, 512 games, not retrained)

`g3_pfsp_fix_s0` (blob, trained on the reference rules) vs scripted: reference 0.66, v2 0.50, v2 + stam 0.31,
v2 + stam + hand 0.27, v3 (g8 + oob + stam + hand) 0.31. Scripted vs the blob: 0.35 (reference) -> 0.71 (v3). The blob has no keeper
and loses to a keeper with reach: its concessions go from 0.31 to 0.45 per game and its scoring from 0.85 to 0.08. Expected (distribution shift);
retraining is the real test.

## 4. Proposed changes (ranked)

All keep fixed shapes and need no host sync. File: `env/batched.py` unless noted; parity with `env/engine.py` /
`env/environment.py` means mirroring each in `World` and extending `tests/test_batched.py`.

### 4.1 Keeper reach ("hands") - rank 1
- **Football**: the keeper covers a real fraction of the goal; long and central shots are saved.
- **Mechanism**: removes the 25-30% conversion of unplaced long shots, so goals need placement (close range, corners,
  second balls), which needs teammates in positions. Gives a selection pressure for the keeper role.
- **Params**: `keeper_reach = 1.0` m (0.5 gives nearly the same: 0.66 / 0.67 / 0.67 vs 0.69 / 0.73 / 0.69; 1.5 m lowers
  goals to 0.46/g). Applies to slots 0 and n only.
- **Where**: `__init__`: `self.hand = zeros(P + 1); hand[[0, n]] = reach`. `_collide`: replace the overlap pre-check
  `(rad[:, None] + rad[None])` and `min_dist = rad[i] + rad[j]` by a static `rsum = rad[:, None] + rad[None]` with
  `rsum[:, ball] += hand`. `can_kick`: use per-player distance `kick_dist + hand[:P]` (this is what makes the keeper
  able to clear; without it the ball sits inside the keeper's circle). Scratch version: `XMatch._collide` and
  `XMatch.can_kick`. The `can_kick` observation feature follows automatically.
- **Side effects**: goals -35% (0.82 -> 0.53 under v2; 0.67 under v3). Visual: draw a gloves ring. The keeper is
  distinguishable only by slot; the entity net already has an index embedding.
- **Test**: v2 + hand must give >= 0.65 for scripted/passer/wall vs rusher (done: 0.69 / 0.73 / 0.69) and the
  keeper-guard fraction of a retrained team must exceed 0.5.

### 4.2 Stamina - rank 2
- **Football**: sprinting is limited; pressing and chasing cost.
- **Mechanism**: all-chase is free today (players run at the ball at 2.6-3.0 m/s even when not closest). With stamina
  the third chaser is wasted effort and recovers while holding a position, so rotating roles pays.
- **Params** (60 s games, strength 1): `f = 0.5 + 0.5 s` scales `player_max_speed` and `player_max_acceleration`
  (and the speed cap); `u = |v| / v_max`; `s += dt * (0.025 (1 - u)^2 - 0.05 u^2)`, clamped to [0, 1], reset to 1 at
  episode reset (not at goals). Sustained full sprint empties in ~20 s to a floor of 50% speed; rest recovers in ~40 s.
  Doubling the rates changes little (v2 + stam: 0.76 / 0.68 / 0.57; x2: 0.80 / 0.75 / 0.54).
- **Where**: new state `stam (B, P)` in `STATE` and `_reset`; `_move_players` as in `XMatch._move_players`.
  Observation: add the own stamina to `EXTRAS` (+1 feature, `obs_dim` + 1) so policies can manage it; opponent stamina
  can be left out first. This breaks checkpoint compatibility (retrain anyway).
- **Side effects**: new observation dimension; parity env needs the same state. Risk (untested): learned players may
  learn to jog so that nobody is ever tired; the bot screens cannot show that. Games also get slower (fewer goals under
  hand + stamina combined: 0.56 vs 0.82 under v2).
- **Test**: v2 + stam >= 0.65 vs rusher for all three bots (done: 0.76 / 0.68 / 0.57; wall is the exception); RL check:
  fraction of time all three players are within 5 m of the ball drops below 30%.

### 4.3 Out of bounds - rank 3 (done)
Already implemented (`out_of_bounds`, `set_distance` 5 m). Alone it moves 3v3 from 0.25 / 0.22 / 0.38 to 0.34 / 0.25 /
0.48 (previous doc); in bundles it contributes 4-7 outs per game. Keep.

### 4.4 Goal width - rank 4
8 m (3v3: 12% of length, 19% of width; 5v5: 10% / 15%) together with the keeper reach. With reach, 6 m gives 0.53
goals per game against 0.69 for 8 m, at similar scores against the rusher (0.69 / 0.73 / 0.69 vs 0.63 / 0.65 / 0.72).
The flag exists (`goal_width`). If goals per game fall below 0.5 in training, widen to 9 m before anything else.

### 4.5 Optional / speculative
- **Trap** (`restitution_player_ball = 0`, `env/config.py` or a rule): control after reception 0% -> 100% in the probe
  (3.2), bot screens neutral (0.83 -> 0.83 with hand + stam). It also helps solo carry. Cost: none in code; risk: free
  carries. Decide by RL A/B.
- **Tackle cost / touch immunity** (not tested): the duel probe says the ball cannot be held (100% stolen). A
  post-touch immunity of 0.3 s against opponents' kicks would allow dribbling but pushing the ball re-touches
  every step, which would make carriers invulnerable (swarm dribblers dominate). Needs a cap: e.g. one immune touch per
  possession, or a kick that fails with probability rising with the opponent's closing speed. High risk, do after v3.
- **Kick accuracy** `kick_noise` 0.2 rad: halves goals again (earlier screen). Not needed once the keeper has reach.
- **Offside**: not tested; it needs referee state and a defensive line to matter; a blob that never leaves the ball is
  unaffected. Rank low.
- **Reject**: kick cone (v2 + cone 0.33 / 0.34 / 0.58 because supporters lose first-time plays), kick scale 0.6 (0.51
  goals, scripted vs wall 0.49).

## 5. Recommended rules v3 and validation

```
v3 (3v3): goal_width 8, out_of_bounds true (set_distance 5), keeper_reach 1.0, stamina 1.0, kick_noise 0, kick_scale 1
v3 (5v5): same, goal_width 8 (reference 11)
```
Expected under v3 (bots, 512 games): 3v3 scripted / passer / wall vs rusher 0.79 / 0.73 / 0.67 at 0.67 goals/game;
5v5 0.77 / 0.79 / 0.59 at 0.80; scripted vs swarm 0.93-0.94.

**Validation before RL (CPU/GPU, about 30 min)**, in order. A pass at each step is required:
1. Implement the three switches (reach, stamina, optionally trap) in `BatchedMatch` and `World`; `tests/test_batched.py`
   parity in float64; check CUDA graph capture (all fixed shape).
2. Reproduce the screen with the repo flags: `--keeper-reach 1 --stamina 1 --goal-width 8 --out-of-bounds`, via
   `marl.gpu_eval.play_games(..., rules=...)`, scripted / passer / wall vs rusher. Gates: all three >= 0.6 at 3v3 and
   >= 0.55 at 5v5; goals per game 0.5-1.0; outs 3-8.
3. Adaptive blob sweep (`adapt.py`): rusher with power 0.6-1.0, speed 0.5-1.0, with and without keeper. Gate: scripted
   >= 0.5 against every one of them. Today `rusher+keeper` gives 0.45-0.52, i.e. the gate is met only marginally;
   treat that as the expected floor.
4. Pass check: passer vs scripted must stay >= 0.45 (it is 0.49); if a rule (like noise) drops it, reject that rule.
5. Learned-blob robustness (`screen2.py`): reference-rule checkpoints must lose clearly (they do: 0.31) - this confirms
   the new rules punish the old solution rather than reward it.
6. RL: `g3_pfsp` from scratch under v3 (130M steps, 2 seeds); success = keeper guard >= 0.5, spread >= 8 m, role R^2 >= 0.2
   (as in `behaviour_analysis.md` §3) and passes >= 5 m success >= 0.5. If the team still forms a blob under v3, the
   failure is exploration/credit assignment, not the rules, and the plan moves to the formation prior or BC warm start.

**Learnability risks**: (a) goal rate 0.7 per game is 3x sparser than the reference (2.0); keep the shaping fix and
the first-goal / random-start mixes. (b) Stamina needs the observation feature. (c) The shaping potential
(progress towards goal) still rewards long forward kicks; consider the possession / pass terms of
`behaviour_analysis.md` §3.3 together with v3, since the bots show the rules alone do not make passing pay (section 3.5).

## 6. What these experiments do not show

- Bots, not learners: all gains are measured against `rusher`, `swarm`, and variants; the bots were tuned to the
  reference rules and the scripted bot's supporters just stand. They show which rule makes a blob lose, not what a
  learner finds.
- Passing does not beat dribble-and-shoot in any variant (0.45-0.50), and `rusher+keeper` equals scripted (0.45-0.52).
  The rules above fix the pure rusher and make the keeper valuable; they give no direct reward for passing. If RL still
  does not pass, the remaining candidate is pressure (a way to win the ball back that is not free and total), see 4.5.
- Stamina interacts with learning (jogging); the first RL run should log the speed distribution.
- Single seeds per screen; SE 0.012-0.018 for 512-game scores, 0.02 for 384.

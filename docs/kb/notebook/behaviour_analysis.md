# Why our teams swarm: behaviour analysis and experiment plan

Question: the learned 3v3/5v5 teams beat the scripted team (~0.65-0.72) but play as a swarm, with no visible
positioning, roles or passing. Why, and what would change it?

Short answer (details and numbers below):
1. The learned teams play **kick-and-rush as one tight blob**: every player chases the ball, every kick is a
   full-power kick roughly at goal, nobody stays back, and the three (or five) players are interchangeable.
   On every metric they look like our hand-written `rusher` bot, only better at it.
2. **Kick-and-rush is a strong strategy in the current environment.** With equal execution noise, the `rusher` bot
   beats the structured `scripted` team 0.72 (3v3) and 0.79 (5v5), and the `passer` bot 0.74. The goal is wide
   relative to the pitch and to a 2 m keeper disc, a full-power kick carries ~60 m, and walls keep long balls in play.
3. **The reward also pays for open, keeperless play.** Each goal, *whichever side scores*, adds about +2.3 shaping
   reward to *both* teams, so scoring is worth ~+12.3 and conceding only ~-7.7. Swapping a defender for an attacker
   pays off as soon as it adds 0.63 goals scored per goal conceded.
4. Self-play locks the blob in. It forms within the first 10-20M steps and does not loosen over 150M steps, even
   after all shaping is annealed away. A keeper helps against the scripted team but loses against the blob, so
   keepers get selected out.

So "no football" is mostly a property of the game and the reward, not a learning failure. Reward tweaks on their own
will not produce structure while structure loses. The plan therefore starts by fixing the reward bug and changing the
rules so that structure pays; coordination-specific methods come after that.

All measurements below are CPU runs on `env.batched.BatchedMatch` with 60 s games from kickoff. Learned policies are
sampled stochastically, as in `marl.gpu_eval`. Figures give mean ± standard error over games. Scratch scripts are
in `/tmp/claude-1000/s/000796411712/scratchpad/behaviour/` (`record.py` holds the metrics).

## 1. Measured behaviour

### 1.1 Metric definitions (own frame, attacking +x)
- **spread**: mean pairwise distance between teammates. A player is a 2 m disc, so 2 m means touching.
  **hull**: area of the convex hull of the teammates.
- **d1/d2**: distance from the ball to the closest and to the 2nd-closest teammate.
- **keeper**: fraction of time player 0 is within 0.15 L of its own goal centre.
- **role R²**: share of positional variance explained by player index (0 means interchangeable players).
- **passes ≥5 m**: an owner change between teammates where the passer's last touch was a kick and the ball travelled
  ≥ 5 m. **touch-ons <5 m**: every other teammate-to-teammate change, i.e. bumps inside a cluster. The env's
  `passes` counter (used in `train/passes` and `eval/*_passes`) adds both together.
- **kick success**: among kicks that travel ≥ 5 m before another player touches the ball, the fraction where that
  player is a teammate.
- **press**: time from the opponent winning the ball until one of ours is within 3 m of it.

### 1.2 3v3 against the scripted team (128 games each)

Rows marked σ0.1 are bots with Gaussian action noise 0.1 on both sides; the unmodified bots are deterministic and
replay a single game.

| team | GF | GA | spread m | hull m² | d1 m | d2 m | keeper | role R² | territory | passes ≥5m | touch-ons <5m | kick succ | press s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scripted σ0.1 (vs scripted σ0.1) | 0.41±0.05 | 0.38±0.05 | 21.0±0.3 | 95±3 | 6.9 | 15.9 | 0.89 | 0.61 | 0.44 | 0.55±0.06 | 0.20 | 0.17±0.02 | 0.59 |
| passer σ0.1 | 0.31±0.05 | 0.47±0.05 | 23.3 | – | – | – | 0.89 | 0.71 | – | 0.75 | – | 0.23 | – |
| **rusher σ0.1** | 1.71±0.11 | 0.34±0.04 | 2.6±0.0 | 2 | 10.3 | 11.6 | 0.01 | 0.01 | 0.62 | 1.65±0.11 | 2.23 | 0.26±0.02 | 1.09 |
| pfsp (`g3_pfsp_s0`) | 0.85±0.08 | 0.33±0.04 | 3.4±0.0 | 3 | 11.1 | 12.4 | 0.00 | 0.02 | 0.74 | 1.41±0.11 | 3.46 | 0.27±0.02 | 1.62 |
| league (`g3_league_s0`) | 0.98±0.09 | 0.45±0.05 | 3.6±0.0 | 3 | 10.7 | 12.2 | 0.00 | 0.02 | 0.67 | 1.95±0.10 | 2.62 | 0.40±0.02 | 2.25 |
| recent (`g3_recent_s1`) | 0.98±0.08 | 0.46±0.05 | 3.7±0.1 | 3 | 10.8 | 12.4 | 0.00 | 0.02 | 0.74 | 2.66±0.11 | 2.41 | 0.47±0.02 | 1.80 |
| first-goal (`g3_pfsp_fg_s0`) | 0.82±0.08 | 0.34±0.05 | 2.8±0.0 | 2 | 11.5 | 12.8 | 0.01 | 0.01 | 0.64 | 2.23±0.12 | 2.41 | 0.42±0.02 | 2.49 |
| entity (`g3_ent_pfsp_s0`) | 0.98±0.08 | 0.48±0.06 | 3.6±0.1 | 3 | 10.5 | 12.0 | 0.01 | 0.01 | 0.68 | 2.27±0.10 | 2.75 | 0.46±0.02 | 2.32 |
| anneal (shaping → 0 by 100M) | 1.11±0.09 | 0.36±0.05 | 3.2±0.0 | 2 | 11.0 | 12.2 | 0.00 | 0.01 | 0.69 | 3.33±0.11 | 2.67 | 0.59±0.02 | 2.20 |
| old spacing (`sp3_space_s0`) | 0.40±0.05 | 1.16±0.06 | 8.9±0.2 | 31 | 10.9 | 15.1 | 0.00 | 0.15 | 0.69 | 0.76±0.08 | 1.04 | 0.17±0.02 | 2.80 |
| **uniform pool + bots (`g3_bots_s0`)**, added after the analysis | 0.70 | 0.49 | **13.1** | 19 | – | – | 0.02 | **0.34** | 0.74 | 0.60 | 1.09 | 0.14 | 1.92 |

In self-play mirrors the blob stays (spread 3.1-3.5 m; keeper ≤ 0.04). Games are open: pfsp mirror 1.79-2.02 goals
per side. Touch-ons are up to 12 per game (anneal and entity mirrors) against 0.5-1.1 kicked passes.

5v5 (128 games vs scripted):

| team | GF | GA | spread m | hull m² | keeper | role R² | passes ≥5m | kick succ |
|---|---|---|---|---|---|---|---|---|
| scripted σ0.1 | 0.54±0.05 | 0.49±0.06 | 20.3 | 334 | 0.86 | 0.57 | 0.69 | 0.13 |
| rusher σ0.1 | 1.90±0.14 | 0.42±0.05 | 3.2 | 6 | 0.01 | 0.01 | 1.46 | 0.20 |
| grown (`g5_pfsp_grow_s0`) | 1.00±0.07 | 0.41±0.05 | 3.8 | 9 | 0.00 | 0.01 | 1.50 | 0.21 |
| scratch (`g5_pfsp_s0`) | 0.77±0.08 | 1.06±0.05 | 7.6 | 44 | 0.00 | 0.07 | 1.36 | 0.22 |
| entity at 5v5 (`g5_ent_pfsp_s0`) | 0.85±0.08 | 1.12±0.08 | 4.3 | 9 | 0.00 | 0.02 | 2.09 | 0.37 |

![3v3 heatmaps](figs/behaviour_heatmaps_3v3.png)
![5v5 heatmaps](figs/behaviour_heatmaps_5v5.png)
![metrics](figs/behaviour_metrics.png)

What the numbers show:
- **One blob, no roles.** Teammates are 3-4 m apart (hull 2-3 m², against 95 m² for scripted). All three players
  have the same mean position, e.g. pfsp (40.2, 17.9), (39.6, 17.7), (39.6, 18.1); role R² is 0.01-0.02 (scripted
  0.61). The 5-player blob has a spread of 3.8 m.
- **No keeper and no defensive cover.** Player 0 is home 0-1% of the time (scripted 89%). Opponents' shots convert
  accordingly: on-target shots from inside 30 m score 89-98% of the time against a learned team in the mirror, and
  12-27% against the scripted keeper. Rusher shots against the scripted keeper convert 20%, 27% and 12% from 0-10,
  10-20 and 20-30 m.
- **Kick-and-rush.** For pfsp, anneal, entity and 5v5 grown respectively:
  - 91%, 96%, 78% and 87% of kicks are at full power (≥0.99).
  - The kick output is positive in 67-91% of steps with the ball in reach, and also in 18-35% of steps with no ball
    in reach.
  - The ball leaves at 20-26 m/s.
  - 0.1-0.3% of kicks are aimed within 15° of a teammate more than 4 m away (1.7% for 5v5 grown; scripted 21%, and
    36% at 5v5); there is almost never a teammate there to aim at.
  - Players who are not closest to the ball still run at it at 2.6-3.0 m/s, almost as fast as the closest player
    (2.7-3.1 m/s). Scripted supporters run at it at 0.9 m/s.
  - The blob is usually far from the ball (d1 ≈ 11 m, against 6.9 for scripted) because it keeps chasing its own long
    kicks. Its pressing is slower (1.6-2.5 s against 0.6 s).
- **The "passes" are not passing.** Kicked passes of 5 m or more (1.4-3.3 per game) are long kicks that a teammate
  in the same blob runs onto, and the pass network is uniform (e.g. pfsp 0→1: 28, 0→2: 41, 1→2: 17, 2→0: 44). Goals
  are almost never assisted (0.08-0.17 per game). The rising `train/passes` (6-21) mostly counts touch-ons inside
  the blob.
- **The learned blob is a better rusher, not something else.** Learned teams beat the noisy rusher bot
  (pfsp 0.81±0.03, league 0.90±0.02, anneal 0.73±0.03, entity 0.51±0.04). They beat scripted by 0.68-0.73 under the
  same conditions. The spread-out `sp3_space_s0` loses to the rusher 0.13±0.03.

### 1.3 Evolution over training
![evolution](figs/behaviour_evolution.png)

Pool snapshots were each played against scripted (64 games). The untrained policy has a spread of 9.0 m and role
R² 0.26. By 10M steps the spread is 4.1-5.5 m and role R² 0.01-0.03; by 20M it is 3.4-3.9 m. After that it stays at
3.1-3.7 m for the rest of training, 130-150M steps, while the goal difference against scripted keeps improving. In
the anneal run, shaping goes to 0 at 100M steps, and the blob does not loosen in the 31M shaping-free steps that
follow (spread 3.2-3.3 m). The 5v5 run grown from 3v3 is a blob from its first snapshot (spread 3.6 m, inherited)
and stays one (3.7-3.9 m). Kicked passes and kick success rise over training (league 0.4 → 2.4 passes per game,
success 0.12 → 0.47). That is better kick-and-chase, not structure.

## 2. Diagnosis (tests in order of how decisive they are)

### 2.1 Kick-and-rush is genuinely strong in this game (measured)

**Round robin of bots.** All teams have action noise σ=0.1, 128 games per pair, scores from the first team's side,
SE about 0.03-0.04. The `swarm` bots are the scripted team with every field player running the chaser logic
(approach, dribble at 0.35 power, shoot inside 0.45 L), so they differ from scripted only in team shape.

| pairing | 3v3 | 5v5 |
|---|---|---|
| scripted vs rusher | **0.29** (goals 0.52-1.58) | **0.21** (0.38-1.81) |
| scripted vs swarm+keeper | 0.46 | 0.46 |
| scripted vs swarm (no keeper) | 0.63 | 0.51 |
| rusher vs passer | 0.74 | – |
| swarm (dribbling) vs rusher | **0.02** (0.22-4.03) | 0.04 |

Conclusions:
- Team shape alone decides little: structured scripted against a dribbling swarm is 0.46-0.63.
- What wins is **full-power kicks at goal plus everyone following**. The same swarm that dribbles carefully is
  crushed by the rusher.
- **Structure loses to kick-and-rush in the current rules**, in both 3v3 and 5v5.

**Why kick-and-rush wins: geometry and physics.**
- At 3v3 the pitch is 65×42 m and the goal is 10 m wide: 15% of the pitch length and 24% of its width. In real
  football the goal is 7% of the length and 11% of the width. At 5v5 it is 11 m on an 80×52 m pitch.
- The keeper is a 2 m disc with no reach.
- A full-power kick leaves at 24.8 m/s and rolls about 62 m (2.5 × v0), against a player top speed of 4.3 m/s.
- The ball bounces off walls (restitution 0.7) instead of going out, so a long ball costs nothing and keeps territory.
- Every shot on target from 10-20 m scores 25-27% of the time even against a keeper.

**Rule ablations on bots (cheap and decisive).** Monkeypatched 3v3 dimensions and physics, σ=0.1, 128 games:

| rule variant | scripted vs rusher | passer vs rusher | scripted vs swarm | goals per game (scripted vs rusher) |
|---|---|---|---|---|
| current | 0.22±0.03 (0.29±0.03 in the round robin, other seed) | 0.20±0.03 | 0.60 | 2.19 |
| goal 10 → 6 m | **0.45±0.03** | **0.54±0.03** | 0.75 | 0.90 |
| kick impulse ×0.5 | 0.38±0.03 | 0.31±0.03 | 0.54 | 1.13 |
| kick-angle noise ∝ power (0.3·power ≈ 27° at full) | 0.38±0.03 | 0.43±0.03 | 0.71 | 0.91 |
| goal 6 m + power noise | **0.54±0.02** | **0.59±0.03** | 0.70 | 0.33 |
| goal 6 m + kick ×0.5 | 0.50±0.03 | 0.47±0.03 | 0.61 | 0.52 |
| pitch ×1.5 (same speeds) | 0.25±0.03 | 0.31±0.03 | 0.47 | 1.07 |
| ball friction 0.96 → 0.90 | 0.27±0.03 | 0.24±0.03 | 0.54 | 1.51 |

- A smaller goal and a power-accuracy trade-off on kicks are the levers that make structure competitive.
- A bigger pitch does not help.
- Caveat 1: smaller goals mean fewer goals and a sparser reward.
- Caveat 2: the bots were tuned for the current rules, so these numbers are lower bounds for structure.
- Not tested, because it needs engine changes: out-of-bounds with throw-ins and goal kicks instead of walls.

**Screen on the env's rule switches** (`BatchedMatch(rules=...)`, flags `--goal-width --kick-noise --out-of-bounds`;
bots with action noise 0.1, 512 games per pair; goal 6 m at 3v3, 7 m at 5v5; kick noise 0.47 rad at full power;
fix = `g3_pfsp_fix_s{0,1,2}`, trained under the reference rules):

| 3v3 variant | scripted / passer / wall vs rusher | fix vs rusher | fix vs scripted | goals per game | outs per game | 5v5: scripted / passer / wall vs rusher (goals) |
|---|---|---|---|---|---|---|
| reference | 0.21 / 0.19 / 0.38 | 0.69 | 0.73 | 2.11 | 0 | 0.23 / 0.24 / 0.28 (2.11) |
| out of bounds | 0.34 / 0.25 / 0.48 | 0.58 | 0.73 | 1.73 | 5.2 | 0.21 / 0.18 / 0.34 (2.01) |
| goal | 0.47 / 0.51 / 0.57 | 0.64 | 0.49 | 0.84 | 0 | 0.38 / 0.40 / 0.45 (1.21) |
| kick noise | 0.40 / 0.40 / 0.48 | 0.67 | 0.67 | 0.87 | 0 | 0.38 / 0.41 / 0.48 (0.88) |
| **goal + out of bounds** | **0.58 / 0.55 / 0.60** | 0.50 | 0.52 | 0.84 | 6.3 | 0.36 / 0.36 / 0.46 (1.35) |
| goal + noise | 0.52 / 0.55 / 0.54 | 0.62 | 0.50 | 0.29 | 0 | 0.49 / 0.52 / 0.54 (0.39) |
| goal + noise + out of bounds | 0.52 / 0.53 / 0.55 | 0.55 | 0.50 | 0.43 | 7.6 | 0.44 / 0.43 / 0.52 (0.68) |

- At 3v3, goal 6 m + out of bounds is the only variant where every structured bot beats the rusher while goals stay
  near 0.8 per game. The rusher falls from first to last in the bot round robin.
- Kick noise adds little on top and makes goals 2-3x rarer; it is not part of rules v2.
- The shaping-fix teams lose their edge under v2 (0.50 vs rusher, 0.52 vs scripted): what they learned exploits the
  reference rules.
- 5v5 does not flip with these settings (best without noise: 0.46); it needs its own goal width.
- Even the passer bot completes only 34-39% of its kicked passes of 5 m or more; scripted 16-18%.

**Exception found after the analysis:** `g3_bots_s0` (uniform pool + rusher/wall/passer training bots, 10% of
draws, no PFSP or exploiters) is the only learned team that spreads out (13.1 m) and differentiates roles
(R² 0.34), at a lower score (0.56 vs L2) and lower pass success (0.14). The full league with the same bots plus
PFSP and exploiters still swarms. One seed each: diverse structured opponents may break the blob, while PFSP and
exploiters, which concentrate training on the hardest snapshots, pull it back. Worth a seeded test.

### 2.2 The reward pays for open games (measured; a bug)
> **Status: fixed** in `env/batched.py` and `env/environment.py`. On a goal restart the potential now stays 0, so the
> next step pays Φ(kickoff) − 0 and shaping telescopes to zero between goals (`test_shaping_telescopes_across_goals`).
> The measured slope of shaping return against goals dropped from +2.18 to −0.13 (rusher mirror, 128 games).
> First-goal training (and the single-agent tasks) were never affected. The γ mismatch is not changed yet.
> Retraining `g3_pfsp_fix_s{0,1,2}` (131M steps): training score 0.66±0.07 vs 0.55±0.16 before, held-out L2
> 0.67/0.72/0.77, goals conceded to L2 0.27 vs 0.47 per game. Two seeds still swarm (3.1, 4.2 m); seed 2 spreads to
> 10.8 m (role R² 0.22). No keeper in any seed.

`BatchedMatch._rewards` sets the next potential to 0 on a goal (`nxt = where(scored, 0, potentials)`) and then
restarts from the kickoff potential. When the ball goes in, the conceding team's progress potential is about
-5·65/77 = -4.2, so it receives about +4.2 at the goal step. Measured over 171 goals: +4.16 for the conceder and +0.22
for the scorer.

Summed over a goal-to-goal segment, the shaping telescopes to −Φ(kickoff) ≈ +2.3 for *each* team, per goal, whoever
scores. A regression over 128 games (pfsp vs scripted) gives a shaping return per game of 0.68 + **2.30**·(total
goals) for one side and −1.00 + **2.38**·(total goals) for the other.

The effective payoffs are therefore **+12.3 for scoring and −7.7 for conceding**. A strategy that raises goals
scored and conceded equally (dropping the keeper, everyone attacking) earns +4.6 per extra pair of goals. That is
exactly what we see: no keeper, very open mirrors (pfsp mirror 1.8-2.0 goals per side).

Two further distortions:
- Shaping uses γ=1 while PPO uses γ=0.995. This adds a non-invariant term (1−γ)·Φ, which turns progress into a
  territory bonus of roughly 0.005·600·5·Δd/77 per game: about +2.9, or 0.3 goals, for keeping the ball 15 m closer
  to goal on average.
- Progress shaping pays immediately for forward kicks (+0.065 per metre, so a 40 m forward kick earns +2.6) and
  charges for back or square passes (a 15 m back-pass costs −1.0). This favours kicking long over keeping the ball.

Shaping is not required to *maintain* the blob (the anneal run keeps it), but it plausibly drives its emergence in
the first 10M steps.

### 2.3 Self-play selects against roles (measured, with a caveat)
We replaced one learned player with a scripted role (256 games, scores from the modified team's side). The other
players were not retrained, so this tests local best responses only.

| run | + scripted keeper vs scripted | + scripted keeper vs unmodified self | + lane supporter vs self |
|---|---|---|---|
| g3_pfsp_s0 (base vs scripted 0.66±0.02) | 0.66±0.02 (GA 0.33 → 0.06, GF 0.91 → 0.46) | 0.51±0.02 | 0.16±0.02 |
| g3_league_s0 (base 0.62±0.03) | **0.70±0.02** | **0.42±0.02** | 0.16±0.02 |
| g3_pfsp_anneal_s0 (base 0.65±0.02) | **0.75±0.02** | **0.39±0.02** | 0.16±0.02 |
| g5_pfsp_grow_s0 (base 0.64±0.02) | 0.64±0.02 (GA 0.36 → 0.17) | **0.56±0.02** | 0.40±0.02 |

A keeper helps, or does nothing, against the scripted team, but at 3v3 a two-player blob plus keeper loses to the
three-player blob. In a population that trains mostly against itself and its past snapshots, the keeper is
selected out.

At 5v5 the picture differs: a keeper is mildly *positive* even against the unmodified blob (0.56±0.02), yet the
5v5 runs never found one. That fits an exploration or local-optimum problem: the run grown from 3v3 inherits the
3v3 blob, and the scratch run swarms from the start. Hard PFSP, exploiters and bots do not change this, because their best responses in these rules are
blobs too (exploiter snapshots also swarm).

### 2.4 Execution noise (measured; secondary)
- All checkpoints have their policy std pinned at the floor (`--min-log-std -1.6`, σ = 0.20 on every action), which
  means a kick-angle error of 18°.
- Single-pass probe, 3v3 physics, best of 4 kick powers, 48 reps per cell, one interceptor that reacts:
  - With no noise, passes up to 30 m always arrive.
  - With σ=0.2, a *standing* receiver gets 38-46% at 10 m, 27-35% at 15 m and 19-31% at 20 m.
  - A receiver who runs at the ball gets 77-100% unless the interceptor starts 3 m from the line (35-60% beyond 5 m).
  - Receiving is a rebound, not a trap: 1 s after a fast pass to a standing receiver, the ball is often 5-14 m away.
- Playing pfsp deterministically against noisy scripted improves results (GF 1.09, GA 0.10, against 0.81/0.26
  sampled) but the blob stays (spread 3.6 m).
- At bot level, more noise *helps* structure (scripted vs rusher goes from 0.29 at σ=0.1 to 0.36 at σ=0.2, because
  long shots get less accurate).
- Conclusion: noise is not why swarming wins, but the noise floor caps how good deliberate passing can get.

![pass probe](figs/behaviour_pass_probe.png)

### 2.5 Hypotheses ruled out or weakened
- **Proximity shaping pulls everyone to the ball.** No: the proximity term is team-shared and uses the closest
  player only (`team_proximity=True`), and the anneal run still swarms with shaping at 0.
- **Shared parameters with a one-hot ID cannot express roles.** Unlikely to be the main cause. The entity network,
  which uses a learned index embedding, swarms identically (role R² 0.01), and the scripted test shows roles aren't
  rewarded. The ID does make breaking symmetry possible, so this is not a blocker.
- **Pitch too small.** At 3v3, area per player (455 m²) and the ratio of crossing time to speed (15 s) are close to
  real football. A 1.5× pitch did not favour structure in the bot ablation.
- **First-goal episodes vs full games.** Both swarm (spread 2.8 vs 3.4).

## 3. Proposed experiments (ranked by expected impact relative to cost)

Each experiment is about 1.6 h and roughly 130M steps on the current GPU budget, unless noted. Unless stated
otherwise, success is measured on the scripted suite **plus** these football-likeness metrics: spread ≥ 8 m (3v3),
keeper ≥ 0.5, role R² ≥ 0.2, kicked passes ≥5 m ≥ 3 per game with success ≥ 0.5, assisted goals ≥ 0.3 per game,
and touch-ons excluded from "passes". To catch strategies that only beat rushers, also report the score against the
noisy rusher and passer bots.

1. **Fix the goal-step shaping refund and the γ mismatch** (an hour of work plus one run; high impact on incentives).
   - In `env/batched.py::_rewards` (and `FootballEnv` for parity, then update `tests/test_batched.py`), set the
     post-goal potential to the kickoff potential instead of 0: `nxt = where(scored, Φ(kickoff), Φ(s'))`.
     Per-segment shaping then telescopes to 0 and goals are a symmetric ±10.
   - Set `REWARDS["gamma"]` to the PPO γ (pass it from `marl/train.py`).
   - Check with the regression in §2.2: the slope of shaping return against goals should be ≈ 0.
   - Experiment: `g3_pfsp` with the fix vs the current `g3_pfsp_s0` (two seeds each).
   - Expect fewer goals against, keeper time > 0, and possibly lower spread. It may not remove the blob alone,
     because 2.1 says the blob is also strong under symmetric payoffs.
2. **Change the rules so structure pays** (a small env change plus 2-3 runs; highest expected impact).
   - Add constructor knobs to `BatchedMatch` and `--flags` to `marl/train.py`:
     - (a) `goal_width` override, or a goal-scaling exponent of 0.6 instead of 0.3 (6 m at 3v3);
     - (b) kick-angle noise proportional to power, `angle += k·power·N(0,1)` with k ≈ 0.3, applied in `_kick`, so
       short passes are accurate and long kicks are not;
     - (c) optional: out-of-bounds plus restart for the opponent (throw-in, goal kick, corner) instead of wall
       bounces. This is the biggest structural change; implement it in `_walls` and `_restart` as kickoff-style
       placements, then re-validate with `tests/test_batched.py`.
   - First re-run the bot round robin under each variant (the scripts exist) and keep variants where scripted or
     passer ≥ rusher **and** goals per game ≥ 0.8. Our data: goal 6 m alone gives 0.45 and 0.54 at 0.90 goals per
     game; goal 6 m plus power noise gives 0.54 but only 0.33 goals per game, which risks too sparse a signal.
   - Then train `g3_pfsp` from scratch under the chosen variant. Optionally start from `g3_pfsp_s0` to test whether
     the blob unlearns.
   - Success: football metrics move towards scripted, and the learned team beats both the rusher and scripted under
     the new rules.
3. **Replace progress shaping with possession and pass terms, and track football metrics** (moderate work, one or two
   runs).
   - Progress shaping currently pays for long kicks forward and charges for back-passes. Instead:
     - (a) a team pass reward +r (r ≈ 0.5-1) for a completed *kicked* pass ≥ 5 m, capped per possession, with
       touch-ons not counted;
     - (b) a small possession-retention potential (+ while the last toucher is ours), annealed to 0 like
       `--anneal-shaping`.
   - Add the §1.1 metrics to `marl/suite.py` and to training eval, and split the env `passes` counter into
     kicked ≥5 m and touch-ons.
   - Run with fix 1, on the current rules and on the best rule variant from 2.
   - Watch for pass farming (short back-and-forth passes); the cap and the 5 m minimum guard against it.
4. **Formation or role prior with annealing** (moderate; directly targets symmetry breaking).
   - Two options:
     - (a) A per-player positional potential towards a ball-relative formation anchor for each slot (slot 0: between
       ball and own goal at stand-off 2.5 m, as in `gameai.batched_bots._keeper`; slots 1..n-1: scripted support
       lanes), weight around 0.5, annealed to 0 over 50M steps.
     - (b) Better: a behaviour-cloning warm start from the scripted or passer team (data is free: run the bots in
       `BatchedMatch` on the GPU), then PPO with a KL penalty to the BC policy that decays, AlphaStar-style.
   - Success: whether roles **survive** after the prior is gone. Track role R² and keeper over training. If roles
     collapse back to a blob once the prior is off, that confirms 2.1 and 2.3, and only rule changes will help.
5. **Lower the noise floor and decouple kick noise** (trivial: a flag exists).
   - `--min-log-std -3.0` (σ 0.05), or a state-dependent std head, optionally with a separate lower floor for the
     kick-angle dimension.
   - Evaluate both sampled and deterministic.
   - Expected: more accurate passes (the probe goes from about 30% to 100% for standing receivers at 15-20 m) and a
     modest score gain. Do this together with 1-3 rather than as a standalone fix.
6. **Opponents that punish blobs** (cheap once 2 is in).
   - Under the new rules, add `wall` and `passer` bots, plus a "counter" bot (keeper plus one deep outlet who kicks
     long into the space behind the blob) to `--bots` with `--p-bot 0.2`.
   - In the current rules this will not help: 2.3 shows blob strategies are the best responses.
7. **Credit assignment / hierarchy** (higher cost; only if 1-4 show structure pays but PPO cannot find it).
   - Per-agent counterfactual baselines (COMA, or a MAPPO-style value with agent-specific features). The critic
     already sees the full state.
   - Or a high-level discrete option per player (chase / support lane / hold / press / keep goal) that calls
     scripted skills, trained with the same league. If even this policy chooses "all chase" under the current
     rules, that independently confirms the strategic diagnosis.

Suggested order: (1) and the bot screen for (2) right away (the screen is CPU-only and already scripted); then train
1 + 2 + 5 together against 1 alone (two seeds); then add 3 or 4 on the better setting.

## 4. Caveats
- Bot results depend on our hand-written bots. The rusher, scripted and swarm variants share skill code, which makes
  the shape comparison fair, but none of them is optimal.
- σ=0.1 noise was added to bots so games differ. Without it, every game from kickoff is the same.
- Role injection tests local best responses without co-adaptation.
- The rule ablations change dimensions or physics that the learned policies never saw, so they say what *could* pay
  under new rules, not what our checkpoints would do.
- Standard errors treat games as independent. All games use one seed per configuration, and checkpoints are single
  training seeds.

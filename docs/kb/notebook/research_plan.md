# Research plan: strong *and* football-like multi-agent play

Status: a plan. Nothing in it is implemented yet. It builds on [football_marl.md](football_marl.md) (milestones M0–M4 and the literature table), whose M0 (batched env, suite, 3-seed runner) and most of M1/M2 are now done. This document does not repeat that material. It asks one question: **why do our teams win but swarm, and what would make them play football?** Speculative points are marked *(spec.)*.

## 0. Summary

- **Diagnosis first.** The swarm is measured: the two field players of our best 3v3 team are on average **2.9 m apart** (suite `spread` 0.045·L; the discs are 2 m wide). Six mechanisms could each cause it, and they predict different signatures (§2). Several can be told apart for little or no training compute.
- **Top hypotheses, ranked by prior × cheapness to test:**
  - **H1. Budget phase.** Ball-chasing is a phase, not a ceiling. DeepMind's 2v2 humanoids crowded the ball for the first 1.5·10⁹ steps, and division of labour only rose after that. We stop at 1.3·10⁸.
  - **H2. Noisy ball control.** All our runs sit at the log-std floor (σ = 0.20 on every action dimension, including in evaluation). That means 18° of kick-angle noise and ±5 m/s of kick-speed noise. Passing is a lottery, and a second player 3 m away is the best insurance for loose balls.
  - **H3. Incentive/credit structure.** Team-shared, dense, *possession-blind* ball-progress shaping pays for boot-and-chase. GAE with γλ = 0.945 has a 1.2 s credit half-life, while off-ball positioning pays off 2–5 s later.
  - **H4. The physics rewards an escort.** Body-blocking teammates, walls instead of touchlines, no stamina, slow turning and a large pitch per player.
- **Per-agent networks: not yet, and they are not the main lever.**
  - We run shared-parameter PPO with a one-hot ID. Rewards are team-shared, so the per-player critic is effectively a centralised V(s).
  - With full observability plus an ID, a shared network can already represent any per-slot policy. So separate networks change the optimisation (gradient interference, symmetry breaking), not what can be represented.
  - The evidence that individual or partially shared parameters help when roles are heterogeneous is real (Fu et al. 2022; SePS; Kaleidoscope), and the test is cheap. We include it as one factor of the first screen.
  - We predict it will *not* remove the swarm by itself. The parts of "actual MARL" that matter more here are:
    - **per-agent credit**: counterfactual baselines;
    - **coordinated simultaneous updates**: JRPO/HAPPO/autoregressive actions;
    - **decentralisation under partial observability**, which today is trivial because everyone sees everything.
- **First five experiments** (§5):
  1. **E0.2 "Does structure pay?"** A bot-vs-bot tournament between swarm and structured scripted teams across physics variants. No RL training.
  2. **E0.3 noise probe** plus the football metric panel on existing checkpoints. No training.
  3. **E1 long run**: 3 seeds × 1·10⁹ steps, tracking division of labour.
  4. **E2 fractional-factorial screen**: 2^(5−1), 3 seeds, 2.6·10⁸ steps. Factors: kick-noise floor, GAE λ, shaping (constant vs possession-gated and annealed), JRPO, per-slot parameters.
  5. **E3 env variants** (stamina, touchlines, turn rate, pitch size) chosen by E0.2, with the best E2 learner.

## 1. Problem framing: what we optimise and how we measure it

### 1.1 "State of the art": strength
Self-play reward is not a measure of strength. We use three measures:

- **S1. Elo vs a frozen anchor panel**
  - Bradley–Terry fit, random team = 0. The panel is the held-out scripted ladder (`scripted_l1..l3`) plus frozen champions (`g3_league_s0`, `g3_pfsp_s0`, later the best of each phase).
  - It also gains **new held-out bots** that are never trained against: a formation/pitch-control passer (HELIOS-style, §5) and a pressing team.
  - Training-visible bots (`rusher`, `wall`, `passer`) are reported separately and never mixed into S1.
  - The ladder already saturates (our teams score 0.97 vs random), so the champions carry most of the resolution.
- **S2. Exploitability proxy.** Train a fresh main exploiter against the frozen agent for a fixed budget (1·10⁸ steps) and report its win rate. Lower is better. This is the quantity FXP/GFXP optimise, and Elo cannot show it.
- **S3. Zero-shot cross-size score** (1v1–5v5) for entity networks.

### 1.2 "Feels like football": a metric panel
We make "it swarms" a number. The panel is built from metrics that sports science and DeepMind's football work have validated. None of them may appear in the reward of the run it evaluates, because a metric used in the reward stops measuring anything (Goodhart). Metrics are role-agnostic: the keeper is found by position, not by slot 0.

| ID | Metric | Definition (per game, averaged) | Source | Target |
|---|---|---|---|---|
| F1 | **Division of labour (DOL)** | 1 − P(≥2 teammates within r of ball \| ≥1 within r), with r = 3 m | Liu et al. 2022 (2 m, humanoids; reached > 0.85) | ≥ 0.8 |
| F2 | **Team shape** | length, width, length-per-width (LpW) ratio, stretch index (mean distance to centroid), hull area (n_field ≥ 3); each split in vs out of possession | Folgado et al. 2014 (GK+3v3+GK youth SSGs) | expands with the ball, contracts without it (area ratio > 1.2) |
| F3 | **Centroid coupling** | correlation of the two teams' longitudinal centroid positions; centroid distance | Frencken et al. 2011 (strongly in-phase in 4v4 SSGs) | r ≥ 0.8 |
| F4 | **Pass structure** | passes per possession, completion, length distribution (/L), progressive passes, line-breaking passes (passes that leave fewer opponents goal-side of the ball), A→B→C sequences, pass-network centralisation | TiZero Table 2 (19 passes/game, 73% completion) | completion ≥ 70%; median length ≥ 0.15 L |
| F5 | **Possession structure** | distribution of possession duration and touches; turnovers per minute; share of possessions with ≥ 2 passes | Reep & Benjamin-style sequence statistics | heavy tail, not all 1-touch |
| F6 | **Off-ball quality** | **receiver OBSO** at reception (pitch control × transition × score model); team pitch-control share; "runs into space" (off-ball velocity toward regions of rising teammate pitch control) | Spearman 2018; Liu et al. 2022 | rises over training, above the structured bot |
| F7 | **Defence and pressing** | defenders goal-side of the ball; pressers within 5 m of the carrier 2 s after a turnover; defensive line height; PPDA-like ratio | analytics practice | goal-side ≥ 1 at all times |
| F8 | **Role differentiation** | mutual information I(slot; zone) on per-slot heatmaps; role stability across games; role assignment by Hungarian matching to a formation template | Bialkowski et al. 2014 | > 0.3 bits, stable |
| F9 | **Realism distance** *(spec.)* | Fréchet distance or classifier two-sample test between scale-free local-configuration features (the k nearest players around the ball, distances divided by top speed, i.e. "seconds to reach") of our games and real tracking data | Metrica sample (3 matches), SkillCorner open data (10 matches), PFF WC2022 (64 matches); all load through `kloppy` | lower is better |
| F10 | **Judged football-likeness** *(spec.)* | blind pairwise "which clip looks more like football?" on 10 s clips → Bradley–Terry; a VLM judge used only as a screener, after agreement with humans is checked (κ) | — | above the structured bot |

Targets are anchored to two references. The first is the structured scripted team (§5), measured under the same physics. The second, where team sizes allow, is published small-sided-game data. 3v3 here means keeper + 2 field players, which is too few for hull or shape metrics. We therefore recommend **4v4 (GK+3) as the football-likeness testbed**, matching the GK+3v3+GK format of Folgado et al. 2014, and keep 3v3 for fast iteration.

We also adopt DeepMind's mechanistic probes, which are cheap on our batched env:
- **Counterfactual policy divergence (CPD)** by entity: how much the action distribution moves when one teammate or opponent is displaced. Early in training the ball dominates (40× the teammate in Liu et al. 2022).
- **Pass-value correlation**: does the critic value the ball travelling toward an open teammate?
- **Probe task**: a passer with an unmarked receiver on one wing.

### 1.3 Evaluation protocol
- For every checkpoint: 512 games per panel opponent, 60 s, kickoff restarts, sides alternated. Report the S and F panels.
- Our policies are evaluated both stochastically (as today) and **deterministically with kickoff jitter**. A small random displacement at kickoff replaces action noise as the source of game diversity, because deterministic-vs-deterministic games currently replay the same game.
- Per seed, aggregate over the last 5 snapshots, which removes within-seed noise. Across seeds, report the interquartile mean (IQM) with 95% stratified-bootstrap CIs and the probability of improvement P(X > Y) (rliable, Agarwal et al. 2021).
- Elo: one round-robin over the final snapshots of all conditions plus the panel, 256 games per pair, bootstrapped over games and seeds.
- **Power.** The between-seed s.d. of score is ≈ 0.15. With 3 seeds per arm, the minimum detectable difference (80% power, α = 0.05) is ≈ 0.34; with 5 seeds 0.27; with 10 seeds 0.19.
  - Every config difference we have reported so far (0.48 / 0.55 / 0.65) is **below the minimum detectable difference**.
  - So screening uses lower-variance responses (DOL, spread, completion, Elo against the frozen panel) together with factorial designs, which estimate every main effect from all runs. Headline claims need 5 seeds.
- Pre-registration: each experiment below states its hypothesis and decision threshold before it runs. The held-out panel is versioned by name, never edited (as in `marl/suite.py`).

## 2. Why do they swarm? Mechanisms, signatures, discriminating tests

| # | Mechanism | Evidence in our code and literature | Predicted signature | Cheapest discriminating test |
|---|---|---|---|---|
| H1 | **Budget phase**: ball chasing precedes coordination | Liu et al. 2022: DOL *falls* for the first 1.5·10⁹ steps, then a transition; 8·10¹⁰ total. Liu et al. 2019: random → ball chasing → cooperation. MARLadona: team play after ~4 h on an RTX 2060 | DOL, spread and pass length rise late and steadily | E1: 1·10⁹ steps, metrics every 5·10⁷ |
| H2 | **Noisy ball control**: the σ floor turns passes into lotteries and makes close support the insurance | Every run ends at `action_std` = 0.202 = e^−1.6 (the floor). Kick-angle noise σ = 0.2·90° = 18°, so 1σ ≈ 6.5 m lateral error at 20 m. Kick-power noise ±0.2·24.8 m/s gives ±12 m of roll distance. A "soft trap" kick cannot be soft. Evaluation is stochastic too | Low completion; passes mostly short; a second player shadows the carrier | E0.3: evaluate with kick dimensions denoised; E2 factor: per-dimension floor (kick −3) or state-dependent σ |
| H3a | **Possession-blind progress shaping** pays for boot-and-chase | Φ_progress = −5·d(ball, goal)/diag, shared by the team, regardless of who has the ball. The mean distance of our closest player to the ball is 10.7 m (`ball_dist` 0.165), so long boots are frequent | Many long kicks with possession lost; both field players sprint after them | E2 factor: possession-gated, annealed shaping |
| H3b | **Short credit horizon**: off-ball runs pay off 2–5 s later | GAE γλ = 0.995·0.95, half-life 12 steps = 1.2 s. The critic must bridge the rest, and our critics are memoryless MLPs | Off-ball players drift toward where the advantage signal is dense, i.e. the ball | E2 factor λ ∈ {0.95, 0.98} (half-life 1.2 s → 2.7 s) |
| H3c | **No per-agent credit**: each player's advantage is the team TD error | Rewards are identical across a team, so V(o_i, i) ≈ V(s) and each player's advantage is the team's. That gradient is unbiased but noisy for actions whose effect is delayed and shared | Off-ball behaviour stays noisy and unstructured even when on-ball skill improves | E4: MA-POCA counterfactual baseline |
| H4 | **The physics makes an escort optimal** | Restitution 0.1 lets teammates body-block. Walls (restitution 0.7) make the boundary an ally. No stamina. 180° turn ≈ 1.7 s. Time-normalised space per player is (65·42/6)/4.33² ≈ 24 s², against ≈ 7 s² in real 11v11 (105·68/20 at 7 m/s): dribbling into open space is easy | A swarm bot beats a structured bot | E0.2: bot tournament under variants (no RL) |
| H5 | **Population monoculture**: everyone in the pool swarms | The PFSP pool is self-generated, and exploiters start from the main | Main beats swarmers but loses to structured bots and exploiters | S2 exploitability; E2 with a formation bot in training (training-visible copy) |
| H6 | **Shared parameters** stop specialisation | Fu et al. 2022 (sharing fails on multi-modal joint optima); Christianos et al. 2021 | Per-slot heatmaps almost identical (low F8) | E2 factor: per-slot parameters |

**Theory note on individual vs team reward.** The original env paid each player for its *own* ball contacts, and that bug produced swarms in the single-agent work. Individual rewards for on-ball events cause ball hogging. Purely team rewards cause free riding and a weak signal for off-ball play. Neither gives structure. What gives structure is credit for **off-ball contribution**, obtained in one of two ways:
- counterfactually: the critic judges whether my movement raised team value (COMA / MA-POCA / difference rewards);
- through priors or environments in which off-ball positioning is *necessary* (stamina, reliable passing, smaller time-space).

Explicit coordination shaping has a **negative** result at DeepMind. Liu et al. 2022 added `vel-ball-to-teammate-after-kick` and `territory` rewards; Elo was "generally worse", and behaviour statistics were mostly unchanged apart from 30% less ball-to-goal velocity. So we treat such shaping as a style knob with a measured strength cost, not as the main lever.

## 3. MARL formulations, compared for this setting

| Formulation | What it changes relative to ours | Predicted effect on coordination | Cost on our trainer | Verdict |
|---|---|---|---|---|
| **Shared params + one-hot ID** (current; MAPPO practice) | — | Can represent roles, but gradients from all slots interfere. One slot's "go to ball" generalises to the others | — | baseline |
| **Per-slot params** (IPPO-style separate actors; team critic kept) | Each slot has its own weights (a `MultiLinear` einsum over the existing (…, n, D) layout) | Easier specialisation, keeper/defender/attacker by slot. Sample efficiency per network drops by n. In self-play both sides share the slot networks | ~40 lines, same FLOPs | **E2 factor** |
| **Partial sharing** (shared trunk + per-slot heads; SePS; Kaleidoscope learnable masks) | Interpolates between the two | Specialisation at small sample cost | small | follow-up if per-slot helps |
| **HAPPO/HATRPO** (sequential, heterogeneous updates) | Agents update one at a time against the already-updated teammates | Avoids "both players learn to chase simultaneously". HARL reports bigger gains as roles diversify. A2PO found HAPPO agents in GRF "pass without considering teammates" | moderate (n sequential minibatch passes) | after JRPO |
| **JRPO** (TiZero) | Clips the *product* of teammates' policy ratios (joint ratio) instead of each player's | A joint trust region: the team's joint behaviour cannot jump in correlated ways | ~10 lines: sum the log-ratios over n in the (T, K, 2, Eb, n) buffer | **E2 factor** |
| **True centralised V(s)** (MAPPO "joint state") | Our critic already sees the full state, and team rewards are identical | ≈ none. It only denoises the per-player value estimates | trivial | not a lever; do not spend runs on it |
| **Counterfactual per-agent baseline**: COMA; **MA-POCA** attention critic | Advantage_i = return − b(s, a₋ᵢ): the critic conditions on teammates' actions and masks player i's | Gives an off-ball action credit when the critic believes it changed team value: the missing signal for positioning and runs. Depends on the critic learning the "value of space", which Liu et al. 2022 saw emerge (pass-value correlation 0.2–0.4) | moderate: the entity critic gets action tokens | **E4, main credit experiment** |
| **Difference rewards via re-simulation** (Wolpert & Tumer "wonderful life utility") | D_i = G(z) − G(z with player i replaced by a default action) | Exact, low-variance credit for the shaping channels | Unique to us: the env runs ~40× faster than the learner (1.7M vs 40k steps/s), so 1-step branches that replace each player's action by a null action cost n extra env steps per step and no network passes | E4 arm (shaping channels only) |
| **Team spirit** (OpenAI Five) | r_i = (1−τ)·r_i^ind + τ·r̄, τ annealed to 1 | Only useful with *football-aligned* individual terms (role zone, receiving, OBSO), never ball proximity | trivial once channels exist | with E5 role rewards |
| **Autoregressive / sequence** (MAT; Fu et al. 2022) | Player k conditions on the actions of players < k | Resolves multi-modal joint choices ("who presses?") directly | larger: changes decentralised execution | only if DOL stays low after E2–E4 |
| **Roles**: ROMA/RODE emergence; **role tokens** | A per-player latent or role id, chosen per kickoff, or re-matched to a formation template each second (Hungarian) | Gives "position" an identity independent of slot, which is close to football | small (the role id replaces the slot id in the existing embedding) | E5 |
| **Communication** (CommNet, TarMAC) | Message channel | Redundant under full observability | — | only with partial observability (P4) |
| **Value decomposition** (VDN, QMIX; continuous variant FACMAC) | Factored team Q | Built for cooperative, mostly discrete settings. Fu et al. 2022 show it fails on multi-modal optima, and the zero-sum self-play setting adds nothing | — | **not applicable**; skip |
| **Mean-field** (Yang et al. 2018) | Teammates replaced by their mean action | Erases exactly the structure (who stands where) that we want. Entity attention already scales to 11 | — | critic-side at 11v11 at most |
| **Hierarchy / options** (quadruped soccer 2025; humanoids) | High-level choice of {move to, pass to j, dribble, shoot} executed by `gameai` controllers | Passing becomes one decision, so credit gets easy. The quadruped work reports 98.3% vs 37.5% for end-to-end. It loses end-to-end continuous control | moderate | separate track (P3b) with a stated trade-off |

**Populations.** We already have PFSP, main and league exploiters, and bots. Two cheap additions follow the mechanisms that produced coordination elsewhere:
- **PBT over reward weights and per-channel discounts**, with fitness = Elo vs the panel (Liu et al. 2019; Jaderberg et al. 2019). It reuses the League's multi-learner blocks.
- An **FXP counter-population**, i.e. exploiters trained against the main's past versions, as the principled form of the league.

## 4. What the literature did to get football-like play (verified)

| Work | Mechanisms that produced coordination | Behaviour evidence | Lesson for us |
|---|---|---|---|
| [Liu et al. 2019, *Emergent Coordination Through Competition*](https://arxiv.org/abs/1902.07151) (2v2 MuJoCo) | PBT evolving shaping weights **and per-channel discounts**; only 2 shaping terms (vel-to-ball, vel-ball-to-goal); recurrent critic; decentralised agents | Random → ball chasing → cooperation. Vel-to-ball weight evolved *down*; the discount on goals evolved *up*, while shaping channels became myopic. Counterfactual policy divergence analysis. Tens of billions of steps (goal difference 0 vs the evaluator at 22B steps) | Shaping should fade, and goals need a long horizon: separate γ per channel |
| [Liu et al. 2022, *From Motor Control to Team Play* (Sci. Robotics)](https://arxiv.org/abs/2105.12196) | Skills first (mocap imitation → drills → team play); KL to drill priors; PBT; 2 myopic shaping terms; 8·10¹⁰ steps | **Phase transition at 1.5·10⁹ steps.** DOL > 0.85; 40% of passes > 10 m; receiver OBSO and pass-value correlation rise *without being rewarded*. Explicit coordination shaping (pass-to-teammate, territory) was **worse**. Egocentric vision available but unused; the authors suspect full state "discourages … hanging back" | Budget and skills matter more than coordination shaping; measure OBSO and DOL |
| [Haarnoja et al. 2024 (Sci. Robotics)](https://arxiv.org/abs/2304.13653); [Tirumala et al. 2024](https://arxiv.org/abs/2405.02425) | Skill teachers → KL-regularised distillation → self-play against uniform snapshots; egocentric-vision variant | Agile 1v1 play; distillation beats composing skills | KL to skill priors is an effective bootstrap |
| [TiZero (AAMAS 2023)](https://arxiv.org/abs/2302.07515) (GRF 11v11) | LSTM; **JRPO** (joint-ratio clip); global-state value; 10-level curriculum (opponent strength, start positions); Challenge & Generalise self-play; small shaping (hold 1e−4/step, pass 0.05, grouping −0.001); γ = 0.999; 45 days, 800 CPUs + 2 A100 | 19.2 passes/game, 73% completion, 1.30 assists, against 11.5 / 66% / 0.20 for the built-in hard AI | Long γ, curriculum, a joint trust region; shaping at ≤ 5% of a goal |
| [TiKick](https://arxiv.org/abs/2110.04507); [FXP/GFXP](https://arxiv.org/abs/2310.03354); [GRF_MARL](https://arxiv.org/abs/2305.09458); [A2PO](https://arxiv.org/abs/2302.06205) | Offline RL from replays; counter-population against past mains (> 94% vs SOTA); IPPO/MAPPO/HAPPO/MAT benchmarks at 3·10⁸ steps with parameter sharing | HAPPO agents in GRF pass without regard to teammates (A2PO) | Population quality matters; heterogeneous-agent PPO is no free lunch |
| [MARLadona 2024/25](https://arxiv.org/abs/2409.20326) (closest to our compute) | Isaac Gym, **one RTX 2060**; permutation-invariant encoder over the **3 nearest** agents; dense shaping **removed at 75% win rate**; field-size curriculum; opponents: self-play buffer, heuristic bot, HELIOS | Team play after ~4 h. Beats HELIOS 66.8% of games. Keeping the dense rewards gave 12W/5D/83L against the default policy. Clustering appears at larger team sizes | Remove the shaping; local observations; size curricula |
| [Quadruped team soccer 2025](https://arxiv.org/abs/2505.13834) | Hierarchical skills + MAPPO + fictitious self-play; GRU; partial observability | Passing, decoys and blocking emerge with no coordination reward | Options make passing learnable |
| RoboCup 2D: [HELIOS Delaunay formation](https://rd.springer.com/chapter/10.1007/978-3-540-68847-1_38) (Akiyama & Noda 2008); SPAR (Stone & Veloso); Keepaway (Stone, Sutton & Kuhlmann 2005); HFO (Hausknecht et al. 2016) | Home position = a piecewise-linear map from the ball position (Delaunay interpolation over hand-placed samples); attraction–repulsion positioning; possession drills | Decades of structured play | Basis for the structured reference bot, a formation prior, and keepaway/rondo drills |
| Sports analytics: pitch control (Spearman 2017; Fernández & Bornn 2018), OBSO (Spearman 2018), EPV (Fernández et al. 2021), [VAEP](https://arxiv.org/abs/1802.07127), [TacticAI](https://arxiv.org/abs/2310.10553), [Game Plan](https://arxiv.org/abs/2011.09192) | Value-of-space models | Validated on real tracking data | Metrics (F6) and, at most, annealed possession-value potentials |
| Human-likeness: [piKL](https://arxiv.org/abs/2112.07544) (KL to a human-imitation policy); [AMP](https://arxiv.org/abs/2104.02180) (adversarial style reward); [IRL football agents 2025](https://www.scitepress.org/Papers/2025/133229/133229.pdf); [generative imitation from tracking](https://arxiv.org/abs/2303.13323) | Strength under a style anchor | piKL keeps both strength and human-likeness in games | Style anchoring to a structured prior or to real data (P4, *spec.*) |

**Common thread.**
- None of the systems that produced coordinated play relied on coordination rewards.
- They combined (a) competitive pressure from a diverse population, (b) skills or priors that make ball control reliable, (c) shaping that fades or is evolved, and (d) budgets above 10⁹ steps.
- Most also used memory and long horizons, and several used local or partial observations.
- We already have (a) partially. We lack (b) (the σ floor), (c) (constant shaping) and (d).

## 5. Environment and reward design for football structure

**Physics today (3v3).** Pitch 65×42 m, goals 10 m. Top speed 4.33 m/s forward, 2.17 m/s sideways/back. 180° turn ≈ 1.7 s. A full kick gives 24.8 m/s and rolls ≈ 60 m (exponential friction, 0.41 s⁻¹). Walls everywhere except the goal mouths. The candidate changes below are ordered by our prior that they make structure pay. Each is a flag in a `rules` dict of `BatchedMatch`, off by default so the reference env stays identical (`tests/test_batched.py`). Each flag gets a test.

| Change | Mechanism | Expected effect | Risk |
|---|---|---|---|
| **Stamina** (speed cap × (0.6 + 0.4·s); drain ∝ speed above 60%; recovery when slow; s in obs) | Chasing every ball is costly, so division of labour becomes necessary; real players sprint only a small fraction of the time | ↑ DOL, ↑ off-ball holding positions | Agents learn to idle; tune drain |
| **Touchlines + restarts** instead of walls (ball out → opponent restart at the line; non-restarting players pushed ≥ 5 m away for 1 s; goal kicks and corners automated as in GRF) | Removes wall rebounds as a free teammate; imprecise dribbling at the edge is punished; width becomes valuable but risky | ↑ possession structure, ↓ boot-and-chase | More rules code; a restart exploit |
| **Faster turning** (angular acceleration 3π: 180° in ≈ 1 s) | Receive-and-turn becomes feasible, so passing to feet pays | ↑ completion, ↑ passes per possession | Changes all bots' tuning |
| **Smaller time-space** (pitch scale ×0.8, or 4v4 on the 3v3 pitch) | 24 s² per player → ~15 s²: open-field dribbling stops being free and passing gets necessary (the small-sided-game coaching principle) | ↑ passing, ↑ pressing | Fewer long passes |
| **Kick execution model**: env-side noise ∝ power and \|angle\|; *policy* kick-σ floor lowered or made state-dependent | Precise short passes, imprecise hard or sideways kicks (realistic). Removes the artificial lottery (H2) | ↑ completion; escort no longer needed | Exploration collapse on the kick dimensions |
| **Impeding rule** *(spec.)* (non-ball contact by the possessing team's off-ball player against an opponent → free kick) | Removes body-blocking escorts | ↓ escort | Rule complexity; tested first as a diagnostic (teammate pass-through) |
| **Offside** (5v5+) | Shapes defensive lines and timed runs | Lines and runs | Needs restarts; skip at 3v3, as many small-sided games do |
| **Partial observability** (vision cone 180–220°, full awareness within 3 m, last-seen memory features or a GRU) | Forces scanning and body orientation; makes communication and anticipation meaningful (Liu et al. 2022 footnote) | Hanging back, scanning, real decentralisation | Large learning cost; P4 |
| **Decision at 5 Hz** (action repeat 2) | Halves the credit horizon in steps | Helps H3b | Coarser control |

**Rewards.** We keep the goal ±10 team-shared. Every other term is potential-based in difference form, annealed, and reported as a separate channel (B, C, P), so that per-channel critics, per-channel γ and PBT become possible.

1. **Possession-value potential** replaces possession-blind progress:
   - Φ = σ_poss · v(ball zone), where σ_poss = ±1 by the last toucher's team and v is an xG-like zone value.
   - Turnovers automatically cost potential, and boots that lose the ball pay nothing.
   - Anneal to 0 by 3·10⁸ steps, or remove at a win-rate threshold (MARLadona).
2. **GRF checkpoint rewards** (paid once per possession per zone) as the cheap alternative to item 1.
3. **Pass rewards with anti-farming**, used only as a *style arm*:
   - pay only for completed passes that progress ≥ 0.1 L or break a line;
   - once per possession, capped at 0.05 of a goal (TiZero scale), annealed.
   - Liu et al. 2022 predicts ≤ neutral strength, so we measure the Pareto front of strength (S1) against football-likeness (F4/F6).
4. **Off-ball availability or pitch-control potential** *(style arm, annealed)*: territory shaping also scored worse at DeepMind, so the same Pareto protocol applies. Never evaluate F6 on a run that is shaped with pitch control; use F4/F8/F10 instead.
5. **Per-channel discounts** (Liu et al. 2019): goals at γ = 0.997–0.999, shaping at γ ≈ 0.95. Implemented as a multi-head critic.
6. **Drills mixed into 10–20% of blocks** (`set_state` already exists):
   - keepaway/rondo 3v2 (reward: possession time);
   - 2v1 finishing, counter-attack, defend a lead.
   - GRF academy scenarios, TiZero's curriculum and Keepaway all target exactly the receive-pass-space skills that H2 says are missing.

## 6. Staged, falsifiable programme

**Budget model.** Measured training throughput: 3v3 MLP 36–49k steps/s, entity 19k, 5v5 15k. That puts 1.3·10⁸ steps at ≈ 1 h (MLP) and 1·10⁹ at ≈ 7 h. A "GPU-day" is ≈ 3.5·10⁹ MLP steps. The env alone runs at 1.7M steps/s, so the learner is the bottleneck. A throughput pass (2 PPO epochs instead of 4, bf16 MLP, a captured inference graph) is an engineering item with a target of ≥ 80k steps/s. It doubles every budget below.

### P0: zero or near-zero training compute (do first)
- **E0.1 Metric panel.** Implement F1–F8 and the CPD/probe tasks in `marl/metrics.py`, called from `marl/suite.py`. Compute them for all published checkpoints and bots.
  - Output: the first quantitative description of the swarm, plus reference values from the bots.
- **E0.2 "Does structure pay?"** Write two scripted reference teams:
  - `formation_team`: HELIOS-style ball → home-position map, passing to the teammate with the highest pitch-control-weighted progress;
  - `escort_team`: two players chase and shield.
  - Round-robin them with the existing bots (256 games per pair, Elo with CIs) under each physics variant of §5.
  - **H4 is supported** if escort ≥ formation by ≥ 50 Elo under the default physics.
  - **Decision:** carry forward the variants in which formation beats escort by ≥ 100 Elo. If no variant does, an env change is a prerequisite for "football-like", and reward tricks will not be enough.
- **E0.3 Noise probe.** Evaluate `g3_pfsp_s{0,1,2}` and `g3_league_s0` with kick-dimension noise at {0.2, 0.1, 0} and movement noise unchanged.
  - **H2 is supported** if completion rises by ≥ 15 points or the score changes by ≥ 0.1. The policy was trained under noise, so this only bounds the effect from below.

### P1: is it budget or structure? (E1 ≈ 1 GPU-day; E2 ≈ 3.5 GPU-days)
- **E1 Long run.** `--pfsp hard --p-self 0.5`, default rewards, 3 seeds × 1·10⁹ steps, snapshots every 2·10⁷, F-panel every 5·10⁷.
  - **H1 holds** if DOL rises by ≥ 0.2 from its minimum and spread doubles by 1·10⁹ in ≥ 2/3 seeds.
  - If yes: throughput and long runs become the main lever, and every later experiment uses ≥ 5·10⁸ steps.
  - If DOL is flat after 5·10⁸: stop early, because budget is not the lever.
- **E2 Screening factorial** (in parallel with E1 if GPU time allows). 2^(5−1) resolution V: 16 cells × 3 seeds × 2.6·10⁸ steps ≈ 48 runs ≈ 4 GPU-days. If needed, halve to 8 cells (2^(5−2), resolution III: main effects are then aliased with 2-way interactions). Factors (− / +):
  - A: kick-σ floor −1.6 / −3 (movement floor unchanged);
  - B: GAE λ 0.95 / 0.98;
  - C: shaping constant progress / possession-gated, annealed to 0 by 2·10⁸;
  - D: PPO / JRPO;
  - E: shared + ID / per-slot parameters.
  - Responses: DOL, spread, completion, passes per possession, Elo vs panel, score vs `scripted_l2`.
  - Analysis: a linear model with a seed random effect, main effects and 2-way interactions with CIs.
  - **Decision:** adopt every factor with a significant positive effect on F (at α = 0.05) and no significant Elo loss (> 50 Elo). Expected ordering (our prior): A ≈ C > B > D > E.

### P2: make structure pay (~3 GPU-days)
- **E3 Env variants.** The variants that passed E0.2 (expected: stamina, touchlines, 4v4-on-3v3-pitch), each with the E2-best learner, 3 seeds × 5·10⁸ steps.
  - Bots and panel are re-measured under each variant. Elo is only compared within a variant; F metrics are compared across variants.
  - **Success:** DOL ≥ 0.8, completion ≥ 70%, area ratio in/out of possession > 1.2, and score vs the formation bot ≥ 0.5.
- **E3b Drills.** Add a keepaway/rondo + 2v1 mix (15% of blocks) to the best E3 configuration.
  - Prediction: completion +10 points and earlier DOL transition. Falsified if neither moves.

### P3: per-agent credit and roles (~3 GPU-days)
- **E4 Credit assignment.** Three arms, 3 seeds × 5·10⁸ steps, on the best P2 configuration:
  - (i) team advantage (control);
  - (ii) **MA-POCA baseline**: the entity critic gets teammates' action tokens, and b_i masks player i's token;
  - (iii) **difference rewards** for the shaping channels via 1-step null-action re-simulation.
  - Responses: F6 (OBSO, runs into space), F1, Elo, and CPD from teammates.
  - **H3c holds** if (ii) or (iii) raises receiver OBSO and teammate CPD by ≥ 25% at equal Elo.
- **E5 Roles.** A role token (formation slot matched by Hungarian assignment to a HELIOS template every 1 s) replaces the slot ID, optionally with τ-blended role-zone reward annealed to 0. Compare against per-slot parameters (from E2).
  - Response: F8 and role stability; Elo must not drop by > 50.
- **E5b Hierarchy track** *(optional)*. An options action space ({move to target, pass to j, dribble, shoot}) built on `gameai` controllers. Run it as a separate leaderboard entry: it answers "how much of the gap is low-level control?"

### P4: style anchoring, scale, realism (later; partly *spec.*)
- **E6 Structured prior.**
  - Behaviour-clone `formation_team` (we already distil in the other direction in `gameai/distill.py`).
  - Fine-tune with a decaying KL to the clone, as in piKL and TiKick.
  - Sweep the KL weight to trace the strength–style Pareto front.
- **E7 Real-data style reward** *(spec.)*. An AMP-style discriminator on scale-free local-configuration features from Metrica/SkillCorner/PFF tracking (via `kloppy`), as a small annealed reward. Evaluate with F9/F10, never with the discriminator itself.
- **E8 Scale.** 4v4 → 5v5 → 7v7 with the entity net and grown checkpoints; partial observability with a GRU; PBT (8 learners) over reward weights and per-channel γ with Elo fitness.

### Engineering plan (minimal, modular; new behaviour off by default)
- **`env/batched.py`**
  - a `rules` dict: `stamina`, `touchlines`, `turn_scale`, `pitch_scale`, `kick_noise`, `teammate_collide`;
  - reward channels returned as (B, C, P) in addition to the sum;
  - possession-gated progress potential and checkpoint rewards;
  - pass events with length and progress;
  - `branch(mask)` for 1-step counterfactual steps;
  - one test per rule, plus a parity test with all rules off.
- **`marl/nets.py`**
  - `MultiLinear` for `--params shared|slot|trunk`;
  - a role-id embedding (generalises `index`);
  - per-dimension minimum log σ, or a state-dependent σ head;
  - critic with action tokens and the MA-POCA mask;
  - multi-head (per-channel) value.
- **`marl/train.py`**
  - `--lam` (exists as `--gae-lambda`), `--jrpo`, `--credit team|poca|diff`;
  - `--channel-gammas`;
  - drill blocks via `set_state`;
  - `--pbt` mutating reward weights between League learners.
  - The buffer already has the (T, K, 2, Eb, n) team layout that JRPO and POCA need.
- **`gameai/batched_bots.py`**: `formation_team`, `escort_team`, `press_team`. Add `formation` and `press` under new names to `HELD_OUT`, and keep training-visible copies with different knobs.
- **New: `marl/metrics.py`** (F-panel, CPD, probe tasks) and **`marl/best_response.py`** (S2 exploitability: a frozen target, a fresh exploiter, a fixed budget).

## 7. Risks and open questions
- **Strength and style may trade off in our physics.** If E0.2 shows that escort beats formation under every variant, "football-like" is an env-design problem, and we should say so rather than buy style with rewards.
- **Goodhart.** Any metric used in the reward is removed from that run's evaluation, and F10 human ratings remain the final arbiter.
- **Seed variance** (±0.15) swamps the effects we care about. Factorial designs, low-variance responses and 5-seed headlines are not optional. The scripted ladder is near saturation, so champions and exploitability must carry the strength claims.
- **Comparability with real football.** 3v3 with walls is not 11v11. We compare scale-free local statistics, and 4v4 with youth small-sided-game data, and avoid absolute numbers from 11v11.
- **H1 may be expensive.** If the transition needs about 10¹⁰ steps, we are throughput-bound, and the 80k steps/s engineering item becomes critical.
- **Counterfactual credit depends on critic quality.** MA-POCA only helps once the critic represents space. Pass-value correlation (E0.1) tells us whether it does.
- **Partial observability** may stall learning for a long time. Introduce it with a curriculum (a wide cone that narrows).
- **Open questions:**
  - Is our keeper a slot or an emergent role?
  - Should the full-game ablation (first goal vs restarts) be repeated with the F-panel?
  - What exactly do the opponents in the pool look like (the F-panel of the pool)?

## 8. With 10× compute
- PBT populations of 16 with evolved reward weights and per-channel discounts (Liu et al. 2019), in runs of 5·10⁹–10¹⁰ steps, which is past DeepMind's transition point.
- An FXP counter-population and a NeuPL single-network population.
- 7v7 and 11v11 with entity networks, offside, touchlines and stamina; partial observability with recurrent policies and learned communication.
- A human-rating study (F10) at scale.
- piKL/AMP anchoring to real tracking data across all three open datasets.
- Systematic exploitability via strong best responses for every headline agent.

## References (beyond [football_marl.md](football_marl.md))
- Liu et al., *From Motor Control to Team Play in Simulated Humanoid Football*, Sci. Robotics 2022. [arXiv:2105.12196](https://arxiv.org/abs/2105.12196)
- Liu et al., *Emergent Coordination Through Competition*, ICLR 2019. [arXiv:1902.07151](https://arxiv.org/abs/1902.07151)
- Lin et al., *TiZero*, AAMAS 2023. [arXiv:2302.07515](https://arxiv.org/abs/2302.07515)
- Haarnoja et al., Sci. Robotics 2024. [arXiv:2304.13653](https://arxiv.org/abs/2304.13653). Tirumala et al., *Learning Robot Soccer from Egocentric Vision*, 2024. [arXiv:2405.02425](https://arxiv.org/abs/2405.02425)
- MARLadona, 2024/25. [arXiv:2409.20326](https://arxiv.org/abs/2409.20326). *Toward Real-World Cooperative and Competitive Soccer with Quadrupedal Robot Teams*, CoRL 2025. [arXiv:2505.13834](https://arxiv.org/abs/2505.13834)
- Xu et al., FXP. [arXiv:2310.03354](https://arxiv.org/abs/2310.03354). Wang et al., A2PO (*Order Matters*), ICLR 2023. [arXiv:2302.06205](https://arxiv.org/abs/2302.06205). Song et al., GRF MARL study. [arXiv:2305.09458](https://arxiv.org/abs/2305.09458)
- Fu et al., *Revisiting Some Common Practices in Cooperative MARL*, ICML 2022. [arXiv:2206.07505](https://arxiv.org/abs/2206.07505)
- Christianos et al., *Scaling MARL with Selective Parameter Sharing*, ICML 2021. [arXiv:2102.07475](https://arxiv.org/abs/2102.07475). Li et al., *Kaleidoscope*, NeurIPS 2024. [arXiv:2410.08540](https://arxiv.org/abs/2410.08540)
- Zhong et al., *Heterogeneous-Agent RL* (HAPPO/HATRPO), JMLR 2024. [arXiv:2304.09870](https://arxiv.org/abs/2304.09870)
- Foerster et al., COMA, AAAI 2018. [arXiv:1705.08926](https://arxiv.org/abs/1705.08926). Cohen et al., MA-POCA. [arXiv:2111.05992](https://arxiv.org/abs/2111.05992). Wolpert & Tumer, *Optimal payoff functions for members of collectives*, 2002 (difference rewards)
- Wang et al., ROMA, ICML 2020. [arXiv:2003.08039](https://arxiv.org/abs/2003.08039). Wang et al., RODE, ICLR 2021. [arXiv:2010.01523](https://arxiv.org/abs/2010.01523)
- Peng et al., FACMAC, NeurIPS 2021. [arXiv:2003.06709](https://arxiv.org/abs/2003.06709). Yang et al., Mean-Field MARL, ICML 2018. [arXiv:1802.05438](https://arxiv.org/abs/1802.05438). Das et al., TarMAC, ICML 2019. [arXiv:1810.11187](https://arxiv.org/abs/1810.11187)
- Jaderberg et al., *Human-level performance in first-person multiplayer games* (CTF, PBT with evolved internal rewards), Science 2019. [arXiv:1807.01281](https://arxiv.org/abs/1807.01281)
- Akiyama & Noda, *Multi-agent Positioning Mechanism in the Dynamic Environment* (Delaunay formations), RoboCup 2007, LNCS 2008. [Springer](https://rd.springer.com/chapter/10.1007/978-3-540-68847-1_38). Stone, Sutton & Kuhlmann, *RL for RoboCup-Soccer Keepaway*, Adaptive Behavior 2005. Hausknecht et al., *Half Field Offense*, 2016
- Frencken et al., *Oscillations of centroid position and surface area of soccer teams in small-sided games*, EJSS 2011. Folgado et al., *Length, width and centroid distance as measures of teams tactical performance in youth football*, EJSS 2014. [record](https://research.hanze.nl/en/publications/length-width-and-centroid-distance-as-measures-of-teams-tactical-/). Bialkowski et al., *Identifying team style in soccer using formations learned from spatiotemporal tracking data*, ICDM Workshops 2014
- Spearman, *Beyond Expected Goals* (OBSO), MIT SSAC 2018. Fernández & Bornn, *Wide Open Spaces*, MIT SSAC 2018. Decroos et al., VAEP, KDD 2019. [arXiv:1802.07127](https://arxiv.org/abs/1802.07127). Wang et al., TacticAI, Nat. Commun. 2024. [arXiv:2310.10553](https://arxiv.org/abs/2310.10553). Tuyls et al., *Game Plan*, JAIR 2021. [arXiv:2011.09192](https://arxiv.org/abs/2011.09192)
- Jacob et al., piKL, ICML 2022. [arXiv:2112.07544](https://arxiv.org/abs/2112.07544). Peng et al., AMP, SIGGRAPH 2021. [arXiv:2104.02180](https://arxiv.org/abs/2104.02180). [IRL football agents](https://www.scitepress.org/Papers/2025/133229/133229.pdf), 2025. [Generative multi-agent imitation from tracking](https://arxiv.org/abs/2303.13323), 2023
- Agarwal et al., *Deep RL at the Edge of the Statistical Precipice* (rliable), NeurIPS 2021. [arXiv:2108.13264](https://arxiv.org/abs/2108.13264)
- Open tracking data: [Metrica sample data](https://github.com/metrica-sports/sample-data), [SkillCorner open data](https://skillcorner.github.io/opendata/), [PFF FC WC2022](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data)

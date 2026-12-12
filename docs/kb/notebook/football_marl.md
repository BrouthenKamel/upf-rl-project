# Next phase: brainstorm

Status (league phase done): M0 and most of M1/M2 are implemented and measured; results were in a preliminary report (not kept; see [journey](../journey.md) stages 1–3). Follow-ups: [behaviour analysis](behaviour_analysis.md) (why the teams swarm, measured) and [research plan](research_plan.md) (next phase: football-like play, per-agent credit, rules).

| Milestone | Outcome |
|---|---|
| **M0: tooling** | Done. Batched torch env exact to 1e-6 vs the reference (CUDA graph, 1.7M steps/s 3v3); GPU league trainer at 180k steps/s (35–55k with 3 runs); held-out suite (scripted L1–L3, random, behaviour metrics); GPU Elo tournament; seed summaries. |
| **M1: beat the bot in 3v3** | Met per seed with the shaping fix: PFSP 0.66±0.07 over 3 seeds, held-out L2 0.67/0.72/0.77 (512 games each). Before the fix, all configurations were 0.48–0.65 vs L2 at 130M steps and PFSP 0.55±0.16 (one seed 0.34). Seed spread ±0.15 exceeds every configuration difference (uniform pool 0.48±0.12). |
| **M2: one policy, any size** | Partly. Entity net trained on 3v3 plays 1v1–5v5 zero-shot (0.87/0.46/0.47/0.52/0.40 vs L2); not yet ≥0.5 at 5v5. 5v5 self-play no longer degrades a transferred policy (grown MLP 0.34 → 0.63). |
| **M3: skills and structure** | Distillation done (depth-20 tree keeps 77% of the score vs scripted, loses 0.06 head-to-head). Skill library not started. Teams swarm: see the behaviour analysis. |
| **M4: stretch** | Not started; superseded by the research plan. |

Main lessons: samples on the evaluation format closed most of the gap; the learned "football" is kick-and-rush in a blob, which the rules reward; a goal-restart shaping bug paid both teams +2.2 per goal (fixed).

## Where we were (before the league phase)

- 3v3 and 5v5 self-play (shared-parameter PPO, player IDs, pool of past snapshots) learns to beat a random team, pass and spread out.
- It plateaus **below a simple scripted team**:
  - Best score vs the scripted team: 0.23 (win + ½ draw).
  - 3v3 Elo flattens after ~6M steps, while the scripted team stays 250+ Elo points higher.
- 5v5 from scratch barely learns. The best 5v5 team is a 3v3 policy grown to 5v5 with no 5v5 training, and 5v5 self-play made it weaker.
- Budget so far: one seed per configuration, 1–4.6 h per run on a laptop, 3–4k env steps/s.

The question for the next phase: **why does self-play stop improving against opponents it has not seen, and what closes the gap?**

## What others did

| Project | Setting | What worked | Takeaway for us |
|---|---|---|---|
| **Google Research Football** (Kurach et al., 2020) | 3D engine, 11v11 and small "academy" scenarios, built-in AI at several difficulties | Academy scenarios as a curriculum. "Checkpoint" shaping reward (paid once per zone toward goal). Built-in bots as fixed benchmarks | A **graded benchmark** of scripted opponents and a **scenario curriculum** are what make progress measurable |
| **TiKick** (Huang et al., 2021) | GRF 11v11 | Offline RL on a large replay dataset of league-trained single-agent experts produces a multi-agent controller that speeds up later MARL training | Learning from a decent existing policy is a strong bootstrap. Our scripted team can play that role |
| **TiZero** (Lin et al., AAMAS 2023) | GRF 11v11 from scratch, no demonstrations | Centralised value with decentralised execution; adaptive curriculum (easy → hard scenarios); self-play with a managed, diverse pool of strong opponents | Our recipe plus **curriculum** and **pool management**, scaled up. The pool is managed, not uniform |
| **Fictitious Cross-Play, FXP** (Xu et al., AAMAS 2023; JMLR 2025 as GFXP) | GRF 11v11 | Main self-play policy plus a **counter-population** of best responses to its past versions; main also trains against the counters. Reports >94% win rate against prior state-of-the-art models | Plain self-play can miss the global equilibrium in team games. Exploiters fix that, and match our "overfits to its own pool" symptom |
| **GRF_MARL** (Song et al., 2024) | GRF benchmark and toolkit | IPPO/MAPPO/HAPPO/MAT, PSRO and league training, released 11v11 policies; one 11v11 run quoted at 12 h on 128 CPUs + 2 A100s | Shows the **compute scale** of the state of the art; a reference config to mirror |
| **MuJoCo football**: Liu et al. (ICLR 2019); NeuPL (Liu et al., ICLR 2022) | 2v2 continuous-control players | Decentralised agents, population-based training that also evolves shaping weights; NeuPL keeps the whole population in **one conditional network** | Closest to our setting (continuous physics, small teams). PBT over reward weights replaces our hand tuning |
| **Humanoid football** (Liu et al., Science Robotics 2022) | 2v2 physically simulated humanoids | Staged: motor control → skills (dribble, shoot) by imitation + RL → team play by multi-agent RL + PBT | Learn **skills first**, then team play on top of them |
| **Bipedal robot soccer** (Haarnoja et al., Science Robotics 2024) | Real 1v1 robots, sim-to-real | Separate skill policies distilled into one agent, then self-play | Skill distillation followed by self-play works in a continuous, physical 1v1 game |
| **Unity ML-Agents SoccerTwos**: MA-POCA (Cohen et al., 2021) | 2v2 Unity soccer | Centralised critic with **attention over a variable number of agents**; ghost-trainer self-play (snapshot window, ratio vs latest, Elo) | Essentially our current setup; attention makes team size a variable |
| **AlphaStar** (Vinyals et al., 2019), **OpenAI Five** (Berner et al., 2019) | StarCraft II, Dota 2 | League with main agents, main exploiters and league exploiters, plus prioritised fictitious self-play (PFSP). OpenAI Five: 80% current / 20% past opponents and a "team spirit" weight blending individual and team reward | Population design is the main lever at scale. Team-spirit annealing is a cheap credit-assignment idea |
| **JaxMARL** (Rutherford et al., 2023) | MARL environments rewritten in JAX | Training ~14× faster than existing pipelines, and up to 12,500× when many runs are vectorised | **Throughput** is the cheapest big win; our env is pure Python/numpy per game |

## Why we might be stuck (hypotheses to test)

1. **Population collapse and non-transitivity.**
   - The pool is uniform over recent snapshots that all play alike.
   - The policy gets better at beating them (Elo rises), not at football in general.
   - FXP and AlphaStar both add exploiters for exactly this.
2. **Too few samples.** 50M steps is small for team play from scratch; state-of-the-art systems use orders of magnitude more. We are CPU-bound at ~4k steps/s.
3. **Train/test mismatch.**
   - Training episodes end at the first goal (40 s), with 50% random spawns.
   - Evaluation uses 60 s games with kickoff restarts.
   - The policy never trains on the "after a goal, play on" situation.
4. **Shaping dominates the goal signal.**
   - Ball progress and proximity are dense, while goals are rare (~1 per game).
   - Policies may optimise pushing the ball forward rather than scoring.
5. **Architecture.**
   - The flat MLP reads players in a fixed order, so it is not permutation-invariant.
   - It cannot change team size without surgery (our zero-weight growth).
   - It may not represent "my nearest free teammate" cleanly.
6. **Skills and coordination are learned jointly.** Dribbling, passing and shooting must emerge together with positioning. DeepMind's humanoid work learns skills first.
7. **5v5 specifically.**
   - A bigger pitch makes goals rarer, and the spacing term did not prevent clustering.
   - From scratch, credit assignment over 5 players with a shared reward is hard.

## Ideas, grouped

### A. Infrastructure (do first: everything else depends on it)
- **Batched environment.**
  - Rewrite the engine so all games step as arrays (numpy first, then torch or JAX on GPU).
  - Target ≥50k steps/s for 3v3 on the laptop.
  - Keep the PettingZoo env as the reference, and add a test that the two engines produce identical trajectories.
- **Seeds and budgets.** 3 seeds per configuration at equal steps, as the default for every claim.
- **Run registry.** One config file per experiment, and evaluation runs automatically at the end of training.

### B. Evaluation suite (fixed, versioned, held out)
- **Scripted team in difficulty levels.** Vary speed, reaction delay, shoot range, passing on/off and keeper on/off. This gives a GRF-style ladder.
- **Two sets of opponents.**
  - A **training-visible** set: bots that may appear in the league.
  - A disjoint **held-out** set: other bot styles plus frozen "champion" policies from past runs, never trained against.
- **Report** win/draw/loss and goal difference with confidence intervals, plus Elo or TrueSkill over all evaluated agents.
- **Optional:** α-Rank or Nash averaging, to rank agents fairly when strengths are non-transitive.
- **Behaviour metrics:**
  - passes and pass length;
  - possession;
  - team spread or convex-hull area;
  - distance covered;
  - shot count and accuracy.
  - These make "it clumps" a number, not an impression.

### C. Opponents and population
- **PFSP.** Sample pool opponents by how often they beat us (AlphaStar), not uniformly.
- **League.**
  - A main agent.
  - Main exploiters, which train only against the current main.
  - League exploiters, which train against the whole league.
  - Exploiters reset periodically.
- **FXP-style counter-population** as the principled version of the league.
- **Scripted bots in the training mix** (e.g. 10–20% of games), using only the training-visible set.
- **NeuPL:** one network conditioned on a population index, so the population costs one model.

### D. Curriculum
- **Scenarios**, GRF-academy style: 1v0 finishing, 2v1 attack, counter-attack, defend a lead, kickoff restarts.
- **Team-size curriculum** 1v1 → 2v2 → 3v3 → 5v5, reusing `marl/transfer.py`, or replaced by the size-agnostic encoder in E.
- **TiZero-style adaptive scheduling:** move to harder scenarios or opponents when the win rate passes a threshold.

### E. Architecture
- **Entity encoder.**
  - Self-attention or deep sets over players and the ball, permutation-invariant within each team.
  - One policy for any team size, like MA-POCA.
  - Removes the transfer surgery.
- **Critic options:** a centralised critic over the joint state (true MAPPO) vs the current per-player critic; try MA-POCA-style attention.
- **Roles:** role or formation conditioning (a latent or one-hot role chosen per kickoff) as an alternative to player IDs.
- **Coordination:** Multi-Agent Transformer (sequential action decoding) if coordination stays the bottleneck.

### F. Reward and horizon
- **Full games.** Train on full games with kickoff restarts (no termination at a goal), longer horizons and γ 0.995–0.997, matching evaluation.
- **Shaping:**
  - Anneal shaping to zero over training.
  - Or switch to GRF-style one-time checkpoint rewards, which cannot be farmed.
- **Team spirit** (OpenAI Five): per-player reward = (1 − τ)·individual + τ·team mean, with τ annealed from 0.3 to 1.
- **PBT over reward weights and learning rate** (Liu et al., 2019) instead of hand-picking weights such as spacing 0.25.

### G. Skills, imitation, hierarchy
- **Skill library** as single-agent tasks, like `keeper` and `defender`: dribble to a point, pass to a moving teammate, shoot under pressure, intercept, press.
  - Train these with SAC, which was by far the most sample-efficient learner on our single-agent tasks.
- **Hierarchy:** a high-level team policy picks skills or targets, low-level skill policies execute them. Alternatively, distil the skills into one policy with a KL prior, as in the humanoid and robot-soccer papers.
- **TiKick-style bootstrap:** learn from replays of the scripted team (behaviour cloning or offline RL), then RL fine-tune with a decaying KL to the clone.

### H. Learners
- **Off-policy MARL** (shared SAC with self-play). The replay buffer goes stale as opponents change; mitigate with short buffers and opponent IDs in the observation. Worth one experiment given SAC's single-agent advantage.
- **Variants:** HAPPO or other trust-region variants if shared PPO shows instability; one run diverged (now clamped).

### I. gameai and distillation
- **Distil learned teams into behaviour trees or decision trees** (VIPER-style imitation with verification).
  - Gives interpretable policies.
  - Produces new opponent styles for the league and the held-out set.
- **Reverse direction:** behaviour trees as action priors or as an option set for the high-level policy (G).

### J. Environment extensions (later)
- **Partial observability:** a vision cone and limited range per player, which makes communication and positioning matter.
- **More game state:** stamina, throw-ins and corners instead of walls, offside. 11v11 only once throughput allows.
- **Physical player control:** an optional articulated or torque-controlled player as a bridge to the MuJoCo/robotics line.

## Proposed milestones

| Milestone | Content | Exit criterion |
|---|---|---|
| **M0: tooling** | Batched env (A), evaluation suite and metrics (B), 3-seed runner | ≥50k steps/s in 3v3; same-seed trajectories match the reference env; evaluation report generated automatically |
| **M1: beat the bot in 3v3** | Full-game training (F), PFSP + exploiters (C), scenario curriculum (D) | Score > 0.5 against the **held-out** scripted ladder (level 2) over 3 seeds |
| **M2: one policy, any size** | Entity encoder (E), 1v1 → 5v5 curriculum | One network ≥ 0.5 against the scripted team in both 3v3 and 5v5; 5v5 self-play no longer degrades |
| **M3: skills and structure** | Skill library + hierarchy or KL prior (G), behaviour-tree distillation (I) | Pass completion and shot accuracy up vs M2 at equal steps; distilled tree keeps ≥ 80% of the network's Elo |
| **M4: stretch** | Partial observability, 11v11, PBT over rewards (J, F) | Defined after M2 |

**First ablation grid for M1** (3 seeds each, equal steps):
- pool vs PFSP vs PFSP + exploiters;
- first-goal episodes vs full games;
- shaping constant vs annealed.

## Open questions
- Is the scripted team beatable by *any* policy in our physics, e.g. a better hand-written team? This sets the ceiling, so check it first.
- How much of the gap is sample count? One cheap test: a 10× longer run once the batched env exists, before changing algorithms.
- Do we want human-like play (imitation, style) or only strength? This decides between G/I and C.
- Compute: is a cluster or a GPU box available, or do we stay laptop-scale? This decides whether JAX on GPU is worth the rewrite cost.

## References

Football environments and agents:
- Kurach et al., *Google Research Football: A Novel Reinforcement Learning Environment*, AAAI 2020. [arXiv:1907.11180](https://arxiv.org/abs/1907.11180)
- Huang et al., *TiKick: Towards Playing Multi-agent Football Full Games from Single-agent Demonstrations*, 2021. [arXiv:2110.04507](https://arxiv.org/abs/2110.04507)
- Lin et al., *TiZero: Mastering Multi-Agent Football with Curriculum Learning and Self-Play*, AAMAS 2023. [arXiv:2302.07515](https://arxiv.org/abs/2302.07515)
- Xu et al., *Fictitious Cross-Play: Learning Global Nash Equilibrium in Mixed Cooperative-Competitive Games*, AAMAS 2023. [arXiv:2310.03354](https://arxiv.org/abs/2310.03354). Extended as GFXP, [JMLR 2025](https://jmlr.org/papers/v26/24-1503.html)
- Song et al., *An Empirical Study on Google Research Football Multi-agent Scenarios*, Machine Intelligence Research 2024. [arXiv:2305.09458](https://arxiv.org/abs/2305.09458). Toolkit: [GRF_MARL](https://github.com/jidiai/GRF_MARL). Survey: [arXiv:2309.12951](https://arxiv.org/abs/2309.12951)
- Liu et al., *Emergent Coordination Through Competition*, ICLR 2019. [arXiv:1902.07151](https://arxiv.org/abs/1902.07151)
- Liu et al., *NeuPL: Neural Population Learning*, ICLR 2022. [arXiv:2202.07415](https://arxiv.org/abs/2202.07415)
- Liu et al., *From Motor Control to Team Play in Simulated Humanoid Football*, Science Robotics 2022. [arXiv:2105.12196](https://arxiv.org/abs/2105.12196)
- Haarnoja et al., *Learning Agile Soccer Skills for a Bipedal Robot with Deep RL*, Science Robotics 2024. [arXiv:2304.13653](https://arxiv.org/abs/2304.13653)
- Cohen et al., *On the Use and Misuse of Absorbing States in Multi-agent RL* (MA-POCA), 2021. [arXiv:2111.05992](https://arxiv.org/abs/2111.05992). Unity ML-Agents self-play: [blog](https://unity.com/blog/engine-platform/training-intelligent-adversaries-using-self-play-with-ml-agents), [SoccerTwos course](https://huggingface.co/learn/deep-rl-course/unit7/self-play)

Self-play and populations:
- Vinyals et al., *Grandmaster level in StarCraft II using multi-agent RL* (AlphaStar league, PFSP), Nature 2019.
- Berner et al., *Dota 2 with Large Scale Deep RL* (OpenAI Five), 2019. [arXiv:1912.06680](https://arxiv.org/abs/1912.06680)
- Lanctot et al., *A Unified Game-Theoretic Approach to Multiagent RL* (PSRO), NeurIPS 2017. [arXiv:1711.00832](https://arxiv.org/abs/1711.00832)
- Czarnecki et al., *Real World Games Look Like Spinning Tops* (non-transitivity), NeurIPS 2020. [arXiv:2004.09468](https://arxiv.org/abs/2004.09468)
- Omidshafiei et al., *α-Rank: Multi-Agent Evaluation by Evolution*, Scientific Reports 2019. [arXiv:1903.01373](https://arxiv.org/abs/1903.01373)
- Zhang et al., *A Survey on Self-play Methods in Reinforcement Learning*, 2024. [arXiv:2408.01072](https://arxiv.org/abs/2408.01072)

Multi-agent learners and tooling:
- Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (MAPPO), NeurIPS 2022. [arXiv:2103.01955](https://arxiv.org/abs/2103.01955)
- Kuba et al., *Trust Region Policy Optimisation in Multi-Agent RL* (HAPPO), ICLR 2022. [arXiv:2109.11251](https://arxiv.org/abs/2109.11251)
- Wen et al., *Multi-Agent Reinforcement Learning is a Sequence Modeling Problem* (MAT), NeurIPS 2022. [arXiv:2205.14953](https://arxiv.org/abs/2205.14953)
- Rutherford et al., *JaxMARL: Multi-Agent RL Environments and Algorithms in JAX*, 2023. [arXiv:2311.10090](https://arxiv.org/abs/2311.10090)
- Bastani et al., *Verifiable Reinforcement Learning via Policy Extraction* (VIPER, tree distillation), NeurIPS 2018. [arXiv:1805.08328](https://arxiv.org/abs/1805.08328)

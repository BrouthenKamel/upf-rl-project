# Evaluation

**Score** is P(win) + ½ P(draw), from the first team's side. Games alternate sides.

## Protocol
- **Play the mode** (`--deterministic`). A sampled policy redraws its choice every 0.1 s and scores about 0.1 lower against pro_possession.
- **Play long games.** 4v4 football is low-scoring: in 1–3 minute games most matches are draws, and every score sits near 0.5. Use 5-minute games for ladders and 10-minute games for final claims.
- **Play enough games.** With 128 games, the standard error of a score is at most 0.045. The gap between two seeds of the same recipe is the real noise floor.
- **Use the final rules.** Evaluate under `real6`, whatever rules a checkpoint was trained under (`--rules real6`).

## Tools
All tools run batched games on the GPU through `marl.gpu_eval.play_games`:

| Command | What it does |
|---|---|
| `python -m marl.eval.bots --rules real6 --deterministic --game-time 600 --games 128 --out t.csv name=ckpt ...` | each checkpoint against the four pro teams (and itself), with behaviour metrics |
| `python -m marl.eval.crossplay --rules real6 --deterministic --game-time 300 --games 256 --out x.csv a=ckpt b=ckpt ...` | round robin and Bradley–Terry Elo |
| `python -m marl.eval.tournament --runs runs/marl/<run> --every 4` | Elo ladder over a run's snapshots, with bots and random as anchors (sampled play) |
| `python -m marl.eval.suite --ckpt ckpt` | quick suite against the pros and random with football metrics |
| `python -m marl.eval.scoring --team ckpt --bot pro_possession --rules real6` | how possessions end (tackled, shot, pass lost); lone-shooter conversion by distance |
| `python -m marl.eval.setpieces --a ckpt --b pro_possession --rules real6` | share of goals after own set pieces against its base rate |
| `python -m marl.eval.funnel ...` | attack funnel: possessions → final third → box → shots → goals |
| `python -m marl.eval.drills ...` | scripted reference teams on the drills |
| `python -m marl.eval.summarize ...` | mean of the last evaluations across seeds |

## Pitfalls we hit
- **Short games:** 3-minute games ranked every team within 0.45–0.65.
- **Training-time scores:** training-game scores against the league stay near 0.5 in every run, by construction (PFSP picks opponents the learner does not beat yet).
- **Rule loopholes:** a learner exploits rule loopholes before it learns football. Watch videos and count where goals come from (`marl.eval.setpieces`, `marl.eval.funnel`).
- **Warm starts:** a warm start that resets the return normaliser or the optimiser handicaps the fine-tune by about 0.15. `--init` restores the full state.

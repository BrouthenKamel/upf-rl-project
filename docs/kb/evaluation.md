# Evaluation

**Score** is P(win) + ½ P(draw), from the first team's side. Games alternate sides. Comparisons between many teams are
reported as a football **league**: every pair plays the same number of games, a win is worth 3 points and a draw 1,
and goal difference breaks ties.

## Protocol
- **Play the mode** (`--deterministic`). A sampled policy redraws its choice every 0.1 s and scores up to 0.07 lower against the possession team.
- **Play long games.** 4v4 football is low-scoring: in 1–3 minute games most matches are draws, and every score sits near 0.5. Use 5-minute games for screens and 10-minute games for final claims.
- **Play enough games.** With 128 games, the standard error of a score is at most 0.045. The gap between two seeds of the same recipe is the real noise floor.
- **Use the standard rules.** The evaluation tools play under them by default, whatever rules a checkpoint was trained under.

## During training
Every `--eval-every` updates (default 80, about 21M steps) the trainer plays `--eval-games` deterministic games of
`--eval-game-time` (300 s) against each scripted team in `--eval-opponents` (all four) and against a fixed learned
reference (`--eval-reference`, the 100M macro-action team of the ablations). It logs `eval/<opponent>_score` and the
behaviour metrics, saves `model.pt`, and keeps the checkpoint with the best mean score against the scripted teams as
`best.pt`. These curves are the learning curves of the paper.

## Tools
All tools run batched games through `marl.play.play_games` (GPU by default, `--device cpu` works). A team is
`label=<checkpoint.pt | possession | direct | counter | press | random>`.

| Command | What it does |
|---|---|
| `python -m marl.eval.tournament --ckpts a.pt b.pt --scripted possession direct counter press --deterministic --game-time 600 --out league.csv` | a league: every pair plays, writing the matches and `league_table.csv` (P W D L GF GA GD Pts) |
| `python -m marl.eval.tournament --runs runs/marl/<run> --every 4` | the same over a run's saved snapshots, to follow its progress |
| `python -m marl.eval.bots --deterministic --game-time 600 --games 128 --out t.csv name=ckpt ...` | each checkpoint against the four scripted teams (and itself), with behaviour metrics |
| `python -m marl.eval.crossplay --deterministic --game-time 300 --games 256 --out x.csv a=ckpt b=ckpt ...` | head to head between checkpoints |
| `python -m marl.eval.scoring --team ckpt --opponent possession` | how possessions end (tackled, shot, pass lost) and lone-shooter conversion by distance |
| `python -m marl.eval.setpieces --a ckpt --b possession` | share of goals after own set pieces against its base rate |

## Pitfalls we hit
- **Short games:** 3-minute games ranked every team within 0.45–0.65.
- **Training shorter games than you evaluate:** a team trained only on one-minute games held its level in one-minute games
  while it declined in five-minute games (journey, stage 16). Train on the game you will be judged on.
- **Training-time scores:** training-game scores against the league stay near 0.5 in every run, by construction (PFSP picks opponents the learner does not beat yet).
- **Rule loopholes:** a learner exploits rule loopholes before it learns football. Watch videos (`env.simulation --highlights`) and count where goals come from (`marl.eval.setpieces`).
- **Warm starts:** a warm start that resets the return normaliser or the optimiser handicaps the fine-tune by about 0.15. `--init` restores the full state.

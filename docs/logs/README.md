# Published runs

The trained teams of the paper: for each, `model.pt` (the final checkpoint), `config.json` (the training flags, in
`marl.train`'s names) and `progress.csv` (every logged metric by step: `step,tag,value`). Every `model.pt` is loaded
and played by `tests/test_checkpoints.py`.

| Path | Team |
|---|---|
| [teams/motor_500m/](teams/motor_500m/) | Motor control, 500M steps from scratch with the long-training recipe (games of 1–5 minutes, a league sampled over the whole run) |
| [teams/macro_500m/](teams/macro_500m/) | Macro-actions, 500M steps from scratch with the same recipe plus an entropy bonus on the choice of action |
| [teams/first_recipe/](teams/first_recipe/) | The two 500M-step runs trained before that recipe, on 1-minute games; the macro-action one weakened in full-length games as it trained, which the paper diagnoses ([journey](../kb/journey.md)) |
| [teams/staged/](teams/staged/) | Macro-actions, 2.15B steps in five fine-tuning stages under earlier rules |
| [ablations/no_drills/](ablations/no_drills/) | The recommended macro-action recipe at 100M steps (the default flags of `marl.train`) |
| [ablations/full/](ablations/full/), [full_seed2/](ablations/full_seed2/) | The same recipe with drills (as it was before the ablations), two seeds |
| `ablations/{motor_actions, no_geometry, no_mirror, no_scripted_opponents, goals_only}/` | The full recipe with one component changed or removed, 100M steps each |
| [evals/](evals/) | Final evaluations of the single-agent PPO, SAC and DDPG learners |

The 500M-step runs were trained in legs of about 45 minutes, each resumed with its full state (optimizer and league); their `progress.csv` joins all legs and `config.json` is the last
leg's. The league games and learning curves behind the paper are in [docs/paper/data/](../paper/data/).
Earlier runs are described in the [journey](../kb/journey.md) and the [lab notebook](../kb/notebook/README.md) and are
not published.

Plot a curve with, for example:
```python
import pandas as pd
p = pd.read_csv("docs/logs/teams/motor_500m/progress.csv")
p[p.tag == "eval/possession_score"].plot(x="step", y="value")
```

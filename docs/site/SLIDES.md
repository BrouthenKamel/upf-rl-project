# Slides: how every slide was made (reviewer guide)

This file documents the slides website `docs/site/index.html` slide by slide: what each slide shows, where every visual and number comes from, and how to regenerate or change it. It is written for a reviewer (human or LLM) who will check and adjust the slides. Read the **Rules** section before editing.

## 1. Overview

- One self-contained HTML file, `docs/site/index.html`: CSS in `<style>`, slides as `<section class="slide">`, the engine as one `<script>` at the end. No build step and no external dependencies; fonts are bundled in `docs/site/fonts/`.
- 1280×720 stage, scaled to the window by `fit()`. **Part A (single-agent RL, Diego) is about 6 minutes** (speaker-note budgets add up to 360 s; the clock counts Part B only); **Part B (multi-agent self-play) is 5 minutes** (300 s).
- Published by GitHub Pages from `main:/docs` at `https://brouthenkamel.github.io/upf-rl-project/site/`.
- Open locally: `docs/site/index.html` in Chrome, Firefox or Edge; keep the repo layout (clips load from `../media/`, goal frames from `../paper/figs/goals/`).

### Keys
→ / space: next clip of a clip sequence, else next slide · ← previous · P / K pause or resume active clip · O contents · N speaker notes with a 5:00 clock, cumulative pace target and next-slide preview (R restarts it) · F fullscreen · ? shortcuts help · Esc closes overlays. Every slide has a deep link `index.html#<id>`.

### Engine (the `<script>` block)
- `go(i)`: subtle directional slide transition, plays the slide's clips, updates the progress line, counter, contents and notes.
- **Reveal:** for each content slide, the `h2` and each direct child of `.body` (or each `.card` inside `.cards`) get class `reveal` and a staggered `transition-delay` (0.08 s + 0.16 s per block). Don't add `reveal` by hand. Card bars (`--bar-delay`) and `.count` animations sync to their parent block's delay.
- **Slide number:** `.pno` added bottom-left automatically.
- **Count-up:** any element with class `count` animates from 0 to its number (decimals and unit kept, e.g. `3.5 cm`) when its slide appears, cancelling any prior frame loop on rapid navigation. Respects `prefers-reduced-motion`.
- **Clip sequences** (`.seq > .stack > .step[data-label]`): one clip at a time; → steps through the clips before leaving the slide; a playlist of pills is generated from `data-label`, and optional `data-note` renders a compact single-line stat under the playlist.
- **Clips** (`.vid > video`): click or press P / K to pause or resume, a progress line at the bottom, ⤢ opens a lightbox.
- **Notes:** `<aside class="notes" data-sec="N">` is shown with N (target seconds; 0 = optional, "section" on dividers, "backup" on backup slides), cumulative Part B target pace, amber/red overtime warnings at 4:30 / 5:00, and a next-slide preview.
- **Contents:** grouped by `data-part` and `data-section`, entries show slide number, `data-title`, and time/optional/backup badge.

## 2. Design system (current state)

| Element | Rule |
|---|---|
| Background | white `#ffffff`; cover and section-divider slides are dark (`#0d1a12`) under a game clip at 50 % opacity and a left-to-right scrim |
| Text | ink `#1a1a1a`, secondary `#34383d` (slide phrases in `#1a1a1a` / `#26292d` for projector legibility), hairlines `#e5e5e0`, panels `#f6f6f3`, accent green `#1d6b3a` |
| Data colours (same in plots and clips) | motor control orange `#f47230`, macro-actions blue `#257de0`, worse result red `#d7263d`, better result green `#1d6b3a` |
| Title highlight | `<em>` in an `h2` = lime highlighter stroke (`rgba(200,245,96,.8)`); `<em class="o">` / `<em class="bl">` = orange / blue words instead |
| Fonts | Source Serif 4 Semibold (titles, 40 px; covers 68–76 px), Inter (text 20–22 px, numbers with tabular figures, key numbers 64 px), JetBrains Mono (slide number, small uppercase tags, action names), STIX Math (MathML) |
| Clips | rounded 12 px, soft shadow, lime progress line |
| Layout | padding 44/72/40 px; `.body` centres its content vertically (`justify-content: safe center`) |

Building blocks (CSS classes): `img.fig` (plot), `.vid` (clip), `.seq` (clip sequence), `.kpi` (key number: `b.count` + optional `i` arrow + `span` label; `.kpi.col-v` stacks vertically beside a visual), `p.line` (one short line), `.eq-row` / `.eq-grid` + `.eq-tag` (labeled MathML formulas), `.math-defs` (aligned potential definitions), `.sym-grid` / `.sym` (aligned multi-column symbol legends), `.ltab` (visual bar-driven league standings beside the heatmap), `.cite` (bottom-right slide footnote citations), `.refs` (2-column References list), `.toks > .tok` (action names), `.opt` (a labelled group), `.tags > span` (checked pills), `ul.points` (conclusions), `.cards > .card` (ablation grid: `.row > span + .track(i band, b bar) + em value`, `.verdict.need|harm|none`), `table.top` / `table.defs` (booktabs tables, backup slides only). Colour helpers: `.o .bl .r .g .dim`.

## 3. Rules (agreed with the author; keep them)

1. **One message per slide:** a takeaway title (a full sentence stating the conclusion, ≤ 2 lines), one visual, at most one key number or one short line. Everything else goes in the speaker notes. Part B content slides stay ≤ 25 visible words (exceptions: the ablation cards, the visual league standings `b-final`, the conclusions, and terse formula labels / `.sym-grid` symbol definitions on Method slides).
2. White background (a dark theme was tried and rejected as unreadable). Don't add boxes, labels, captions or decorative cues.
3. Plain, conventional wording; nothing that sounds AI-written; **no em dashes** in Part B text.
4. Videos are rendered only with the game's own pygame renderer (`FootballEnv(render_mode="rgb_array")`, as in `env/simulation.py`), never matplotlib. Save under `docs/media/<topic>/` and list them in `docs/media/README.md`.
5. Plots use the shared style `docs/site/style.py` (bundled fonts, palette). Plot sizing: figure width in inches = display width in px / 100.
6. Numbers on slides must match the data files (section 6). Don't invent or round differently from the source.
7. Speaker-note budgets (`data-sec`) must still add up to 300 s for Part B.

## 4. Pipeline: how visuals are produced

| Output | Command | Source |
|---|---|---|
| `figs/fig_learning.svg`, `fig_long_training.svg`, `fig_head_to_head.svg`, `fig_ablations.svg` | `python docs/paper/figures.py --slides` | the paper's plot functions, data in `docs/paper/data/*.csv`; `--slides` switches to `style.mpl(sizes=False)`, larger fonts (`FS = 1.15`), slide-consistent palettes (red–green head-to-head with `*` scripted markers, green fixed-recipe curves, 260M reference line), and SVG output to `docs/site/figs/` |
| `figs/fig_diagnostics.svg` | `python docs/site/figures.py` | `docs/logs/teams/{motor,macro}*/progress.csv` (the published 500M runs) |
| clips and the custom figures below | `CUDA_VISIBLE_DEVICES="" VIZ_CACHE=<dir> python docs/site/viz.py [job ...]` | games recorded on CPU with the env from the checkpoints in `docs/logs/{ablations,teams}/*/model.pt` (and two snapshots of `runs/marl/hmotor500_*`, local only); recordings cached in `VIZ_CACHE` |
| all of the above | `bash docs/site/build.sh` (`--no-games` skips `viz.py`) | |
| `../paper/figs/goals/motor_{1..4}.png` | `python docs/paper/figures.py` (`goal_frames`) | four frames cut with ffmpeg from `docs/media/league/motor_500m_vs_possession_goals.mp4` at 10, 14, 16.5, 17.4 s |
| other clips (`game/`, `scripted/`, `history/`) | `python -m env.simulation --out docs/media/<topic>/x.mp4 [--highlights N --events goal,save,tackle,set_piece]` | made in earlier sessions; see `docs/media/README.md` |

`viz.py` jobs: `duels` (`docs/media/ablations/duel_*.mp4`), `progression` (`docs/media/progression/motor_{10m,250m,500m}.mp4`), `reels` (`docs/media/slides/*.mp4`), `heatmaps` (`figs/heat_style.svg`), `networks` (`figs/net_style.svg`), `reward` (`figs/reward_trace.svg`), `mirror` (`figs/mirror_test.svg`).
- **Duels:** two 100M runs, each in its own game against the possession team (32 recorded games each, 300 s). Each side is a 20 s excerpt chosen by event (`pick()`): a goal scored or conceded (ending 2 s after it, the 2 s before at half speed), or the longest spell defending in its own third without conceding ("holds"). Banners on top name each side (green = the recipe, grey = the variant).
- **Progression:** the motor-control run at 10M, 250M, 500M steps, 8 games each against possession; 15 s chosen per checkpoint (10M: a goal conceded; 250M: longest defensive spell; 500M: a goal scored).
- **Reels:** the first three goals of 4 recorded 5-min games (16 × 90 s for self-play), 8 s before and 1.5 s after each goal.
- Clip captions and banners are drawn in Inter by `Painter`/`banner()` in `viz.py`; the scoreboard is the renderer's own.

## 5. Slide by slide

Ids are the `<section id>`; "#" is the slide number shown on screen. "Notes" = what is in the speaker notes beyond the slide.

### Opening and Part A
| # | id | Title | Visual and source |
|---|---|---|---|
| 1 | `title` | Reinforcement Learning for 2D Football (cover) | hero clip `media/slides/motor_500m_vs_possession.mp4` |
| 2 | `a` | Single-agent RL (Part A cover) | hero `media/history/single_agent_compare.mp4` |
| 3 | `a-task` | One striker learns to score against a *scripted keeper and defender* | clip `media/history/single_agent_defender.mp4`; inline SVG of the 38 inputs; action tokens; reward equation and symbols | notes 40 s |
| 4 | `a-base` | SAC solves the keeper task; against a defender only a *warm start* works | `figs/a_base.svg` (first report: `docs/logs/evals/final_eval_*`, `defender_eval_*`) | notes 40 s |
| 5 | `a-sac` | The warm start reuses the keeper policy, with *7 new inputs set to zero* | SAC objective; inline SVG of the warm start | notes 25 s |
| 6 | `a-seeds` | With three seeds each, the warm start works *for every seed* | `figs/a_seeds.svg` (`docs/logs/evals/striker/{defender_seeds,eq_stage,eq_stage1m}_eval.csv`); kpi 24% → 74% | notes 35 s |
| 7 | `a-speed` | *Random speeds* fix a striker that loses to a defender that does not move | `figs/a_speed.svg` (`striker/speed_sweep.csv`, from `experiments/speed_sweep.py` on branch `experiment-single-agent-diego`); kpi 2% / 42% | notes 40 s |
| 8 | `a-selfplay` | In self-play, one learned defender *stops every striker* | `figs/a_selfplay.svg` (`striker/spm5_eval.csv`); kpi ≤ 6%, 9 m | notes 55 s |
| 9 | `a-noise` | *Noise* on what the striker sees of the defender breaks D2 | `figs/a_noise.svg` (`striker/noiseonly_eval.csv`); kpi 1% → 24% | notes 45 s |
| 10 | `a-before-after` | Against D2, the base striker *freezes*; the noisy one scores | clip `media/striker/before_after_d2.mp4` (`experiments/before_after_video.py` on branch `experiment-single-agent-diego`) | notes 35 s |
| 11 | `a-takeaways` | A high score is not robustness; *variety in training* is | `ul.points` | notes 30 s |
| 12 | `a-backup` | What did not break D2 (backup) | table (`striker/{d2,pool,wand,d2noise,noiseonly}_eval.csv`) | 0 |

Part A figures: `python experiments/plot_striker.py` (uses `style.py`). Part A runs and evaluations are on branch `experiment-single-agent-diego`, in `experiments/` (`defender_seeds.sh`, `defender_selfplay.sh`, `cross_eval.py`, …; the first report's SAC runs via `experiments/restore_sac_runs.sh`).

### Part B, Problem
| # | id | Title | Visual | Key number / line | Notes (s) |
|---|---|---|---|---|---|
| 13 | `b` | What to Do or *How to Move?* (cover) | hero `media/slides/motor_500m_vs_macro_500m.mp4` | | 5 |
| 14 | `b-question` | Should the policy choose *football actions* or *motor commands*? | left: two `.opt` groups with action names (macro: move, get ball, dribble, shoot, pass; motor: forward, lateral, turn, kick); right: clip sequence `slides/macro_500m_vs_possession.mp4`, `slides/motor_500m_vs_possession.mp4` (reels) | | 15 |
| 15 | `b-game` | Four-a-side football, *4096 matches at once* on one GPU | clip `media/scripted/possession_vs_press.mp4` | line: goalkeeper + 3 field players · tackles, saves, set pieces · physics at 10 Hz | 15 |
| 16 | `b-rules` | The rules include *saves, tackles and set pieces* | sequence `media/game/{saves,tackles,set_pieces}.mp4` | | 0 (optional) |

### Part B, Method
| # | id | Title | Visual | Key number / line | Notes (s) |
|---|---|---|---|---|---|
| 17 | `b-method` | 02 Method (divider) | hero `media/scripted/direct_vs_counter.mp4` | | 0 |
| 18 | `b-mdp` | One shared policy is trained in a *two-team Markov game* | inline SVG loop: shared policy π_θ(a_i given o_i) → 4 red players → match s_t → s_t+1, opponent from the league; MathML discounted objective J(θ) | | 20 |
| 19 | `b-obs` | Each player sees *86 features* and outputs motor commands or a macro-action | inline SVG bar of the 86 inputs (56 players, 17 ball and goals, 3 rules, 4 role, 6 geometry; 12 px per input); two tags: 5 continuous commands / 7 choices + a direction | | 0 |
| 20 | `b-reward` | *Potential-based shaping* adds dense feedback without changing the optimal policy | MathML labeled reward equation; inline SVG pitch beside exact MathML definitions of Φ_ball, Φ_space, Φ_gk, Φ_poss and decay w(n); telescoping policy-invariance identity | | 10 |
| 21 | `b-network` | Averaging with the mirrored policy makes it *exactly symmetric* | inline SVG: two mini-pitches (o top wing ↔ Mo flipped via M) → shared actor MLP g → un-flip S → ½ average → equivariant actor f(o) + invariant critic V(o); MathML equivariance/invariance + `.sym-grid` | | 10 |
| 22 | `b-ppo` | PPO trains one policy on the experience of *every player* | one-line underbrace-labeled MathML PPO loss L(θ) (clipped policy loss, value loss, entropy bonus) + ρ_t(θ) and GAE Â_t, δ_t; horizontal SVG cycle rollout → GAE → update θ → league | | 15 |
| 23 | `b-league` | Opponents: *half self-play*, a fifth scripted teams, the rest past versions | inline SVG: itself 50 %, 4 scripted teams 20 %, 16 past versions 30 % → learner; MathML prioritized sampling P(opp = j) and EMA score update | | 10 |
| 24 | `b-eval` | Teams are ranked in a *round-robin league* of ten-minute games | inline SVG complete graph of the 6 league teams; MathML league score (W + ½D)/N | line: 256 games per pair · win 3, draw 1, loss 0 | 0 |

The inline SVG diagrams are hand-written in the HTML. Colours: neutral fill `#f3f3f0`/stroke `#8a8f94`, orange `#fdeee6`/`#f47230`, blue `#e9f1fb`/`#257de0`, green `#e8f1ea`/`#1d6b3a`, red `#fbe9ec`/`#d7263d`, arrows `#6f757c`, secondary text `#34383d`. Texts without a `fill` attribute take the ink colour from CSS.

### Part B, Challenges (ablations: 100M steps each, one league)
| # | id | Title | Visual | Key number | Notes (s) |
|---|---|---|---|---|---|
| 25 | `b-challenges` | 03 Challenges (divider) | hero `media/progression/motor_10m.mp4` | | 0 |
| 26 | `b-ablations` | Each variant removes *one component*; all play in one league | `.cards`: one card per component, bars = league score with / without (scale 0 to 0.8, grey band 0.48–0.52 = the two seeds of the full recipe), verdict tag | per card (below) | 15 |
| 27 | `b-abl-mirror` | Without symmetry, the team concedes *twice as many goals* | duel `media/ablations/duel_mirror.mp4` (left holds, right concedes) | 0.52 → **0.34** | 20 |
| 28 | `b-abl-mirror-look` | The symmetric policy *mirrors its movements*; the other does not | `figs/mirror_test.svg` (viz `mirror`, open-field `t=410`: original vs flipped top-to-bottom with mirror axis and slim arrows) | 0.0 cm (with) / 2.4 m (without) | 0 |
| 29 | `b-abl-shaping` | With only the goal reward, the team concedes *3× as many goals* | `duel_shaping.mp4` | 0.52 → **0.27** | 20 |
| 30 | `b-abl-shaping-look` | The goal reward is non-zero at *one step in 3000* | `figs/reward_trace.svg` (viz `reward`: one 5-min game of the full recipe against possession) | | 0 |
| 31 | `b-abl-opponents` | Trained only against itself, the team concedes *67% more goals* | `duel_opponents.mp4` | 0.52 → **0.42** | 15 |
| 32 | `b-abl-drills` | Removing the training drills gave the *largest improvement* | `duel_drills.mp4` (left: without drills, scores; right: with drills, concedes) | 0.52 → **0.76** (with → without) | 20 |
| 33 | `b-abl-style` | Motor control: same strength at 100M steps, *more open games* | `duel_style.mp4` (both score) | 1.5 → 3.2 goals per game, both teams (macro → motor) | 10 |
| 34 | `b-long` | Longer training made the first policy worse; *three fixes* stopped the decline | `figs/fig_long_training.svg` (paper `fig_long_training`, `long_training_diagnosis.csv`) | tags: games of 1–5 min · entropy bonus · keep old versions | 20 |

Slide 17 cards (score with → without): mirror symmetry 0.52 → 0.34 (needed); reward shaping 0.52 → 0.27 (needed); scripted opponents 0.52 → 0.42 (needed); training drills 0.52 → 0.76 (harmful); geometry features 0.52 → 0.49 (no effect); action space macro 0.52, motor 0.53 (same strength at 100M). Bars are HTML; widths are `score / 0.8` in percent, written inline. In a card, the "without" bar is red if worse, green if better, grey if within noise. The paper figure `fig_ablations.svg` is no longer on a slide.

Title claims, derived from goals per game in `ablation_league_matches.csv`: full recipe 0.76 for / 0.69 against; no mirror 0.77 / 1.38 (×2 conceded); goals only 0.91 / 2.10 (×3); self-play only 0.83 / 1.15 (+67 %); no drills 1.51 / 0.43; motor 1.74 / 1.46.

### Part B, Results (500M steps each)
| # | id | Title | Visual | Key number | Notes (s) |
|---|---|---|---|---|---|
| 35 | `b-results` | 04 Results (divider) | hero `media/slides/motor_500m_vs_press.mp4` | | 0 |
| 36 | `b-routes` | *Macro-actions* learn faster; *motor control* overtakes at 260M steps | `figs/fig_learning.svg` (paper `fig_learning`, data `learning_curves_500m.csv`) | | 15 |
| 37 | `b-learn` | The team first learns to *defend*, then to *attack* | sequence `media/progression/motor_{10m,250m,500m}.mp4` | per-step line via `data-note` (0/6.6; 0/0.4, 2% poss.; 3.9/0.75, 35% poss.) | 10 |
| 38 | `b-scores` | The motor-control team scores by *escorting the ball carrier* into the goal | 4 frames `../paper/figs/goals/motor_{1..4}.png` | 4 goals from 2 shots (motor) / 0.5 goals from 7 shots (macro), per 5-min game | 15 |
| 39 | `b-styles` | *Motor control* moves as a group; *macro-actions* spread out and pass | `figs/heat_style.svg` (positions of the 3 field players) over `figs/net_style.svg` (node size = share of touches, line width = transfers), viz `heatmaps`/`networks`, 32 games each against possession | 2 vs 10 ball transfers per game | 0 |
| 40 | `b-final` | The motor-control team loses *3 of 1280* league games | left: `.ltab` visual league standings (Points bar / 3840, W/D/L stacked bar, GF/GA per-game bars from `final_league_table.csv`); right: `figs/fig_head_to_head.svg` (`final_league_matches.csv`) | 3811 pts · 0.98 vs macro-actions (6.3–1.5 / game) | 15 |
| 41 | `b-watch` | The final team *beats every opponent* in the league | sequence of the 6 reels `media/slides/motor_500m_vs_{macro_500m,possession,direct,counter,press,itself}.mp4` | (per game in notes) | 10 |

### Part B, Conclusions and backup
| # | id | Title | Content | Notes (s) |
|---|---|---|---|---|
| 42 | `b-takeaways` | Team play can be learned *from scratch on one GPU* | `ul.points`: motor control learns more slowly but builds a far stronger team; the training setup matters as much as the algorithm; limits | 15 |
| 43 | `b-hparams` | Hyperparameters | `table.top`, from the training defaults (`marl/train/`, documented in `docs/kb/training.md`) | backup |
| 44 | `b-defs` | Formulation | `table.defs` of the Markov game (N, S, O, A, P, r, γ, ρ0, T, objective) | backup |
| 45 | `b-table` | Final league table | `table.top` from `docs/paper/data/final_league_table.csv` | backup |
| 46 | `b-diagnostics` | Training stays stable over 500M steps | `figs/fig_diagnostics.svg` (`docs/site/figures.py`) | backup |
| 47 | `b-refs` | References | 2-column `.refs` list of all 19 cited papers matching slide `.cite` footnotes | references |

## 6. Where the numbers come from

| Numbers | Source |
|---|---|
| League scores 0.52, 0.48, 0.34, 0.27, 0.42, 0.76, 0.49, 0.53 and goals per game of the ablations | `docs/paper/data/ablation_league_matches.csv` (mean score against the rest of the ablation league; goals weighted by games), as in `fig_ablations` |
| 3 losses of 1280, 0.98, 6.3–1.5, the table | `docs/paper/data/final_league_{table,matches}.csv` |
| Learning curves, 120M / 260M / 0.57–0.59 / 0.96 | `docs/paper/data/learning_curves_500m.csv` |
| 0.62 → 0.51 (94M → 497M), 0.59 with the fixes | `docs/paper/data/long_training_diagnosis.csv` |
| 85 % of 1-min games are draws (notes) | `docs/paper/data/game_length.csv` |
| 4 goals / 2 shots vs 0.5 / 7 | the scoring evaluation (`python -m marl.eval.scoring`), as reported in the paper |
| 3.5–0.6 and 0.6–0.4 goals, 2 vs 10 transfers | printed by `viz.py heatmaps` / `networks` (32 recorded games each) |
| 0.0 cm / 2.4 m mirror deviation | printed by `viz.py mirror` on open-field frame `t=410` (0.000 m / 2.412 m) |
| Progression per-game stats | `viz.py progression` recordings (8 games per checkpoint) |
| 1 non-zero goal-reward step of 3000 | `viz.py reward` |
| Training time ~6 h / ~3.5 h (backup slide) | `docs/paper/main.tex` ("six hours ... and three and a half"), `README.md` (3.5 h), `docs/kb/results.md` ("about 6 h ..., 3.4 h", RTX 4070 laptop) |

## 7. How to check a change

Load `docs/site/index.html` in a headless Chromium (e.g. Playwright) at 1280×720 and verify, for every slide (`document.querySelectorAll('.slide')`, activate each with `location.hash = '#'+id`):
- all `video` elements reach `readyState >= 1`; no console errors;
- no element inside a slide extends below the slide's bottom, and nothing in `.body` starts above the `h2`'s bottom;
- each `.slide > h2` is at most 2 lines (`height ≤ 2 × 40 × 1.15 px`);
- `document.fonts.check('600 40px "Source Serif 4"')`, the same for `Inter`, `"JetBrains Mono"`, `"STIX Math"`;
- visible words per Part B content slide (text without `.notes`, `.pno`, `.cite`, `svg`, `math`, `.eq-tag`, `.sym-grid`) ≤ 25, except `b-ablations`, `b-final` and `b-takeaways`;
- the sum of `data-sec` = 300;
- no `—` in Part B.
Then screenshot each slide and look at it: label collisions, overflow, contrast.

## 8. History of the design (for context)
1. Green title bars, boxes and chips (PRs #5–#7): judged generic.
2. Distill-style redesign: serif takeaway titles, an eyebrow line, booktabs, ruled blocks: judged too wordy, too many cues, dull.
3. Dark pitch theme with one message per slide: conciseness kept, dark rejected as unreadable.
4. Current: white slides, one message per slide, lime highlighter, ablation overview as cards (PR #8, branch `slide/distill-design`).

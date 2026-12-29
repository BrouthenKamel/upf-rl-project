# Slides website

`index.html` holds the whole presentation: Part A (single-agent RL) and Part B (multi-agent self-play). It is one HTML file with no external dependencies (the fonts are bundled in `fonts/`), so it also works offline. The videos play in the browser.

## Open it
- **Locally:** open `docs/site/index.html` in Chrome, Firefox or Edge. Keep the repo layout: the page loads clips from `../media/` and goal frames from `../report/figs/goals/`.
- **Online:** in the GitHub repo, go to Settings → Pages, set the source to the branch, and pick the `/docs` folder. The slides are then served at `…/site/`.

## Present
| Key | Action |
|---|---|
| → / space / PageDown | next clip of a clip sequence, else next slide |
| ← / PageUp | previous clip, else previous slide |
| P / K | pause or resume the active clip |
| Home / End | first / last slide |
| F | fullscreen |
| O | contents, by part and section (with slide numbers and time badges) |
| N | speaker notes, with each slide's time budget, Part B clock (5:00), pace target and next-slide preview |
| R | restart the Part B clock |
| ? | keyboard shortcuts overlay |
| Esc | close lightbox, shortcuts, contents or notes |

- Every slide has its own link, such as `index.html#b-mdp`.
- The clips of the current slide play automatically and loop. Click a clip to pause or resume it; the lime line under it shows its progress.
- ⤢ on a clip enlarges it, with the browser's own controls.
- The control bar (contents, ‹ ›, slide number) sits at the bottom right; it hides after 2.5 s without mouse movement and comes back when the mouse moves.
- Part B's notes add up to 5 minutes; slides with a 0 s budget are optional, kept for questions.

## Design
- **One message per slide:** a title that states the conclusion, one visual (a clip, a plot or a diagram) and at most one key number or short line. Everything else goes in the speaker notes (N).
- **White slides:** text `#1a1a1a`, grey `#5f6368`, hairlines `#e5e5e0`, accent green `#1d6b3a`. A lime highlighter marks the key words of a title (`<em>` in the `h2`); `<em class="o">` and `<em class="bl">` colour them instead as motor control (orange `#f47230`) or macro-actions (blue `#257de0`); red `#d7263d` marks a worse result. The cover and section slides are dark, over a game clip.
- **Fonts** (`fonts/`, see its README): Source Serif 4 for titles, Inter for text and numbers, JetBrains Mono for small labels and action names, STIX Math for equations. The plots (`style.py`) and the captions on rendered clips use the same files.
- **Motion:** slides fade in; the title and each block of the body appear one after the other; key numbers (`.count`) count up.

## Add or edit slides
Each slide is one `<section class="slide">` block in `index.html`, in presentation order:

```html
<section class="slide" id="a-results" data-section="Results" data-title="Results: PPO against SAC" data-part="A">
  <h2>SAC saves <em>twice as many shots</em> as PPO</h2>
  <div class="body">
    <div class="vid" style="width:1000px"><video src="../media/…mp4" muted loop playsinline preload="metadata"></video><button class="zoom">⤢</button></div>
    <div class="kpi"><b class="count">0.41</b><i>→</i><b class="count g">0.83</b><span>save rate<br>PPO → SAC</span></div>
  </div>
  <aside class="notes" data-sec="20">What to say, then the details left out of the slide.</aside>
</section>
```

- **Part A slides** go in the `PART A` block; its plots come from `python experiments/plot_striker.py`.
- **Section:** `data-section` groups slides in the contents panel (O); `data-title` is the topic listed there. A section can open with a divider: `<section class="slide cover divider">` with a `hero` clip, `<div class="num">05</div>` and an `h1`.
- **Building blocks:** `img.fig` for plots, `.vid` for clips, `.kpi` for a key number (`b.count` with `.o`, `.bl`, `.r` or `.g` for colour; `i` for an arrow; `span` for the label; `.kpi.col-v` stacks them beside a visual), `p.line` for one short line, `.tags > span` for short checked items, `.toks > .tok` for action names, `ul.points` for the conclusions, `.cards > .card` for a grid of small comparisons (the ablation overview). Don't set font sizes inline.
- The slide number is added automatically.
- **Video:**

  ```html
  <div class="vid"><video src="../media/…mp4" muted loop playsinline preload="metadata"></video><button class="zoom">⤢</button></div>
  ```

  Render videos with `python -m env.simulation --out docs/media/<topic>/x.mp4` and list them in `docs/media/README.md`.
- **Several clips on one slide:** show them one at a time in a sequence. → steps through the clips before moving to the next slide, and a playlist bar under the clip lets you jump to any of them:

  ```html
  <div class="seq"><div class="stack">
    <div class="step" data-label="saves"><div class="vid" style="width:700px"><video src="../media/…mp4" muted loop playsinline preload="metadata"></video><button class="zoom">⤢</button></div></div>
    <div class="step" data-label="tackles">…</div>
  </div></div>
  ```
- **Speaker notes:** put `<aside class="notes" data-sec="20">…</aside>` inside a slide; N shows it.
- **Plots and custom visuals:** `bash docs/site/build.sh` rebuilds `figs/`:
  - the report's plots in the slides' style (`python docs/report/figures.py --slides`, SVG);
  - `figures.py`: training diagnostics from `docs/logs/teams/*/progress.csv`;
  - `viz.py` (CPU, a few minutes per team): games recorded with the game's renderer, then turned into the side-by-side challenge clips (`docs/media/ablations/duel_*.mp4`), the learning-progress clips (`docs/media/progression/motor_*.mp4`), the short goal reels (`docs/media/slides/`), heatmaps, pass networks, the reward trace and the mirror test. `bash docs/site/build.sh --no-games` skips it.

## Bundled Fonts (`docs/site/fonts/`)
Open fonts (SIL OFL 1.1) subsetted for offline slides, plots, and clip overlays:

| File | Font | Use |
|---|---|---|
| `Inter-*.otf` | Inter 4 | body text, plot labels, video captions |
| `SourceSerif4-Semibold.ttf` | Source Serif 4 | slide titles |
| `JetBrainsMono-*.ttf` | JetBrains Mono | small labels, action tokens |
| `STIXMath-Regular.otf` | STIX Math | equations (MathML) |

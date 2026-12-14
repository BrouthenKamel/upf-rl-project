# Slides website

`index.html` holds the whole presentation: Part A (single-agent RL) and Part B (multi-agent self-play). It is one HTML file with no external dependencies (the fonts are bundled in `fonts/`), so it also works offline. The videos play in the browser.

## Open it
- **Locally:** open `docs/site/index.html` in Chrome, Firefox or Edge. Keep the repo layout: the page loads clips from `../media/` and goal frames from `../paper/figs/goals/`.
- **Online:** in the GitHub repo, go to Settings → Pages, set the source to the branch, and pick the `/docs` folder. The slides are then served at `…/site/`.

## Present
| Key | Action |
|---|---|
| → / space / PageDown | next clip of a clip sequence, else next slide |
| ← / PageUp | previous clip, else previous slide |
| Home / End | first / last slide |
| F | fullscreen |
| O | contents, by part and section |
| N | speaker notes, with each slide's time budget and a Part B clock (5:00) |
| R | restart the Part B clock |
| Esc | close contents or an enlarged clip |

- Every slide has its own link, such as `index.html#b-mdp`.
- The clips of the current slide play automatically and loop. Click a clip to pause or resume it; the thin line under it shows its progress.
- ⤢ on a clip enlarges it, with the browser's own controls.
- The control bar (contents, ‹ ›, slide number) sits at the bottom right; it hides after 2.5 s without mouse movement and comes back when the mouse moves.
- Part B's notes add up to 5 minutes; slides with a 0 s budget are optional, kept for questions.

## Design
- **Fonts** (`fonts/`, see its README): Source Serif 4 for titles, Inter for text and numbers (tabular figures), JetBrains Mono for small uppercase labels and action tokens, STIX Math for equations. The plots (`style.py`) and the captions on rendered clips use the same files.
- **Colours:** ink `#1a1a1a`, grey `#5f6368`, hairlines `#e5e5e0`, panels `#f6f6f3`, accent green `#1d6b3a`. Data colours: motor control orange `#f47230`, macro-actions blue `#257de0`, red `#d7263d`.
- **Titles state the slide's conclusion** in one sentence of at most two lines ("Without symmetry, the team concedes twice as many goals"); the clip or plot below is the evidence. The topic goes in `data-title`.

## Add or edit slides
Each slide is one `<section class="slide">` block in `index.html`, in presentation order:

```html
<section class="slide" id="a-results" data-section="Results" data-title="Results: PPO against SAC" data-part="A">
  <h2>SAC saves more shots than PPO with half the samples</h2>
  <div class="body">
    <!-- content: .cols/.col for columns, img.fig, .vid > video, .ruled, .stats -->
  </div>
</section>
```

- **Part A slides** go in the `PART A` block. Replace the placeholder slide `a-todo`.
- **Header:** the line above the title is built from the attributes: section number and name, the topic (`data-title`) and the slide number. The contents panel (O) groups slides by part and section and lists their topics.
- **Text styles:** plain text is 19 px; `.lead` 22 px, `.small` 16 px, `.cap` 15 px grey captions, `.label` small uppercase labels (`.label orange|blue|red|green`). Don't set font sizes inline.
- **Blocks:** `.ruled` adds a left rule (`.ruled orange|blue|red|gray`); `.panel` a light background; `.stats > .stat > b + span` a large number with a label; `.toks > .tok` action names; `ul.facts` a list with hairlines; `table.num` a booktabs table with tabular figures.
- **Animation:** add `class="reveal"` to an element to make it appear in steps after the slide's transition.
- **Video:**

  ```html
  <div class="vid"><video src="../media/…mp4" muted loop playsinline preload="metadata"></video><button class="zoom">⤢</button></div>
  ```

  Render videos with `python -m env.simulation --out docs/media/<topic>/x.mp4` and list them in `docs/media/README.md`.
- **Several clips on one slide:** show them one at a time in a sequence. → steps through the clips before moving to the next slide, and a playlist bar under the clip lets you jump to any of them:

  ```html
  <div class="seq"><div class="stack">
    <div class="step" data-label="saves"><div class="vid" style="width:720px"><video src="../media/…mp4" muted loop playsinline preload="metadata"></video><button class="zoom">⤢</button></div><div class="cap">caption</div></div>
    <div class="step" data-label="tackles">…</div>
  </div></div>
  ```
- **Speaker notes:** put `<aside class="notes" data-sec="20">…</aside>` inside a slide; N shows it.
- **Plots and custom visuals:** `bash docs/site/build.sh` rebuilds `figs/`:
  - the paper's plots in the slides' style (`python docs/paper/figures.py --slides`, SVG);
  - `figures.py`: training diagnostics from `docs/logs/teams/*/progress.csv`;
  - `viz.py` (CPU, a few minutes per team): games recorded with the game's renderer, then turned into the side-by-side challenge clips (`docs/media/ablations/duel_*.mp4`), the learning-progress clips (`docs/media/progression/motor_*.mp4`), the short goal reels (`docs/media/slides/`), heatmaps, pass networks, the reward trace and the mirror test. `bash docs/site/build.sh --no-games` skips it.

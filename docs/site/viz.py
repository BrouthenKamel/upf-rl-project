"""Custom visuals for the slides website, from games played on the CPU and drawn with the game's pygame renderer.

Every game is recorded step by step (positions, ball, score, carrier, last toucher), then:
  duels        two runs side by side, each in its own game against the possession team: a 20 s excerpt per side that
               ends at the moment showing the league's difference, the last seconds before it at half speed
               (docs/media/ablations/duel_*.mp4)
  progression  the 500M motor run after 10M, 250M and 500M steps (docs/media/progression/motor_*.mp4)
  reels        the first three goals of the matches shown on the slides (docs/media/slides/*.mp4)
  heatmaps   where a team's field players stand (figs/heat_*.svg)
  networks   who hands the ball to whom (figs/net_*.svg)
  reward     one game's reward per step: goals against shaping (figs/reward_trace.svg)
  mirror     a situation and its mirror image, with the team's moves (figs/mirror_*.png)

CUDA_VISIBLE_DEVICES="" python docs/site/viz.py [duels progression reels heatmaps networks reward mirror]
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import style  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402
import torch  # noqa: E402

from env.batched import BatchedMatch  # noqa: E402
from env.environment import FootballEnv  # noqa: E402
from env.rules import STANDARD_RULES  # noqa: E402
from env.simulation import _writer, load, make_team  # noqa: E402

FIGS, MEDIA = ROOT / "docs/site/figs", ROOT / "docs/media"
CACHE = Path(os.environ.get("VIZ_CACHE", "/tmp/viz_cache"))
ABL, TEAMS = ROOT / "docs/logs/ablations", ROOT / "docs/logs/teams"
CK = {"full": ABL / "full/model.pt", "no_mirror": ABL / "no_mirror/model.pt", "goals_only": ABL / "goals_only/model.pt",
      "no_scripted": ABL / "no_scripted_opponents/model.pt", "no_drills": ABL / "no_drills/model.pt",
      "motor_100m": ABL / "motor_actions/model.pt", "motor_500m": TEAMS / "motor_500m/model.pt",
      "macro_500m": TEAMS / "macro_500m/model.pt",
      "motor_10m": ROOT / "runs/marl/motor500_l1/snapshots/snap_00010485760.pt",
      "motor_250m": ROOT / "runs/marl/motor500_l3/snapshots/snap_00250609664.pt"}
ORANGE, BLUE, RED, INK = style.ORANGE, style.BLUE, style.RED, style.INK
style.mpl()


def record(red, blue="possession", games=32, seconds=300, seed=0, weights=None):
    """Play `games` games of red (a CK key) against blue (a CK key or a scripted style); all states, (T, B, ...)."""
    tag = f"{red}_vs_{blue}_{games}x{int(seconds)}_s{seed}{'_w' if weights else ''}"
    path = CACHE / f"{tag}.npz"
    if path.exists():
        return dict(np.load(path))
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    srcs = [str(CK.get(red, red)), str(CK.get(blue, blue))]
    cks = [load(s) for s in srcs]
    rules = next((c["rules"] for c in cks if c is not None), STANDARD_RULES)
    match = BatchedMatch(4, games, "cpu", max_game_time=seconds + 1, terminate_on_goal=False, p_random=0.0,
                         rules=rules, reward_weights=weights)
    teams = [make_team(s, c, match, 0.1, True) for s, c in zip(srcs, cks)]
    keys = ("pos", "ori", "ball", "score", "owner", "toucher", "restart")
    rec = {k: [] for k in keys + ("goal", "shaping")}
    obs = match.reset()
    for _ in range(round(seconds / match.dt)):
        act = torch.cat([teams[0](obs[:, :4]), teams[1](obs[:, 4:])], 1)
        obs, reward, *_ = match.step(act.clamp(-1, 1))
        for k in keys:
            rec[k].append(getattr(match, k).clone().numpy())
        if weights:
            goal = match.last_components["goal"][:, :4].mean(1)
            rec["goal"].append(goal.numpy())
            rec["shaping"].append((reward[:, :4].mean(1) - goal).numpy())
    rec = {k: np.stack(v) for k, v in rec.items() if v}
    rec["L"], rec["W"], rec["goal_width"], rec["reach"] = match.L, match.W, match.goal_width, match.rules["keeper_reach"]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **rec)
    return rec


class Painter:
    """Draws recorded states with the game's renderer (FootballEnv.render) and its overlays."""

    def __init__(self, rec):
        pygame.init()
        seconds = round(rec["pos"].shape[0] / 10) if "pos" in rec else 300
        self.env = FootballEnv(team_size=4, render_mode="rgb_array", max_game_time=seconds)
        self.env.reset(seed=0)
        self.env.dimensions = self.env.dimensions.model_copy(update={"goal_width": float(rec["goal_width"])})
        self.env.keeper_reach = float(rec["reach"])
        self.font, self.big = style.pygame_font(24, style.SANS_MEDIUM), style.pygame_font(40)

    def __call__(self, rec, t, b, caption="", flash=""):
        env, w = self.env, self.env.world
        w.pos[:], w.ori[:], w.ball_pos[:], w.time = rec["pos"][t, b], rec["ori"][t, b], rec["ball"][t, b], 0.1 * (t + 1)
        env.game_state.score = rec["score"][t, b].tolist()
        env.render()
        scr, s = env._screen, env._scale
        ox, oy = (env._width_px - rec["L"] * s) // 2, (env._height_px - rec["W"] * s) // 2
        px = lambda p: (int(ox + p[0] * s), int(oy + p[1] * s))
        if rec["owner"][t, b] >= 0:
            pygame.draw.circle(scr, (255, 255, 255), px(rec["pos"][t, b, rec["owner"][t, b]]), int(1.6 * s), 3)
        if rec["restart"][t, b] >= 0:
            pygame.draw.circle(scr, (255, 150, 0), px(rec["ball"][t, b]), int(5.0 * s), 3)
        if caption:
            label(scr, self.font, caption, (12, env._height_px - 44))
        if flash:
            label(scr, self.big, flash, (12, 52), (255, 230, 80))
        return np.transpose(np.array(pygame.surfarray.pixels3d(scr)), (1, 0, 2)).copy()


def goal_times(rec, b, side):
    """Steps at which team `side` (0 red, 1 blue) scores in game b."""
    return np.flatnonzero(np.diff(rec["score"][:, b, side], prepend=0) > 0)


def possession(rec, b, t0, t1, side):
    own = rec["owner"][t0:t1, b]
    return ((own >= 0) & ((own < 4) if side == 0 else (own >= 4))).mean()


def pick(rec, event, n, after=20, skip=()):
    """(game, first step, goal step or None) of the n-step window that shows `event` best:
    scores / concedes: ends `after` steps past a red / blue goal, no other goal in it, the most build-up possession;
    holds: no goal at all, the ball longest in red's defensive third;
    skip: games not to use (a run shown on several slides shows a different game on each)."""
    T, best = rec["score"].shape[0], (-1.0, 0, 0, None)
    for g in range(rec["score"].shape[1]):
        if g in skip:
            continue
        if event in ("scores", "concedes"):
            side = 0 if event == "scores" else 1
            for te in goal_times(rec, g, side):
                t0 = te + after - n
                if t0 < 0 or te + after > T or (rec["score"][te - 1, g] - rec["score"][max(t0 - 1, 0), g]).any():
                    continue
                best = max(best, (possession(rec, g, max(te - 80, 0), te, side), g, t0, te), key=lambda x: x[0])
        else:
            for t0 in range(0, T - n + 1, 10):
                if (rec["score"][t0 + n - 1, g] != rec["score"][max(t0 - 1, 0), g]).any():
                    continue
                v = (rec["ball"][t0:t0 + n, g, 0] < rec["L"] / 3).mean()
                best = max(best, (v, g, t0, None), key=lambda x: x[0])
    _, g, t0, te = best
    return g, t0, te


def label(scr, font, text, xy, color=(255, 255, 255)):
    """Text on a dark rounded plate."""
    img = font.render(text, True, color)
    plate = pygame.Rect(xy[0], xy[1], img.get_width() + 20, img.get_height() + 8)
    pygame.draw.rect(scr, (20, 24, 22), plate, border_radius=6)
    scr.blit(img, (xy[0] + 10, xy[1] + 4))


def banner(width, text, color):
    surf = pygame.Surface((width, 54))
    surf.fill(color)
    img = style.pygame_font(30).render(text, True, (255, 255, 255))
    surf.blit(img, ((width - img.get_width()) // 2, (54 - img.get_height()) // 2))
    return np.transpose(np.array(pygame.surfarray.pixels3d(surf)), (1, 0, 2)).copy()


def slowed(n, slow=(40, 17)):
    """Frame offsets of an n-step window, the stretch from slow[0] to slow[1] steps before the end at half speed."""
    return [t for t in range(n) for _ in range(2 if n - slow[0] <= t < n - slow[1] else 1)]


def flash(rec, b, t):
    """'RED SCORES' / 'BLUE SCORES' for 1.5 s after a goal."""
    for side, name in ((0, "RED SCORES"), (1, "BLUE SCORES")):
        if any(0 <= t - te < 15 for te in goal_times(rec, b, side)):
            return name
    return ""


GREEN_BG, GRAY_BG = (29, 107, 58), (95, 99, 104)  # the slides' accent and secondary ink


def clip(panels, out, n):
    """panels: [(rec, game, first step, banner text, banner color)], drawn side by side over the same n-step window."""
    paints, write = [Painter(p[0]) for p in panels], None
    gap = lambda h: np.full((h, 12, 3), 255, np.uint8)
    for k in slowed(n):
        frames, tops = [], []
        for paint, (rec, g, t0, text, color) in zip(paints, panels):
            frames.append(paint(rec, t0 + k, g, flash=flash(rec, g, t0 + k)))
            tops.append(banner(frames[-1].shape[1], text, color))
        join = lambda xs: np.concatenate(sum([[x, gap(x.shape[0])] for x in xs], [])[:-1], 1)
        frame = np.concatenate([join(tops), join(frames)], 0)
        write = write or _writer(frame, str(out), 10)
        write(frame)
    write(None)
    print(f"wrote {out}: " + "; ".join(f"game {g} {t0 / 10:.0f}-{(t0 + n) / 10:.0f} s" for _, g, t0, *_ in panels))


DUELS = [  # (left, right, labels, file, event shown on each side): the difference the league measured
    ("full", "no_mirror", "with mirror symmetry", "without", "duel_mirror.mp4", "holds", "concedes"),
    ("full", "goals_only", "with reward shaping", "goals only", "duel_shaping.mp4", "holds", "concedes"),
    ("full", "no_scripted", "with scripted opponents", "self-play only", "duel_opponents.mp4", "holds", "concedes"),
    ("no_drills", "full", "without drills", "with drills", "duel_drills.mp4", "scores", "concedes"),
    ("motor_100m", "full", "motor control", "macro-actions", "duel_style.mp4", "scores", "scores"),
]


def duels(seconds=20):
    n, used = seconds * 10, {}
    for a, b, la, lb, name, ea, eb in DUELS:
        ra, rb = record(a), record(b)
        ga, ta, _ = pick(ra, ea, n, skip=used.setdefault(a, set()))
        gb, tb, _ = pick(rb, eb, n, skip=used.setdefault(b, set()))
        used[a].add(ga), used[b].add(gb)
        clip([(ra, ga, ta, f"{la}, 100M", GREEN_BG), (rb, gb, tb, f"{lb}, 100M", GRAY_BG)],
             MEDIA / "ablations" / name, n)


def drills(rounds=3, per_round=40):
    """2x2 pygame showcase of the actual training drills from env/scenarios.py (docs/media/ablations/drills_showcase.mp4)."""
    from env.scenarios import generate

    spec = [
        ("shot_1v1", "1v1 shot drill", 0),
        ("counter_2v1", "2v1 counter drill", 0),
        ("keeper_shot", "keeper save drill", 1),
        ("build_up", "build-up drill", 0),
    ]
    torch.manual_seed(7)
    torch.set_num_threads(4)
    ck = load(str(CK["full"]))
    rules = ck["rules"]
    match = BatchedMatch(4, 1, "cpu", max_game_time=60, terminate_on_goal=False, p_random=0.0, rules=rules)
    red = make_team(str(CK["full"]), ck, match, 0.1, True)
    blue = make_team("possession", None, match, 0.1, True)
    keys = ("pos", "ori", "ball", "score", "owner", "toucher", "restart")
    recs = []
    for name, title, want_att in spec:
        g = torch.Generator().manual_seed(42 + len(recs))
        pos, ori, ball, vel, att = generate(match, name, 64, g)
        picks = torch.nonzero(att == want_att).squeeze(-1)[:rounds]
        rec = {k: [] for k in keys}
        for idx in picks:
            match.reset()
            match.set_state(torch.tensor([0]), pos[idx:idx + 1], ori[idx:idx + 1], ball[idx:idx + 1], vel[idx:idx + 1])
            obs = match.observe()
            for _ in range(per_round):
                act = torch.cat([red(obs[:, :4]), blue(obs[:, 4:])], 1)
                obs, *_ = match.step(act.clamp(-1, 1))
                for k in keys:
                    rec[k].append(getattr(match, k).clone().numpy())
        rec = {k: np.stack(v) for k, v in rec.items()}
        rec["L"], rec["W"], rec["goal_width"], rec["reach"] = match.L, match.W, match.goal_width, match.rules["keeper_reach"]
        recs.append((rec, title))
    paints = [Painter(r) for r, _ in recs]
    write = None
    total = rounds * per_round
    for t in range(total):
        tiles = []
        for paint, (rec, title) in zip(paints, recs):
            img = paint(rec, t, 0, flash=flash(rec, 0, t))
            top = banner(img.shape[1], title, GREEN_BG)
            tiles.append(np.concatenate([top, img], 0))
        h, w = tiles[0].shape[:2]
        vgap = np.full((h, 12, 3), 255, np.uint8)
        row0 = np.concatenate([tiles[0], vgap, tiles[1]], 1)
        row1 = np.concatenate([tiles[2], vgap, tiles[3]], 1)
        hgap = np.full((12, row0.shape[1], 3), 255, np.uint8)
        frame = np.concatenate([row0, hgap, row1], 0)
        write = write or _writer(frame, str(MEDIA / "ablations" / "drills_showcase.mp4"), 10)
        write(frame)
    write(None)
    print(f"wrote {MEDIA / 'ablations' / 'drills_showcase.mp4'} ({total} frames, 2x2 drills)")


def progression(seconds=15):
    """The 500M motor run at three points of training against the possession team, one clip each."""
    n = seconds * 10
    for key, event, text in [("motor_10m", "concedes", "after 10M steps"), ("motor_250m", "scores", "after 250M steps"),
                             ("motor_500m", "scores", "after 500M steps")]:
        rec = record(key, games=16, seed=1)
        g, t0, _ = pick(rec, event, n)
        gf, ga = per_game(rec)
        t_poss = ((rec["toucher"] >= 0) & (rec["toucher"] < 4)).mean()
        o_ctrl = ((rec["owner"] >= 0) & (rec["owner"] < 4)).mean()
        print(f"{key}: GF={gf:.2f} GA={ga:.2f} per 5-min game, possession={t_poss:.1%}, control={o_ctrl:.1%}")
        clip([(rec, g, t0, f"motor control {text} (red)  vs  possession", GREEN_BG)],
             MEDIA / "progression" / f"{key}.mp4", n)


NAMES = {"motor_500m": "motor control, 500M", "macro_500m": "macro-actions, 500M"}
REELS = [  # (red, blue, file, games, seconds, seed)
    ("motor_500m", "macro_500m", "motor_500m_vs_macro_500m.mp4", 4, 300, 0),
    ("motor_500m", "possession", "motor_500m_vs_possession.mp4", 4, 300, 0),
    ("motor_500m", "direct", "motor_500m_vs_direct.mp4", 4, 300, 0),
    ("motor_500m", "counter", "motor_500m_vs_counter.mp4", 4, 300, 0),
    ("motor_500m", "press", "motor_500m_vs_press.mp4", 4, 300, 0),
    ("macro_500m", "possession", "macro_500m_vs_possession.mp4", 4, 300, 0),
    ("motor_500m", "motor_500m", "motor_500m_vs_itself.mp4", 16, 90, 1),
]


def reels(goals=3, before=80, after=15):
    """The first `goals` goals of a few games, 8 s before each and 1.5 s after, for the slides."""
    for red, blue, name, games, seconds, seed in REELS:
        rec = record(red, blue, games, seconds, seed)
        events = sorted((g, te) for g in range(games) for side in (0, 1) for te in goal_times(rec, g, side)
                        if te >= before and te + after <= rec["score"].shape[0])[:goals]
        paint, write = Painter(rec), None
        text = f"red: {NAMES[red]}   blue: {NAMES.get(blue, f'the {blue} team') if blue != red else 'the same team'}"
        for g, te in events:
            for t in range(te - before, te + after):
                frame = paint(rec, t, g, text, flash(rec, g, t))
                write = write or _writer(frame, str(MEDIA / "slides" / name), 10)
                write(frame)
        write(None)
        print(f"wrote slides/{name}: {[(g, te / 10) for g, te in events]}, final scores {rec['score'][-1].tolist()}")


def pitch(ax, rec, bg="#2a7a3b"):
    L, W, gw = rec["L"], rec["W"], rec["goal_width"]
    ax.add_patch(plt.Rectangle((-1.5, -1.5), L + 3, W + 3, color=bg, zorder=0))
    kw = dict(color="white", lw=1, zorder=3)
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], **kw)
    ax.plot([L / 2, L / 2], [0, W], **kw)
    ax.add_patch(plt.Circle((L / 2, W / 2), 6, fill=False, **kw))
    for x0, d in ((0, 1), (L, -1)):
        ax.plot([x0, x0 + d * 11, x0 + d * 11, x0], [W / 2 - 13, W / 2 - 13, W / 2 + 13, W / 2 + 13], **kw)
        ax.plot([x0, x0], [W / 2 - gw / 2, W / 2 + gw / 2], color="white", lw=4, zorder=3)
    ax.set_xlim(-1, L + 1), ax.set_ylim(W + 1, -1)
    ax.set_aspect("equal"), ax.axis("off")


def heat(ax, rec, title, players=slice(1, 4)):
    xy = rec["pos"][:, :, players].reshape(-1, 2)
    h, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=(37, 24), range=[[0, rec["L"]], [0, rec["W"]]])
    cmap = LinearSegmentedColormap.from_list("grass", ["#14531f", "#3f8f3a", "#f9e43b", "#fff7c2"])
    h = h / h.sum()
    ax.imshow(h.T, extent=(0, rec["L"], rec["W"], 0), cmap=cmap, interpolation="bicubic", zorder=1,
              norm=PowerNorm(0.6, vmin=0, vmax=np.percentile(h, 98)))
    pitch(ax, rec)
    ax.set_title(title)


def per_game(rec):
    """Goals for and against per 5-minute game."""
    return rec["score"][-1].mean(0) * 3000 / rec["score"].shape[0]


def heatmaps():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6))  # shown 680 px wide
    for ax, (k, title, col) in zip(axes, [("motor_500m", "motor control, 500M", ORANGE),
                                          ("macro_500m", "macro-actions, 500M", BLUE)]):
        rec = record(k)
        heat(ax, rec, title)
        ax.set_title(title, color=col)
        print(f"{k}: goals per 5-min game {per_game(rec).round(2).tolist()}")
    axes[0].text(-0.04, 0.5, "positions", transform=axes[0].transAxes, rotation=90, ha="right", va="center",
                 fontsize=12, fontweight="semibold", color=style.INK2)
    fig.tight_layout()
    fig.savefig(FIGS / "heat_style.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote heat_style.svg")


def network(ax, rec, title, color):
    tch = rec["toucher"]
    mates = np.zeros((4, 4))
    touches = np.zeros(4)
    for b in range(tch.shape[1]):
        seq = tch[:, b]
        change = np.flatnonzero(seq[1:] != seq[:-1]) + 1
        s = seq[change]
        s = s[s >= 0]
        for p in s[s < 4]:
            touches[p] += 1
        for x, y in zip(s[:-1], s[1:]):
            if x < 4 and y < 4 and x != y:
                mates[x, y] += 1
    L, W = rec["L"], rec["W"]
    pos = np.array([[0.1 * L, W / 2], [0.45 * L, 0.2 * W], [0.45 * L, 0.8 * W], [0.75 * L, W / 2]])  # a fixed layout
    pitch(ax, rec)
    games = tch.shape[1] * tch.shape[0] / 3000  # per 5-minute game
    for x in range(4):
        for y in range(4):
            if mates[x, y] > 0 and x < y:
                n = mates[x, y] + mates[y, x]
                ax.plot(*zip(pos[x], pos[y]), color="white", lw=0.8 + 4 * (n / games), alpha=0.85, zorder=4,
                        solid_capstyle="round")
    ax.scatter(pos[:, 0], pos[:, 1], s=150 + 950 * touches / touches.max(), color=color, edgecolor="white", lw=1.5, zorder=5)
    for i, name in enumerate(["K", "1", "2", "3"]):
        ax.text(*pos[i], name, ha="center", va="center", color="white", fontsize=11, fontweight="semibold", zorder=6)
    if title:
        ax.set_title(title)
    print(f"{title or color}: handed on {mates.sum() / games:.1f} times per 5-min game; touches "
          f"{', '.join(f'{100 * t / touches.sum():.0f}%' for t in touches)}")

def networks():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.35))  # shown 680 px wide, shares headers with heat_style.svg
    network(axes[0], record("motor_500m"), "", ORANGE)
    network(axes[1], record("macro_500m"), "", BLUE)
    axes[0].text(-0.04, 0.5, "ball transfers", transform=axes[0].transAxes, rotation=90, ha="right", va="center",
                 fontsize=12, fontweight="semibold", color=style.INK2)
    fig.tight_layout()
    fig.savefig(FIGS / "net_style.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote net_style.svg")


def reward():
    """One game of the full recipe with its training reward at the end of shaping's decay (weights x 1/4)."""
    w = {"ball_proximity": .25, "spacing": .25, "keeper": .25, "possession": .25, "touch": .5, "gamma": 0.995}
    rec = record("full", games=1, seconds=300, seed=3, weights=w)
    t = np.arange(rec["goal"].shape[0]) / 600
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.8, 3.9), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    a1.vlines(t, 0, rec["goal"][:, 0], color=style.GREEN, lw=2)
    a1.set_ylabel("goal\nreward", rotation=0, ha="right", va="center")
    a1.set_ylim(-11, 11), a1.axhline(0, color=style.INK2, lw=0.8)
    nz = (rec["goal"][:, 0] != 0).sum()
    a1.text(0.99, 0.95, f"{nz} non-zero step{'s' * int(nz > 1)} out of {len(t)}", transform=a1.transAxes, ha="right", va="top", fontsize=10)
    a2.plot(t, rec["shaping"][:, 0], color=ORANGE, lw=0.6)
    a2.set_ylabel("shaping\nreward", rotation=0, ha="right", va="center")
    a2.axhline(0, color=style.INK2, lw=0.8)
    a2.text(0.99, 0.95, "non-zero throughout the game", transform=a2.transAxes, ha="right", va="top", fontsize=10)
    a2.set_xlabel("game time (minutes), one 5-minute game of the full recipe against the possession team")
    fig.tight_layout()
    fig.savefig(FIGS / "reward_trace.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote reward_trace.svg", rec["score"][-1, 0])


def mirror():
    """An open-field situation and its top-bottom mirror image; slim arrows show each red player's 1.5 s move."""
    from matplotlib.lines import Line2D
    base = record("full", games=1, seconds=60, seed=5)
    L, W = float(base["L"]), float(base["W"])
    # Pick a clean open-field moment with red players well separated and the ball clearly on one wing
    t = 0
    for cand in range(20, base["pos"].shape[0], 5):
        p, b = base["pos"][cand, 0], base["ball"][cand, 0]
        d_red = min(np.linalg.norm(p[i] - p[j]) for i in range(4) for j in range(i + 1, 4))
        d_opp = min(np.linalg.norm(p[i] - p[j]) for i in range(4) for j in range(4, 8))
        if d_red > 15.0 and d_opp > 7.5 and abs(b[1] - W / 2) > 15.0 and b[0] > 18.0:
            t = cand
            break
    pos, ori, ball = base["pos"][t, 0], base["ori"][t, 0], base["ball"][t, 0]
    mpos, mori, mball = pos * [1, -1] + [0, W], -ori, ball * [1, -1] + [0, W]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0))  # shown 700 px wide
    rec = {"L": L, "W": W, "goal_width": base["goal_width"]}
    for row, (k, row_lbl, col) in enumerate([("full", "with symmetry", style.GREEN), ("no_mirror", "without symmetry", RED)]):
        ck = load(str(CK[k]))
        rules = {**ck["rules"], "kick_noise": 0.0}
        start, end = [], []
        for p0, o0, b0 in ((pos, ori, ball), (mpos, mori, mball)):  # one game each, same seed: same random draws
            torch.manual_seed(0)
            match = BatchedMatch(4, 1, "cpu", max_game_time=60, terminate_on_goal=False, p_random=0.0, rules=rules)
            match.reset()
            match.set_state(torch.arange(1), torch.tensor(p0[None], dtype=torch.float32),
                            torch.tensor(o0[None], dtype=torch.float32), torch.tensor(b0[None], dtype=torch.float32))
            team = make_team(str(CK[k]), ck, match, 0.0, True)
            start.append(match.pos[0].clone().numpy())
            obs = match.observe()
            for _ in range(15):
                obs, *_ = match.step(torch.cat([team(obs[:, :4]), torch.zeros(1, 4, 5)], 1))
            end.append(match.pos[0].clone().numpy())
        start, end = np.stack(start), np.stack(end)
        move = end - start
        ghost = move[0] * [1, -1]  # the first situation's moves, mirrored
        err = np.linalg.norm(ghost[:4] - move[1, :4], axis=-1).mean()
        dev = f"{err * 100:.1f} cm" if err < 0.1 else f"{err:.1f} m"
        for i, ax in enumerate(axes[row]):
            pitch(ax, rec)
            ax.axhline(W / 2, color="white", lw=1.1, ls=":", alpha=0.45, zorder=2)  # horizontal mirror axis
            for p in range(4, 8):
                ax.scatter(*start[i, p], s=44, color=BLUE, edgecolor="white", lw=0.8, alpha=0.38, zorder=4)
            for p in range(4):
                ax.scatter(*start[i, p], s=72, color=RED, edgecolor="white", lw=1.3, zorder=5)
                if i == 1:
                    ax.annotate("", xy=start[i, p] + 1.8 * ghost[p], xytext=start[i, p], zorder=6,
                                arrowprops=dict(arrowstyle="-|>", color="white", lw=1.8, ls="--",
                                                mutation_scale=11, shrinkA=6, shrinkB=0))
                ax.annotate("", xy=start[i, p] + 1.8 * move[i, p], xytext=start[i, p], zorder=7,
                            arrowprops=dict(arrowstyle="-|>", color="#f9e43b", lw=1.8,
                                            mutation_scale=11, shrinkA=6, shrinkB=0))
            ax.scatter(*(ball if i == 0 else mball), s=32, color="white", edgecolor="#111", lw=1.0, zorder=8)
            if row == 0:
                ax.set_title("original situation" if i == 0 else f"flipped  (deviation {dev})",
                             color=INK if i == 0 else col)
            elif i == 1:
                ax.set_title(f"flipped  (deviation {dev})", color=col)
        axes[row, 0].text(-0.04, 0.5, row_lbl, transform=axes[row, 0].transAxes, rotation=90,
                          ha="right", va="center", fontsize=12, fontweight="semibold", color=col)
        print(f"mirror {k} (t={t}): mean mismatch {err:.3f} m")
    handles = [
        Line2D([0], [0], color="#d4a017", lw=2.2, label="actual 1.5 s move (yellow arrow)"),
        Line2D([0], [0], color=style.INK2, lw=1.8, ls="--", label="expected mirrored move (white dashed)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 1.03), fontsize=10.5, handlelength=2.0)
    fig.tight_layout(rect=[0.03, 0, 1, 0.96])
    fig.savefig(FIGS / "mirror_test.svg", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    jobs = {"duels": duels, "drills": drills, "progression": progression, "reels": reels, "heatmaps": heatmaps, "networks": networks,
            "reward": reward, "mirror": mirror}
    for name in sys.argv[1:] or jobs:
        jobs[name]()

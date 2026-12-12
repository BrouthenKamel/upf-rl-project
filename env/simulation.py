"""Watch two teams play one game on the batched env, drawn with the game's pygame renderer (live window or mp4).

Teams: random | idle | a game-AI bot (gameai.batched_bots) | a self-play checkpoint (.pt). Red = team 0, attacking right.

python -m env.simulation --red pro_possession --blue pro_press --rules real2   # 4v4 tactics
python -m env.simulation --red runs/marl/long_v4_best/model.pt --blue pro_direct   # a checkpoint under its own rules
python -m env.simulation --red random --blue pro_counter --rules real2 --out docs/media/x.mp4
python -m env.simulation --red ckpt.pt --blue pro_possession --seconds 600 --highlights 8 --out goals.mp4   # goals only
python -m env.simulation --list

Overlays: shaded disc in team colour = a keeper's blocking reach (inside its box), white ring = ball carrier
(control rule), orange ring = set-piece hold. Keys: space pause, esc quit.
"""
import argparse
import collections
import os
import subprocess
import sys

from env.utils import fix_sdl
fix_sdl()

import numpy as np
import pygame
import torch

from env.batched import PRESETS, BatchedMatch
from env.environment import FootballEnv
from gameai.batched_bots import BOTS
from gameai.macro import GEO_DIM
from marl.gpu_eval import add_rule_args, fit, random_team, rules_from, torch_team

FPS = 10  # one env step (0.1 s) per frame: real time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--red", default="random", help="team 0: random | idle | bot name | checkpoint .pt")
    p.add_argument("--blue", default="random", help="team 1: random | idle | bot name | checkpoint .pt")
    p.add_argument("--team-size", type=int, help="players per team (default: the checkpoint's, else 4)")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.1, help="action noise std added to bots (0: deterministic bots)")
    p.add_argument("--deterministic", action="store_true", help="checkpoints play their mean action")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed (1: real time; up to about 4x on CPU)")
    p.add_argument("--out", help="write an mp4 instead of opening a window")
    p.add_argument("--highlights", type=float, default=0.0, help="with --out: keep only the last N seconds before each "
                   "goal (and 1.5 s after it)")
    p.add_argument("--list", action="store_true", help="list teams and rule presets")
    add_rule_args(p)  # --rules preset (default: the checkpoint's rules, else control) and single rule flags on top
    return p.parse_args()


def load(src):
    return torch.load(src, weights_only=False) if src.endswith(".pt") else None


def make_team(src, ck, bm, noise, deterministic):
    if ck is not None:
        own = ck["obs_dim"] - ck["team_size"] - (GEO_DIM(ck["team_size"]) if ck.get("obs_features") == "geo" else 0)
        if own != bm.obs_dim and ck.get("arch") != "entity":
            sys.exit(f"{src} was trained on {own} observations, these rules give {bm.obs_dim}: "
                     f"drop --rules to use its own rules {ck['rules']}")
        return torch_team(ck, "cpu", deterministic, bm=bm)
    if src == "random":
        return random_team
    if src == "idle":
        return lambda obs: torch.zeros(*obs.shape[:-1], 5)
    if src not in BOTS:
        sys.exit(f"unknown team {src!r}: random, idle, a .pt checkpoint or one of {', '.join(BOTS)}")
    bot = BOTS[src](bm)
    return lambda obs: (bot(obs) + noise * torch.randn(*obs.shape[:-1], 5)).clamp(-1, 1)


def overlay(env, bm, font, labels):
    scr, s = env._screen, env._scale
    ox, oy = (env._width_px - bm.L * s) // 2, (env._height_px - bm.W * s) // 2
    px = lambda p: (int(ox + p[0] * s), int(oy + p[1] * s))
    if bm.rules["control"] and bm.owner[0] >= 0:
        pygame.draw.circle(scr, (255, 255, 255), px(bm.pos[0, bm.owner[0]]), int(1.6 * s), 3)
    if bm.restart[0] >= 0:
        pygame.draw.circle(scr, (255, 150, 0), px(bm.ball[0]), int(bm.rules["set_distance"] * s), 3)
    text = f"red {labels[0]}  vs  blue {labels[1]}   passes {bm.passes[0, 0].item()}-{bm.passes[0, 1].item()}"
    scr.blit(font.render(text, True, (255, 255, 255), (0, 0, 0)), (10, env._height_px - 30))


def main():
    args = parse_args()
    if args.list:
        print("teams: random, idle, <checkpoint>.pt, " + ", ".join(BOTS))
        for k, v in PRESETS.items():
            print(f"rules {k}: {v}")
        return
    if args.out:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # one game: tiny tensors, threads only add overhead
    cks = [load(args.red), load(args.blue)]
    ck = next((c for c in cks if c is not None), None)
    n = args.team_size or (ck["team_size"] if ck else 4)
    flags = rules_from(args)  # --rules preset plus single rule flags
    rules = flags if args.rules else {**(ck["rules"] if ck else PRESETS["control"]), **flags}
    bm = BatchedMatch(n, 1, "cpu", max_game_time=args.seconds + 1, terminate_on_goal=False, p_random=0.0, rules=rules)
    teams = [make_team(src, c, bm, args.noise, args.deterministic) for src, c in zip((args.red, args.blue), cks)]
    labels = [src.split("/")[-2] if src.endswith(".pt") else src for src in (args.red, args.blue)]
    print(f"{n}v{n}, rules: {bm.rules}")

    env = FootballEnv(team_size=n, render_mode="rgb_array", max_game_time=args.seconds)
    env.reset(seed=args.seed)
    env.dimensions = env.dimensions.model_copy(update={"goal_width": bm.goal_width})
    env.keeper_reach = bm.rules["keeper_reach"]
    pygame.init()
    font = pygame.font.SysFont(None, 28)
    window, clock, paused = None, pygame.time.Clock(), False
    writer, pre, post, goals = None, None, 0, 0
    if args.highlights:
        pre = collections.deque(maxlen=round(args.highlights / bm.dt))
    obs = bm.reset()
    for _ in range(round(args.seconds / bm.dt)):
        if window is not None:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    return pygame.quit()
                if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                    paused = not paused
            if paused:
                clock.tick(FPS)
                continue
        act = torch.cat([fit(teams[0](obs[:, :n]), bm.act_dim), fit(teams[1](obs[:, n:]), bm.act_dim)], 1)
        obs, *_ = bm.step(act)
        w = env.world
        w.pos[:], w.ori[:], w.ball_pos[:], w.time = bm.pos[0].numpy(), bm.ori[0].numpy(), bm.ball[0].numpy(), float(bm.time[0])
        env.game_state.score = bm.score[0].tolist()
        env.render()
        overlay(env, bm, font, labels)
        if args.out:
            frame = np.transpose(np.array(pygame.surfarray.pixels3d(env._screen)), (1, 0, 2))
            writer = writer or _writer(frame, args.out, round(FPS * args.speed))
            if pre is None:
                writer(frame)
                continue
            scored = int(bm.score[0].sum()) > goals
            goals = int(bm.score[0].sum())
            if scored and post <= 0:
                for f in pre:
                    writer(f)
                pre.clear()
            post = round(1.5 / bm.dt) if scored else post - 1
            if post > 0:
                writer(frame)
            else:
                pre.append(frame.copy())
            continue
        if window is None:
            window = pygame.display.set_mode(env._screen.get_size())
            pygame.display.set_caption(f"{labels[0]} vs {labels[1]}")
        window.blit(env._screen, (0, 0))
        pygame.display.flip()
        clock.tick(FPS * args.speed)
    print(f"final score {bm.score[0].tolist()}, passes {bm.passes[0].tolist()}")
    if writer is not None:
        writer(None)
        print(f"wrote {args.out}")
    pygame.quit()


def _writer(first, out, fps):
    """Streams rgb frames to ffmpeg (h264 mp4); call with None to finish."""
    h, w = first.shape[0] // 2 * 2, first.shape[1] // 2 * 2
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", out], stdin=subprocess.PIPE)

    def write(frame):
        if frame is None:
            p.stdin.close()
            p.wait()
        else:
            p.stdin.write(np.ascontiguousarray(frame[:h, :w]).tobytes())
    return write


if __name__ == "__main__":
    main()

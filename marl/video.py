"""Render N-v-N games between team policies to mp4 (red = team 0, attacking right; blue = team 1).

SDL_VIDEODRIVER=dummy python -m marl.video --team-size 3 \
    --games "self-play vs scripted=runs/marl/sp3_s0/model.pt:scripted" "self-play mirror=runs/marl/sp3_s0/model.pt:runs/marl/sp3_s0/model.pt" \
    --out docs/media/selfplay/selfplay_3v3.mp4
"""
import argparse
import os
import subprocess

import numpy as np
import pygame
import torch

from gameai.scripted_team import make_scripted_team
from marl.match import make_match_env, neural_team, random_team


def team(src, env):
    if src == "scripted":
        return make_scripted_team(env)
    if src == "random":
        return random_team(0)
    return neural_team(torch.load(src, weights_only=False), deterministic=False)


def caption(frame, text, font):
    surf = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
    surf.blit(font.render(text, True, (255, 255, 255), (0, 0, 0)), (6, surf.get_height() - 28))
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--team-size", type=int, required=True)
    p.add_argument("--games", nargs="+", required=True, help="'label=red_src:blue_src'; src = checkpoint | scripted | random")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    pygame.init()
    font = pygame.font.SysFont(None, 26)
    frames = []
    for k, spec in enumerate(args.games):
        label, srcs = spec.split("=")
        red_src, blue_src = srcs.split(":")
        env = make_match_env(args.team_size, max_game_time=args.seconds, terminate_on_goal=False, p_random=0.0,
                             render_mode="rgb_array")
        red, blue = team(red_src, env), team(blue_src, env)
        obs, _ = env.reset(seed=args.seed + k)
        while env.agents:
            acts = {**red({n: o for n, o in obs.items() if n.startswith("team0")}),
                    **blue({n: o for n, o in obs.items() if n.startswith("team1")})}
            obs, *_ = env.step(acts)
            s = env.game_state.score
            frames.append(caption(env.render(), f"{label}   red {s[0]} - {s[1]} blue", font))
        frames += [frames[-1]] * args.fps
        print(f"{label}: {env.game_state.score[0]}-{env.game_state.score[1]}")  # env.close() would quit pygame and its font

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    h, w, _ = frames[0].shape
    h, w = h - h % 2, w - w % 2
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(args.fps),
           "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f[:h, :w]).tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"wrote {args.out} ({len(frames) / args.fps:.0f}s)")


if __name__ == "__main__":
    main()

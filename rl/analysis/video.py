"""Side-by-side videos of trained policies on the same episodes (same seeds => same initial state).

python -m rl.analysis.video --runs PPO=runs/ppo/final_s0 SAC=runs/sac/final_s2 DDPG=runs/ddpg/final_s1 --out docs/media/single_agent/compare.mp4
"""
import argparse
import json
import os
import subprocess

import numpy as np
import pygame

from env.tasks import make
from rl.common.policy import load_policy


def episode_frames(env, act, seed):
    obs, _ = env.reset(seed=seed)
    frames, done, info = [env.render()], False, {}
    while not done:
        obs, _, term, trunc, info = env.step(act(obs[None])[0])
        done = term or trunc
        frames.append(env.render())
    return frames, info


def caption(frame, text, font):
    surf = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
    surf.blit(font.render(text, True, (255, 255, 255), (0, 0, 0)), (6, surf.get_height() - 28))
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="LABEL=run_dir")
    p.add_argument("--seeds", type=int, nargs="+", default=[901, 902, 903, 904])
    p.add_argument("--checkpoint", default="model.pt")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--out", default="docs/media/single_agent/compare.mp4")
    args = p.parse_args()

    pygame.init()
    font = pygame.font.SysFont(None, 26)
    players = []
    for spec in args.runs:
        label, run = spec.split("=")
        act = load_policy(run, args.checkpoint)
        env = make(act.config["env_id"], render_mode="rgb_array", **json.loads(act.config["env_kwargs"]))
        players.append((label, act, env))

    video = []
    for k, seed in enumerate(args.seeds):
        columns = []
        for label, act, env in players:
            frames, info = episode_frames(env, act, seed)
            result = "GOAL" if info.get("is_success") else "no goal"
            text = f"{label} | episode {k + 1} | {result} at {len(frames) / 10:.1f}s"
            columns.append([caption(f, text, font) for f in frames])
        n = max(map(len, columns)) + args.fps  # hold the last frame ~1 s
        columns = [c + [c[-1]] * (n - len(c)) for c in columns]
        video += [np.concatenate([c[t] for c in columns], axis=0) for t in range(n)]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    h, w, _ = video[0].shape
    h, w = h - h % 2, w - w % 2
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(args.fps), "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in video:
        proc.stdin.write(np.ascontiguousarray(frame[:h, :w]).tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"wrote {args.out} ({len(video)} frames, {len(video) / args.fps:.0f}s)")


if __name__ == "__main__":
    main()

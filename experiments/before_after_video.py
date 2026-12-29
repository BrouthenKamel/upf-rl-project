"""Before/after video against D2, the self-play defender that stops every striker: the striker of the first report
(sac/tr_s0, left) and the striker trained with noise on what it sees of the defender (d2noise, right), on the same
episodes. Neither gets noise here.

python experiments/before_after_video.py   ->  docs/media/striker/before_after_d2.mp4
Needs runs/sac/{tr_s0 (experiments/restore_sac_runs.sh), spm5_def_r2, d2noise}.
Seeds 9-13 are picked to show the difference (0/5 vs 4/5); over seeds 0-29 it is 2/30 vs 9/30.
"""
import os
import subprocess
import sys

import numpy as np
import pygame

from env.tasks import make
from rl.analysis.video import caption, episode_frames
from rl.common.policy import load_policy

sys.path.insert(0, "docs/site")
import style  # noqa: E402  (the slides' fonts)

D2 = "runs/sac/spm5_def_r2"
STRIKERS = {"before": "runs/sac/tr_s0", "after: trained with noise": "runs/sac/d2noise"}
SEEDS, FPS, OUT = [9, 10, 11, 12, 13], 20, "docs/media/striker/before_after_d2.mp4"

pygame.init()
font = style.pygame_font(18)
env = make("defender", render_mode="rgb_array", defender_run=D2)
video = []
for k, seed in enumerate(SEEDS):
    columns = []
    for label, run in STRIKERS.items():
        frames, info = episode_frames(env, load_policy(run, "model.pt"), seed)
        result = "GOAL" if info.get("is_success") else "no goal"
        columns.append([caption(f, f"{label} | episode {k + 1} | {result} at {len(frames) / 10:.1f}s", font)
                        for f in frames])
    n = max(map(len, columns)) + FPS  # hold the last frame ~1 s
    columns = [c + [c[-1]] * (n - len(c)) for c in columns]
    video += [np.concatenate([c[t] for c in columns], axis=1) for t in range(n)]  # side by side

os.makedirs(os.path.dirname(OUT), exist_ok=True)
h, w, _ = video[0].shape
h, w = h - h % 2, w - w % 2
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                         "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", OUT],
                        stdin=subprocess.PIPE)
for frame in video:
    proc.stdin.write(np.ascontiguousarray(frame[:h, :w]).tobytes())
proc.stdin.close()
proc.wait()
print(f"wrote {OUT} ({len(video) / FPS:.0f}s)")

"""Watch two teams play one game on the batched env, drawn with the game's pygame renderer (live window or mp4).

Teams: random | idle | a scripted team (gameai.teams: possession, direct, counter, press) | a checkpoint (.pt).
Red = team 0, attacking right. Rules: the checkpoint's own, else the standard rules; --rules and single rule flags
override them.

python -m env.simulation --red possession --blue press                                # two scripted styles
python -m env.simulation --red docs/logs/teams/motor_500m/model.pt --blue direct      # a learned team
python -m env.simulation --red random --blue counter --out docs/media/x.mp4           # an mp4 instead of a window
python -m env.simulation --red ckpt.pt --blue possession --seconds 600 --highlights 8 --out goals.mp4   # goals only
python -m env.simulation --red ckpt.pt --blue press --seconds 600 --highlights 4 --events save --out saves.mp4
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

from env.batched import BatchedMatch
from env.environment import FootballEnv
from env.rules import RULE_SETS, RULE_SPECS, STANDARD_RULES, add_rule_args
from gameai.features import geometry_dim
from gameai.teams import SCRIPTED_TEAMS, make_team as make_scripted_team
from marl.policy import idle_team, random_team, team_from_checkpoint

FPS = 10  # one env step (0.1 s) per frame: real time
EVENTS = ("goal", "save", "tackle", "set_piece")


class EventFinder:
    """Football events of game 0 of a match, read from its state after every step:
    goal, save (a keeper touches a loose ball that was rolling on target into its goal), tackle (the ball changes
    hands from a carrier to an opponent: a tackle or a steal) and set_piece (a throw-in, corner or goal kick is awarded)."""

    def __init__(self, match):
        self.match, self.keepers = match, (0, match.n)
        self.goals, self.toucher, self.owner, self.restart, self.shot_at = 0, -1, -1, -1, None

    def __call__(self) -> list:
        match, found = self.match, []
        goals, toucher, owner, restart = int(match.score[0].sum()), int(match.toucher[0]), int(match.owner[0]), int(match.restart[0])
        if goals > self.goals:
            found.append("goal")
        elif toucher != self.toucher and toucher in self.keepers and self.shot_at is not None and self.shot_at[toucher]:
            found.append("save")
        if self.owner >= 0 and owner >= 0 and (self.owner < match.n) != (owner < match.n):
            found.append("tackle")
        if restart >= 0 > self.restart and goals == self.goals:
            found.append("set_piece")
        self.goals, self.toucher, self.owner, self.restart = goals, toucher, owner, restart
        self.shot_at = match._shot_at()[0].tolist() if match.rules["control"] else None
        return found


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--red", default="possession", help="team 0: random | idle | scripted style | checkpoint .pt")
    p.add_argument("--blue", default="direct", help="team 1: random | idle | scripted style | checkpoint .pt")
    p.add_argument("--team-size", type=int, help="players per team (default: the checkpoint's, else 4)")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.1, help="action noise std added to scripted teams (0: deterministic)")
    p.add_argument("--deterministic", action="store_true", help="checkpoints play their mean action")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed (1: real time; up to about 4x on CPU)")
    p.add_argument("--out", help="write an mp4 instead of opening a window")
    p.add_argument("--highlights", type=float, default=0.0, help="with --out: keep only the last N seconds before each "
                   "event (and --after seconds after it)")
    p.add_argument("--events", default="goal", help=f"comma-separated events for --highlights: {', '.join(EVENTS)}")
    p.add_argument("--after", type=float, default=1.5, help="seconds kept after each event")
    p.add_argument("--max-clips", type=int, default=0, help="stop after this many clips (0: play the whole game)")
    p.add_argument("--list", action="store_true", help="list teams and rule sets")
    add_rule_args(p, default=None)  # default: the checkpoint's rules, else the standard ones
    return p.parse_args()


def load(src):
    return torch.load(src, weights_only=False) if src.endswith(".pt") else None


def make_team(src, ck, match, noise, deterministic):
    if ck is not None:
        n = ck["team_size"]
        own = ck["obs_dim"] - n - (geometry_dim(n) if ck["geometry_features"] else 0)
        if own != match.obs_dim and ck["arch"] != "entity":
            sys.exit(f"{src} was trained on {own} observations, these rules give {match.obs_dim}: "
                     f"drop the rule flags to use its own rules {ck['rules']}")
        return team_from_checkpoint(ck, "cpu", deterministic, match=match)
    if src == "random":
        return random_team
    if src == "idle":
        return idle_team
    if src not in SCRIPTED_TEAMS:
        sys.exit(f"unknown team {src!r}: random, idle, a .pt checkpoint or one of {', '.join(SCRIPTED_TEAMS)}")
    team = make_scripted_team(match, src)
    return lambda obs: (team(obs) + noise * torch.randn(*obs.shape[:-1], 5)).clamp(-1, 1)


def game_rules(args, ck) -> dict:
    """The checkpoint's rules (else the standard ones), or the --rules set, with single rule flags on top."""
    base = RULE_SETS[args.rules] if args.rules else (ck["rules"] if ck else STANDARD_RULES)
    return {**base, **{k: getattr(args, k) for k in RULE_SPECS if getattr(args, k) is not None}}


def _with_label(env, match, font, labels, label):
    overlay(env, match, font, labels, label)
    return np.transpose(np.array(pygame.surfarray.pixels3d(env._screen)), (1, 0, 2))


def overlay(env, match, font, labels, label=""):
    scr, s = env._screen, env._scale
    ox, oy = (env._width_px - match.L * s) // 2, (env._height_px - match.W * s) // 2
    px = lambda p: (int(ox + p[0] * s), int(oy + p[1] * s))
    if match.rules["control"] and match.owner[0] >= 0:
        pygame.draw.circle(scr, (255, 255, 255), px(match.pos[0, match.owner[0]]), int(1.6 * s), 3)
    if match.restart[0] >= 0:
        pygame.draw.circle(scr, (255, 150, 0), px(match.ball[0]), int(match.rules["set_distance"] * s), 3)
    text = f"red {labels[0]}  vs  blue {labels[1]}   passes {match.passes[0, 0].item()}-{match.passes[0, 1].item()}"
    scr.blit(font.render(text, True, (255, 255, 255), (0, 0, 0)), (10, env._height_px - 30))
    if label:
        big = pygame.font.SysFont(None, 48)
        scr.blit(big.render(label.upper(), True, (255, 230, 80), (0, 0, 0)), (10, 10))


def main():
    args = parse_args()
    if args.list:
        print("teams: random, idle, <checkpoint>.pt, " + ", ".join(SCRIPTED_TEAMS))
        for k, v in RULE_SETS.items():
            print(f"rules {k}: {v}")
        return
    if args.out:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # one game: tiny tensors, threads only add overhead
    cks = [load(args.red), load(args.blue)]
    ck = next((c for c in cks if c is not None), None)
    n = args.team_size or (ck["team_size"] if ck else 4)
    match = BatchedMatch(n, 1, "cpu", max_game_time=args.seconds + 1, terminate_on_goal=False, p_random=0.0, rules=game_rules(args, ck))
    teams = [make_team(src, c, match, args.noise, args.deterministic) for src, c in zip((args.red, args.blue), cks)]
    labels = [src.split("/")[-2] if src.endswith(".pt") else src for src in (args.red, args.blue)]
    print(f"{n}v{n}, rules: {match.rules}")

    env = FootballEnv(team_size=n, render_mode="rgb_array", max_game_time=args.seconds)
    env.reset(seed=args.seed)
    env.dimensions = env.dimensions.model_copy(update={"goal_width": match.goal_width})
    env.keeper_reach = match.rules["keeper_reach"]
    pygame.init()
    font = pygame.font.SysFont(None, 28)
    window, clock, paused = None, pygame.time.Clock(), False
    writer, pre, post, clips, label = None, None, 0, 0, ""
    wanted, finder = set(args.events.split(",")), EventFinder(match)
    assert wanted <= set(EVENTS), f"unknown events {wanted - set(EVENTS)}"
    if args.highlights:
        pre = collections.deque(maxlen=round(args.highlights / match.dt))
    obs = match.reset()
    for _ in range(round(args.seconds / match.dt)):
        if window is not None:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    return pygame.quit()
                if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                    paused = not paused
            if paused:
                clock.tick(FPS)
                continue
        act = torch.cat([teams[0](obs[:, :n]), teams[1](obs[:, n:])], 1)
        obs, *_ = match.step(act)
        w = env.world
        w.pos[:], w.ori[:], w.ball_pos[:], w.time = match.pos[0].numpy(), match.ori[0].numpy(), match.ball[0].numpy(), float(match.time[0])
        env.game_state.score = match.score[0].tolist()
        env.render()
        found = [e for e in finder() if e in wanted]
        overlay(env, match, font, labels, label if post > 0 else "")
        if args.out:
            frame = np.transpose(np.array(pygame.surfarray.pixels3d(env._screen)), (1, 0, 2))
            writer = writer or _writer(frame, args.out, round(FPS * args.speed))
            if pre is None:
                writer(frame)
                continue
            if found and post <= 0:
                for f in pre:
                    writer(f)
                pre.clear()
                clips += 1
            if found:
                label = found[0].replace("_", " ")
                frame = _with_label(env, match, font, labels, label)
            post = round(args.after / match.dt) if found else post - 1
            if post > 0:
                writer(frame)
            else:
                pre.append(frame.copy())
                if args.max_clips and clips >= args.max_clips:
                    break
            continue
        if window is None:
            window = pygame.display.set_mode(env._screen.get_size())
            pygame.display.set_caption(f"{labels[0]} vs {labels[1]}")
        window.blit(env._screen, (0, 0))
        pygame.display.flip()
        clock.tick(FPS * args.speed)
    print(f"final score {match.score[0].tolist()}, passes {match.passes[0].tolist()}")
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

"""Watch a trained striker play in a window (same as watch_agent in playground/Demo.ipynb, from the terminal).

python experiments/watch.py runs/sac/rob2_s1                                   # vs the normal defender
python experiments/watch.py runs/sac/rob2_s1 --defender-speed 0                # vs a defender standing still
python experiments/watch.py runs/sac/rob2_s1 --defender-run runs/sac/spm4_def_r1  # vs a self-play defender
"""
import argparse

from env.tasks import make
from rl.common.policy import load_policy

p = argparse.ArgumentParser()
p.add_argument("run", help="run folder, e.g. runs/sac/rob2_s1")
p.add_argument("--task", default="defender")
p.add_argument("--episodes", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--checkpoint", default="model.pt")
p.add_argument("--defender-speed", type=float, help="scripted defender speed (normal: 0.85)")
p.add_argument("--defender-run", help="a trained defender instead of the scripted one")
args = p.parse_args()

kwargs = {}
if args.defender_speed is not None:
    kwargs["defender_speed_range"] = (args.defender_speed, args.defender_speed)
if args.defender_run:
    kwargs["defender_run"] = args.defender_run

act = load_policy(args.run, args.checkpoint)
env = make(args.task, render_mode="human", **kwargs)
for ep in range(args.episodes):
    obs, info = env.reset(seed=args.seed + ep)
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(act(obs[None])[0])
        done = terminated or truncated
    print(f"Episode {ep + 1}: {'GOAL' if info['is_success'] else 'no goal'} after {info['game_time']:.1f} s")
env.close()

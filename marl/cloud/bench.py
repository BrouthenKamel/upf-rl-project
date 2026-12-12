"""Benchmark marl.train throughput per GPU type on Modal.

    modal run marl/cloud/bench.py --gpus L4,A10,L40S,H100 --minutes 6
Prints cold start, compile time, steady SPS (from the "it" log lines) and $ per 100M steps.
"""
import re
import subprocess
import time

import modal

RATE = {"T4": 0.54, "L4": 0.74, "A10": 0.99, "L40S": 1.99, "A100-40GB": 2.19, "A100-80GB": 2.69,
        "RTX-PRO-6000": 3.39, "H100": 4.29, "H200": 4.99}
RECIPE = ("--team-size 4 --rules real3 --mirror --seed 11 --proximity 1.0 --progress 0 --spacing 1.0 "
          "--keeper-shaping 1.0 --possession-shaping 1.0 --touch-reward 0 --pass-reward 0 --shot-shaping 0 "
          "--p-self 0.5 --pfsp hard --bots pro_possession,pro_direct,pro_counter,pro_press --p-bot 0.2 "
          "--drills all --p-drill 0.15 --teacher lp --eval-every 20 --eval-games 128 --eval-ref pro_direct --eval-bot pro_possession")

image = (modal.Image.debian_slim(python_version="3.13").apt_install("build-essential")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu126")
         .pip_install("numpy", "pygame", "pydantic", "gymnasium>=1.0.0", "pettingzoo>=1.24.0", "tensorboard")
         .env({"SDL_VIDEODRIVER": "dummy", "PYTHONUNBUFFERED": "1"})
         .add_local_dir(".", "/root/app", ignore=["runs", ".venv", ".git", "modules", "docs", "logs", "**/__pycache__"]))
app = modal.App("marl-bench", image=image)


@app.function(gpu="L4", cpu=8, memory=16384, timeout=1800)
def bench(gpu: str, minutes: float, envs: int, t_sent: float):
    t0 = time.time()
    cmd = (f"python -m marl.train --run-name bench {RECIPE} --num-envs {envs} --hours {minutes / 60} --total-steps 1e12").split()
    p = subprocess.Popen(cmd, cwd="/root/app", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    pts, tail = [], []
    for line in p.stdout:
        print(line, end="")
        tail = (tail + [line])[-15:]
        m = re.match(r"it (\d+) step (\d+)M", line)
        if m:
            pts.append((time.time(), float(m.group(2)) * 1e6))
    p.wait()
    name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    steady = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(pts, pts[1:])]  # "it" lines start after compile
    return dict(gpu=gpu, envs=envs, name=name, cold=t0 - t_sent, first_it=(pts[0][0] - t0) if pts else None,
                sps=sorted(steady)[len(steady) // 2] if steady else None, steps=pts[-1][1] if pts else 0,
                rc=p.returncode, tail="".join(tail) if not steady else "")


@app.local_entrypoint()
def main(gpus: str = "L4,A10,L40S,A100-40GB,RTX-PRO-6000,H100", minutes: float = 6.0, envs: str = "4096"):
    jobs = [(g, int(e)) for g in gpus.split(",") for e in envs.split(",")]
    calls = [bench.with_options(gpu=g).spawn(g, minutes, e, time.time()) for g, e in jobs]
    print(f"{'gpu':14}{'envs':>6}{'cold s':>8}{'1st it s':>9}{'sps':>9}{'$/h':>6}{'$/100M':>8}  device")
    for c in calls:
        while True:
            try:
                r = c.get(timeout=30)
                break
            except (TimeoutError, ConnectionError):
                pass
        sps = r["sps"] or 0
        cost = RATE[r["gpu"]] / 3600 * 1e8 / sps if sps else float("nan")
        print(f"{r['gpu']:14}{r['envs']:>6}{r['cold']:>8.0f}{(r['first_it'] or 0):>9.0f}{sps:>9.0f}{RATE[r['gpu']]:>6.2f}{cost:>8.2f}  {r['name']}")
        if r["tail"]:
            print(r["tail"])

"""Run training sweeps on Modal: each job trains, then writes its evaluation table (marl/eval/bots.py) to the runs volume.

    modal deploy marl/cloud/run.py                       # snapshot of the repo: redeploy after code changes
    python -m marl.cloud.run marl/cloud/sweeps/ablations.txt   # lines: name | gpu | marl.train flags [| noeval]; jobs outlive this client
    python -m marl.cloud.run --crossplay a,b,c out       # head-to-head round robin of finished runs
    modal volume get marl-runs ablate runs/              # fetch tables and logs (models: marl/<name>/model.pt)
"""
import subprocess

import modal

from marl.cloud.common import cache, image, runs

app = modal.App("marl-ablate", image=image)
VOL = {"/root/app/runs": runs, "/cache": cache}


def sh(cmd, log):
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, cwd="/root/app", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="")
            f.write(line)
            f.flush()
        return p.wait()


@app.function(gpu="L4", cpu=2, memory=8192, timeout=6 * 3600, volumes=VOL)
def train_eval(name: str, flags: str, rules: str = "standard", evaluate: bool = True):
    import os
    import threading
    os.makedirs("/root/app/runs/ablate", exist_ok=True)
    log = f"/root/app/runs/ablate/{name}.log"
    done = threading.Event()

    def keep():  # long runs: checkpoints and logs reach the volume every 10 min, so a crash or timeout loses little
        while not done.wait(600):
            runs.commit()
    threading.Thread(target=keep, daemon=True).start()
    rc = sh(["python", "-m", "marl.train", "--run-name", name, *flags.split()], log)
    done.set()
    cache.commit()
    runs.commit()
    if rc == 0 and evaluate:
        sh(["python", "-m", "marl.eval.bots", "--rules", rules, "--ref", "REFERENCE=/root/ref/reference.pt",
            "--out", f"runs/ablate/{name}.csv", f"{name}=runs/marl/{name}/model.pt"], log)
    runs.commit()
    return name, rc


@app.function(gpu="L4", cpu=2, memory=8192, timeout=3 * 3600, volumes=VOL)
def crossplay(names: str, out: str, rules: str = "standard", games: int = 256):
    runs.reload()
    teams = " ".join(f"{n}=runs/marl/{n}/model.pt" for n in names.split(","))
    sh(["python", "-m", "marl.eval.crossplay", "--rules", rules, "--games", str(games), "--out", f"runs/ablate/{out}.csv",
        *teams.split()], f"/root/app/runs/ablate/{out}.log")
    runs.commit()


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "--crossplay":
        print(modal.Function.from_name("marl-ablate", "crossplay").spawn(sys.argv[2], sys.argv[3]).object_id)
    else:
        fn = modal.Function.from_name("marl-ablate", "train_eval")
        for line in open(sys.argv[1]):
            if line.strip() and not line.startswith("#"):
                name, gpu, flags, *opt = (x.strip() for x in line.split("|"))  # optional 4th field: noeval
                big = {"cpu": 8, "memory": 16384} if gpu.startswith(("H", "A100", "L40")) else {}
                print(name, gpu, fn.with_options(gpu=gpu, **big).spawn(name, flags, evaluate="noeval" not in opt).object_id)

"""Shared Modal image and volumes for cloud training (marl/cloud/run.py, marl/cloud/bench.py). The league winner,
docs/logs/teams/motor_500m, is baked in as the reference team that finished runs are measured against."""
import modal

RATE = {"T4": 0.54, "L4": 0.74, "A10": 0.99, "L40S": 1.99, "A100-40GB": 2.19, "A100-80GB": 2.69,
        "RTX-PRO-6000": 3.39, "H100": 4.29, "H200": 4.99}  # $/h

image = (modal.Image.debian_slim(python_version="3.13").apt_install("build-essential")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu126")
         .pip_install("numpy", "pygame", "pydantic", "gymnasium>=1.0.0", "pettingzoo>=1.24.0", "tensorboard")
         .env({"SDL_VIDEODRIVER": "dummy", "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/root/app",
               "TORCHINDUCTOR_CACHE_DIR": "/cache/inductor", "TRITON_CACHE_DIR": "/cache/triton"})
         .add_local_file("docs/logs/teams/motor_500m/model.pt", "/root/ref/reference.pt", copy=True)
         .add_local_dir(".", "/root/app", copy=True,  # baked in: a code change rebuilds the layer (a mount was reused stale)
                        ignore=["runs", ".venv", ".git", "modules", "docs", "logs", "**/__pycache__"]))
runs = modal.Volume.from_name("marl-runs", create_if_missing=True)
cache = modal.Volume.from_name("marl-cache", create_if_missing=True)

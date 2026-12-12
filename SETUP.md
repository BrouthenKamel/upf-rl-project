# Setup

Python 3.10+ and [uv](https://docs.astral.sh/uv/) (or plain `pip`).

```bash
uv venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"         # the package, plus pytest
```

For GPU training install a CUDA build of PyTorch (the batched simulator and the league trainer need CUDA for speed; everything also runs on the CPU, slowly):

```bash
uv pip install "torch>=2.4" --index-url https://download.pytorch.org/whl/cu126
```

Optional extras: `.[cloud]` installs [Modal](https://modal.com) for the cloud launcher in `marl/cloud/`. Rendering videos needs `ffmpeg` on the PATH.

Check the install:

```bash
python -m pytest tests/ -q
python -m env.simulation --red pro_possession --blue pro_press --rules real6   # opens a window
```

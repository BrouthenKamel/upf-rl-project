#!/usr/bin/env bash
# Rebuild docs/site/figs: the paper's plots in the slides' fonts, the slide-only plots, and (unless --no-games) the custom visuals
# from recorded games (viz.py, CPU only).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p figs
python ../report/figures.py --slides
python figures.py
if [[ "${1:-}" != "--no-games" ]]; then
  CUDA_VISIBLE_DEVICES="" python viz.py
fi
ls -la figs

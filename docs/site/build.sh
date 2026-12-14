#!/usr/bin/env bash
# Rebuild docs/site/figs: the paper's figures as SVG, the slide-only plots, and (unless --no-games) the custom visuals
# from recorded games (viz.py, CPU only). Rerun after python docs/paper/figures.py.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p figs
for f in fig_learning fig_head_to_head fig_ablations fig_long_training; do
  pdftocairo -svg "../paper/figs/$f.pdf" "figs/$f.svg"
done
python figures.py
if [[ "${1:-}" != "--no-games" ]]; then
  CUDA_VISIBLE_DEVICES="" python viz.py
fi
ls -la figs

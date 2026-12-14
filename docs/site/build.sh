#!/usr/bin/env bash
# The paper's figures as SVG for the slides site (docs/site/figs); rerun after python docs/paper/figures.py.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p figs
for f in fig_learning fig_head_to_head fig_ablations fig_long_training; do
  pdftocairo -svg "../paper/figs/$f.pdf" "figs/$f.svg"
done
ls -la figs

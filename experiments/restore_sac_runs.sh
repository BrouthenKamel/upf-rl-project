#!/usr/bin/env bash
# The striker experiments start from the published SAC runs of the first report: the keeper policies sac/final_s0..s2
# (warm starts) and the defender striker sac/tr_s0 (S0 of self-play, "before" in the slides). They were in
# docs/logs/sac until #4 removed them; this copies them from git history into runs/sac/.
#
# Usage (from the repo root):  bash experiments/restore_sac_runs.sh
set -euo pipefail
mkdir -p runs
git archive 20c1f26 docs/logs/sac | tar -x --strip-components=2 -C runs
ls runs/sac | grep -E "^(final|tr)_s"

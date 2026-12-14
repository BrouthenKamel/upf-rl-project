#!/usr/bin/env bash
# defender: SAC from scratch vs warm-started from keeper, same budget (1.5M steps), 3 seeds each.
# Warm-start seed i starts from keeper policy sac/final_s{i}, so the starting policy varies too.
# Same hyperparameters as the published runs sac/def_s0 and sac/tr_s*; only init/alpha/actor-delay differ.
#
# Usage (from the repo root; uses .venv if present):  bash experiments/defender_seeds.sh
# Needs runs/sac/{final_s*, tr_s0}: bash experiments/restore_sac_runs.sh
# Finished runs (those with a final model.pt) are skipped, so the script can be re-run after an interruption.
set -euo pipefail

PY=.venv/bin/python
[[ -x $PY ]] || PY=python
STEPS=1500000
COMMON=(--env-id defender --total-timesteps "$STEPS" --n-step 3 --utd 0.5 --batch-size 512 --eval-every 50000)

run() {
  local name=$1; shift
  if [[ -f runs/sac/$name/model.pt ]]; then
    echo "== $name already finished, skipping"
    return
  fi
  echo "== $name  ($(date +%H:%M))"
  "$PY" -m rl.sac.train "${COMMON[@]}" --run-name "$name" "$@"
}

for seed in 0 1 2; do
  run "eq_scratch_s$seed" --seed "$seed"
  run "eq_warm_s$seed" --seed "$seed" --init "runs/sac/final_s$seed/model.pt" --actor-delay 50000 --alpha 0.01
done

# Held-out evaluation of the final checkpoints (300 episodes, as in the report's defender table).
"$PY" -m rl.analysis.final_eval --runs runs/sac/eq_scratch_s* runs/sac/eq_warm_s* \
  --checkpoint model.pt --episodes 300 --out runs/defender_seeds_eval.csv

#!/usr/bin/env bash
# defender, progressive difficulty by task, inside the same budget as from scratch (1.5M steps in total):
#   stage 1: KEEPER_STEPS on `keeper` from scratch (striker vs keeper, no defender)
#   stage 2: the rest on `defender`, warm-started from stage 1 exactly like eq_warm_s* (padded transfer:
#            the new defender inputs start with zero weights, so the policy first plays as if it were not there)
# eq_warm_s* start from keepers trained for 3M steps (docs/logs/sac/final_s*), 4.5M steps in total; this asks
# whether a short keeper stage is enough. 3 seeds, compared with eq_scratch_s* and eq_warm_s*.
#
# Why not change the defender inside one run (defender_curriculum.sh)? Because the policy reads the defender's
# position: with the defender benched in a corner it learned the keeper task (~90%) but scored 0% once the
# defender played; with the transfer the defender inputs are ignored at first, which is what made eq_warm work.
#
# Usage (from the repo root; uses .venv if present):  bash experiments/defender_staged.sh
# Finished runs (those with a final model.pt) are skipped, so the script can be re-run after an interruption.
set -euo pipefail

PY=.venv/bin/python
[[ -x $PY ]] || PY=python
TOTAL=${TOTAL:-1500000}
KEEPER_STEPS=${KEEPER_STEPS:-500000}
PREFIX=${PREFIX:-eq_stage}
SEEDS=${SEEDS:-0 1 2}
EPISODES=${EPISODES:-300}
COMMON=(--n-step 3 --utd 0.5 --batch-size 512 --eval-every 50000)

run() {
  local name=$1; shift
  if [[ -f runs/sac/$name/model.pt ]]; then
    echo "== $name already finished, skipping"
    return
  fi
  echo "== $name  ($(date +%H:%M))"
  "$PY" -m rl.sac.train "${COMMON[@]}" --run-name "$name" "$@"
}

for seed in $SEEDS; do
  run "${PREFIX}_keeper_s$seed" --env-id keeper --total-timesteps "$KEEPER_STEPS" --seed "$seed"
  run "${PREFIX}_s$seed" --env-id defender --total-timesteps $((TOTAL - KEEPER_STEPS)) --seed "$seed" \
    --init "runs/sac/${PREFIX}_keeper_s$seed/model.pt" --actor-delay 50000 --alpha 0.01
done

# Held-out evaluation of the final defender checkpoints (normal task).
"$PY" -m rl.analysis.final_eval --runs runs/sac/"${PREFIX}"_s* \
  --checkpoint model.pt --episodes "$EPISODES" --out "runs/${PREFIX}_eval.csv"

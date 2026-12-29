#!/usr/bin/env bash
# Follow-up to d2noise_followup.sh, where noiseonly (from S2, only the scripted defender, noise on what the striker
# sees of the defender) scored 29% against D2 without ever seeing it. Three runs in parallel, all from S2:
#   noiseonly_s1, noiseonly_s2  the same recipe with seeds 1 and 2
#   nonoise                     the same recipe without the noise (the control: is it the noise, or just more
#                               training from S2 against the scripted defender at random speeds?)
# Then every striker against every defender (runs/noiseonly_eval.csv).
#
# Usage (from the repo root; uses .venv if present):  bash experiments/noiseonly_followup.sh
# Needs runs/sac/{spm5_str_r2, spm5_def_r1..r3, spm4_def_r2..r3, noiseonly}. Finished runs are skipped.
set -euo pipefail

PY=.venv/bin/python
[[ -x $PY ]] || PY=python
STEPS=${STEPS:-2000000}
NOISE=${NOISE:-0.2}
EVAL_EPISODES=${EVAL_EPISODES:-100}
SPEEDS='"defender_speed_range": [0, 0.85]'
COMMON=(--env-id defender --total-timesteps "$STEPS" --n-step 3 --utd 0.5 --batch-size 512 --eval-every 50000
        --init runs/sac/spm5_str_r2/model.pt --actor-delay 50000 --alpha 0.01 --eval-env-kwargs '{}')

run() {
  local name=$1; shift
  if [[ -f runs/sac/$name/model.pt ]]; then
    echo "== $name already finished, skipping"
    return
  fi
  echo "== $name  ($(date +%H:%M))"
  "$PY" -m rl.sac.train "${COMMON[@]}" --run-name "$name" "$@" > "runs/$name.log" 2>&1
  echo "== $name done ($(date +%H:%M))"
}

pids=()
for seed in 1 2; do
  run "noiseonly_s$seed" --seed "$seed" --env-kwargs "{$SPEEDS, \"defender_obs_noise\": $NOISE}" &
  pids+=($!)
done
run nonoise --seed 0 --env-kwargs "{$SPEEDS}" &
pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done  # stops here (set -e) if a run failed; its log is runs/<name>.log

"$PY" experiments/cross_eval.py --out runs/noiseonly_eval.csv --episodes "$EVAL_EPISODES" \
  --strikers S2=runs/sac/spm5_str_r2 nonoise=runs/sac/nonoise noiseonly=runs/sac/noiseonly \
             noiseonly_s1=runs/sac/noiseonly_s1 noiseonly_s2=runs/sac/noiseonly_s2 \
  --defenders D1=runs/sac/spm5_def_r1 D2=runs/sac/spm5_def_r2 D3=runs/sac/spm5_def_r3 \
              spm4_D2=runs/sac/spm4_def_r2 spm4_D3=runs/sac/spm4_def_r3

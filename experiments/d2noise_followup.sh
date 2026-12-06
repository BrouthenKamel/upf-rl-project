#!/usr/bin/env bash
# Follow-up to d2_attempts.sh, where d2noise (noise on what the striker sees of the defender) went from 6% to 43%
# against D2 and also beat the defenders it never trained against. Three runs in parallel, all from S2:
#   d2noise_s1, d2noise_s2  the same recipe with seeds 1 and 2 (is it the noise or luck?)
#   noiseonly               the noise without D2: only the scripted defender, speed in [0, 0.85]. If it also beats
#                           D2, the noise alone protects against defenders the striker has never seen.
# Then every striker against every defender (runs/d2noise_eval.csv).
#
# Usage (from the repo root; uses .venv if present):  bash experiments/d2noise_followup.sh
# Needs runs/sac/{spm5_str_r2, spm5_def_r1..r3, spm4_def_r2..r3, d2noise}. Finished runs are skipped.
set -euo pipefail

PY=.venv/bin/python
[[ -x $PY ]] || PY=python
STEPS=${STEPS:-2000000}
NOISE=${NOISE:-0.2}
EVAL_EPISODES=${EVAL_EPISODES:-100}
OPPONENTS='"defender_run": ["runs/sac/spm5_def_r2"], "scripted_share": 0.5, "defender_speed_range": [0, 0.85]'
COMMON=(--env-id defender --total-timesteps "$STEPS" --n-step 3 --utd 0.5 --batch-size 512 --eval-every 50000
        --init runs/sac/spm5_str_r2/model.pt --actor-delay 50000 --alpha 0.01)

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
  run "d2noise_s$seed" --seed "$seed" --env-kwargs "{$OPPONENTS, \"defender_obs_noise\": $NOISE}" \
      --eval-env-kwargs "{$OPPONENTS}" &
  pids+=($!)
done
# validation without D2 either, so D2 stays completely unseen
run noiseonly --seed 0 --env-kwargs "{\"defender_speed_range\": [0, 0.85], \"defender_obs_noise\": $NOISE}" \
    --eval-env-kwargs '{}' &
pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done  # stops here (set -e) if a run failed; its log is runs/<name>.log

"$PY" experiments/cross_eval.py --out runs/d2noise_eval.csv --episodes "$EVAL_EPISODES" \
  --strikers S2=runs/sac/spm5_str_r2 d2noise=runs/sac/d2noise d2noise_s1=runs/sac/d2noise_s1 \
             d2noise_s2=runs/sac/d2noise_s2 noiseonly=runs/sac/noiseonly \
  --defenders D1=runs/sac/spm5_def_r1 D2=runs/sac/spm5_def_r2 D3=runs/sac/spm5_def_r3 \
              spm4_D2=runs/sac/spm4_def_r2 spm4_D3=runs/sac/spm4_def_r3

#!/usr/bin/env bash
# Beat D2 (runs/sac/spm5_def_r2), the self-play defender that every striker scores <= 10% against, even when it is
# slowed to half speed: the striker stays ~9 m from the ball and D2 takes it first. Training directly against it
# (d2only: half of the episodes vs D2, from S2 = spm5_str_r2) did not help (1%). Two changes to that recipe,
# run in parallel, both from S2 against the same opponents (D2 in half of the episodes, the scripted defender with
# speed in [0, 0.85] in the other half):
#   d2ent    more exploration: d2only's temperature fell to ~0.0025; target entropy 0 instead of -5 keeps it higher.
#   d2noise  noise (std NOISE) on what the striker sees of the defender, so it cannot rely on the exact details
#            that D2 exploits. Validation is without noise.
# Then every striker is evaluated against every defender (runs/d2_eval.csv).
#
# Usage (from the repo root; uses .venv if present):  bash experiments/d2_attempts.sh
# Needs runs/sac/{spm5_str_r2, spm5_def_r1..r3, spm4_def_r2..r3, d2only}. Finished runs are skipped.
set -euo pipefail

PY=.venv/bin/python
[[ -x $PY ]] || PY=python
STEPS=${STEPS:-2000000}
NOISE=${NOISE:-0.2}
EVAL_EPISODES=${EVAL_EPISODES:-100}
OPPONENTS='"defender_run": ["runs/sac/spm5_def_r2"], "scripted_share": 0.5, "defender_speed_range": [0, 0.85]'
COMMON=(--env-id defender --total-timesteps "$STEPS" --n-step 3 --utd 0.5 --batch-size 512 --eval-every 50000
        --seed 0 --init runs/sac/spm5_str_r2/model.pt --actor-delay 50000 --alpha 0.01
        --eval-env-kwargs "{$OPPONENTS}")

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

run d2ent --env-kwargs "{$OPPONENTS}" --target-entropy-scale 0 &
ent=$!
run d2noise --env-kwargs "{$OPPONENTS, \"defender_obs_noise\": $NOISE}" &
noise=$!
wait $ent  # stops here (set -e) if a run failed; its log is runs/<name>.log
wait $noise

"$PY" experiments/cross_eval.py --out runs/d2_eval.csv --episodes "$EVAL_EPISODES" \
  --strikers S2=runs/sac/spm5_str_r2 d2only=runs/sac/d2only d2ent=runs/sac/d2ent d2noise=runs/sac/d2noise \
  --defenders D1=runs/sac/spm5_def_r1 D2=runs/sac/spm5_def_r2 D3=runs/sac/spm5_def_r3 \
              spm4_D2=runs/sac/spm4_def_r2 spm4_D3=runs/sac/spm4_def_r3

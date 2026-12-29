#!/usr/bin/env bash
# defender, self-play by turns: the defender and the striker take turns to learn against a frozen copy of the other.
#   round k:  defender D_k learns against striker S_(k-1)   (`defend` task; D_1 from scratch, then from D_(k-1))
#             striker  S_k learns against defender D_k      (`defender` task with defender_run; from S_(k-1))
# S_0 is the published striker sac/tr_s0 (trained against the scripted defender), or START_STRIKER.
# Then every striker is evaluated against every defender (experiments/selfplay_eval.py).
#
# Usage (from the repo root; uses .venv if present):  bash experiments/defender_selfplay.sh
# Needs runs/sac/{final_s*, tr_s0}: bash experiments/restore_sac_runs.sh
# ROUNDS, STEPS (per phase) and PREFIX (run names) can be overridden, e.g. for a quick test:
#   ROUNDS=1 STEPS=12000 PREFIX=test_sp bash experiments/defender_selfplay.sh
# MIX=1: the striker S_k plays half of its episodes against the scripted defender and the other half against
# D_1..D_k (one at random per episode) instead of only against D_k, so that it keeps scoring some goals and does
# not forget the scripted defender. Without it (prefix sp) the strikers collapsed to ~0% against everyone.
#   MIX=1 PREFIX=spm bash experiments/defender_selfplay.sh
# DEF_STEPS / STR_STEPS give each side its own budget (default STEPS). The defenders stop the strikers within a
# few thousand steps, while the strikers were still improving at the end of 300k (spm), so the striker gets more:
#   MIX=1 PREFIX=spm2 DEF_STEPS=150000 STR_STEPS=1000000 bash experiments/defender_selfplay.sh
# SCRIPTED_SPEEDS (with MIX=1) draws the scripted defender's speed in that range every episode, e.g. "[0, 0.85]",
# so the striker keeps facing slow and standing defenders too (see rob2 in defender_curriculum.sh):
#   MIX=1 PREFIX=spm4 START_STRIKER=runs/sac/rob2_s1 SCRIPTED_SPEEDS="[0, 0.85]" DEF_STEPS=150000 \
#     STR_STEPS=1000000 bash experiments/defender_selfplay.sh
# Finished runs (those with a final model.pt) are skipped, so the script can be re-run after an interruption.
set -euo pipefail

PY=.venv/bin/python
[[ -x $PY ]] || PY=python
ROUNDS=${ROUNDS:-3}
STEPS=${STEPS:-300000}
DEF_STEPS=${DEF_STEPS:-$STEPS}
STR_STEPS=${STR_STEPS:-$STEPS}
PREFIX=${PREFIX:-sp}
EVAL_EPISODES=${EVAL_EPISODES:-100}
MIX=${MIX:-0}
START_STRIKER=${START_STRIKER:-runs/sac/tr_s0}
SCRIPTED_SPEEDS=${SCRIPTED_SPEEDS:-}
COMMON=(--n-step 3 --utd 0.5 --batch-size 512 --eval-every 50000 --seed 0)
WARM=(--actor-delay 50000 --alpha 0.01)  # as in the published warm starts: train the new critic first

run() {
  local name=$1; shift
  if [[ -f runs/sac/$name/model.pt ]]; then
    echo "== $name already finished, skipping"
    return
  fi
  echo "== $name  ($(date +%H:%M))"
  "$PY" -m rl.sac.train "${COMMON[@]}" --run-name "$name" "$@"
}

striker=$START_STRIKER
defender=""
pool=""  # all defenders trained so far, as a JSON list body: "runs/sac/..._def_r1", "runs/sac/..._def_r2"
for ((k = 1; k <= ROUNDS; k++)); do
  init=()
  [[ -n $defender ]] && init=(--init "$defender/model.pt" "${WARM[@]}")
  run "${PREFIX}_def_r$k" --total-timesteps "$DEF_STEPS" --env-id defend --env-kwargs "{\"striker_run\": \"$striker\"}" "${init[@]}"
  defender=runs/sac/${PREFIX}_def_r$k
  pool+="${pool:+, }\"$defender\""

  if ((MIX)); then
    opponents="{\"defender_run\": [$pool], \"scripted_share\": 0.5${SCRIPTED_SPEEDS:+, \"defender_speed_range\": $SCRIPTED_SPEEDS}}"
  else
    opponents="{\"defender_run\": \"$defender\"}"
  fi
  run "${PREFIX}_str_r$k" --total-timesteps "$STR_STEPS" --env-id defender --env-kwargs "$opponents" \
    --init "$striker/model.pt" "${WARM[@]}"
  striker=runs/sac/${PREFIX}_str_r$k
done

"$PY" experiments/selfplay_eval.py --prefix "$PREFIX" --rounds "$ROUNDS" --episodes "$EVAL_EPISODES" \
  --start-striker "$START_STRIKER" --out "runs/${PREFIX}_eval.csv"

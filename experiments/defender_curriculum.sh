#!/usr/bin/env bash
# defender: SAC from scratch with progressive difficulty, 3 seeds. Same budget and hyperparameters as
# eq_scratch_s* in defender_seeds.sh, so the curriculum is the only difference.
# Evaluation always uses the normal task (defender always playing, speed 0.85).
#
# Two versions (KNOB = what gets harder):
#   speed    (default, runs eq_curr_s*):  defender speed 0 -> 0.3 -> 0.6 -> 0.85.
#            It never left level 0: a defender standing still goal-side of the ball is a wall, harder than
#            a moving one, so the striker never reached the threshold.
#   presence (runs eq_pres_s*):  share of episodes in which the defender plays 0 -> 0.25 -> 0.5 -> 0.75 -> 1;
#            otherwise it waits in a corner out of play, so the striker first learns the keeper task.
#      PREFIX=eq_pres KNOB=presence LEVELS="0 0.25 0.5 0.75 1" THRESHOLD=0.5 bash experiments/defender_curriculum.sh
#            It learned the keeper task (~90%) but scored 0% with the defender: the policy reads where the defender
#            is, and a defender always parked in the same corner taught it a separate "no defender" mode.
#
# INIT starts from a trained striker (warm start, as eq_warm_s*) instead of from scratch. Used to make a striker
# robust to defenders that barely move: eq_warm_s1 scores 82% down to speed 0.4, 70% at 0.25, 50% at 0.1 and 2%
# at 0, and the self-play defenders exploit exactly that. So here the levels go DOWN, towards a standing defender:
#      PREFIX=rob INIT=runs/sac/eq_warm_s1/model.pt SEEDS=1 LEVELS="0.25 0.1 0.05 0.025 0" THRESHOLD=0.6 \
#        bash experiments/defender_curriculum.sh
#   rob_s1 learned to beat the standing defender (95%) but forgot the normal one (0% at 0.85): each level replaced
#   the previous one. KNOB=min_speed widens the range instead (speed drawn in [level, 0.85] every episode):
#      PREFIX=rob2 KNOB=min_speed INIT=runs/sac/eq_warm_s1/model.pt SEEDS=1 LEVELS="0.25 0.1 0.05 0.025 0" \
#        THRESHOLD=0.6 bash experiments/defender_curriculum.sh
#
# Usage (from the repo root; uses .venv if present):  bash experiments/defender_curriculum.sh
# Finished runs (those with a final model.pt) are skipped, so the script can be re-run after an interruption.
set -euo pipefail

PY=.venv/bin/python
[[ -x $PY ]] || PY=python
STEPS=${STEPS:-1500000}
PREFIX=${PREFIX:-eq_curr}
KNOB=${KNOB:-speed}
LEVELS=${LEVELS:-0 0.3 0.6 0.85}
THRESHOLD=${THRESHOLD:-0.7}
SEEDS=${SEEDS:-0 1 2}
EPISODES=${EPISODES:-300}
INIT=${INIT:-}
COMMON=(--env-id defender --total-timesteps "$STEPS" --n-step 3 --utd 0.5 --batch-size 512 --eval-every 50000)
# shellcheck disable=SC2206  # LEVELS is a space-separated list on purpose
CURRICULUM=(--curriculum $LEVELS --curriculum-knob "$KNOB" --curriculum-threshold "$THRESHOLD" --curriculum-window 100)
init=()
[[ -n $INIT ]] && init=(--init "$INIT" --actor-delay 50000 --alpha 0.01)  # as in eq_warm_s*

for seed in $SEEDS; do
  name="${PREFIX}_s$seed"
  if [[ -f runs/sac/$name/model.pt ]]; then
    echo "== $name already finished, skipping"
    continue
  fi
  echo "== $name  ($(date +%H:%M))"
  "$PY" -m rl.sac.train "${COMMON[@]}" "${CURRICULUM[@]}" "${init[@]}" --seed "$seed" --run-name "$name"
done

# Held-out evaluation of the final checkpoints (normal task).
"$PY" -m rl.analysis.final_eval --runs runs/sac/"${PREFIX}"_s* \
  --checkpoint model.pt --episodes "$EPISODES" --out "runs/${PREFIX}_eval.csv"

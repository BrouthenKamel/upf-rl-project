# R1 (sparse) then R2 (sparse + keeper/spacing/support potentials) under the calibrated `real` rules, 1.5 h each
C="--team-size 4 --rules real --mirror --bots pro_direct,pro_counter,pro_press,rusher,tiki,press,wing --p-bot 0.25 --drills all --p-drill 0.3 --teacher lp --eval-every 20 --eval-games 128 --eval-bot pro_possession --seed 0 --total-steps 1e12 --hours 1.5 --gae-lambda 0.98 --noise-rho 0.82 --proximity 0 --progress 0"
run() { .venv/bin/python -m marl.train --run-name $1 $C ${@:2} > runs/_logs/$1.log 2>&1; echo "$1 exit $? $(date +%H:%M)" >> runs/_logs/real_runs.out; }
run real_r1_sparse
run real_r2_structure --keeper-shaping 1.0 --spacing 1.0 --support-shaping 1.0
touch runs/_logs/real_runs.done

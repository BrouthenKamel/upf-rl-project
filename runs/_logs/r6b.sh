# R6: Run A's recipe (ctrl4_a) + the rules curriculum control -> real, from scratch, 1B steps; auto-resume legs after a crash
END=$1; name=real_r6_curriculum; i=1; ia="--init runs/marl/init_real_r6_curriculum_r0.pt --continue-step"
C="--team-size 4 --rules control --anneal-to real --alpha-start 100e6 --alpha-end 600e6 --alpha-force 800e6 --alpha-gate 0.0 --pass-reward 1.0 --spacing 1.0 --keeper-shaping 1.0 --mirror --shot-shaping 2.0 --shaping-gamma 1.0 --bots rusher,wall,passer,tiki,press,block,wing --p-bot 0.2 --drills all --p-drill 0.15 --teacher lp --eval-every 20 --eval-games 128 --eval-bot pro_possession --total-steps 1e9"
while [ $(date +%s) -lt $((END - 600)) ]; do
  n=${name}_r$i
  h=$(awk -v e=$END -v t=$(date +%s) 'BEGIN{print (e-t)/3600}')
  .venv/bin/python -m marl.train --run-name $n --hours $h --seed $i $C $ia > runs/_logs/$n.log 2>&1
  echo "$n exited $? $(date +%H:%M)" >> runs/_logs/$name.out
  [ -f runs/marl/$n/model.pt ] && cp runs/marl/$n/model.pt runs/marl/init_$n.pt && ia="--init runs/marl/init_$n.pt --continue-step"
  grep -q "step 100[0-9]M\|step 99[0-9]M" runs/_logs/$n.log && break
  i=$((i+1))
done
touch runs/_logs/$name.done

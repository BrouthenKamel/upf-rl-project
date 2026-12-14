# resume long_v4 after crashes until END (epoch s); each leg starts from the last saved model
V4="--goal-width 11 --out-of-bounds --keeper-reach 1 --stamina 1 --bots rusher,wall,passer --p-bot 0.1"
R="--pass-reward 1.0 --spacing 1.0 --keeper-shaping 1.0 --mirror --shot-shaping 2.0"
END=$1; init=$2; i=$3
while [ $(date +%s) -lt $((END - 600)) ]; do
  n=long_v4_r$i; cp $init runs/marl/init_$n.pt
  h=$(awk -v e=$END -v t=$(date +%s) 'BEGIN{print (e-t)/3600}')
  .venv/bin/python -m marl.train --run-name $n --team-size 3 --total-steps 1e12 --hours $h --eval-every 20 --eval-games 128 --seed $i $V4 $R --init runs/marl/init_$n.pt > runs/_logs/$n.log 2>&1
  [ -f runs/marl/$n/model.pt ] && init=runs/marl/$n/model.pt
  echo "$n exited $(date +%H:%M)" >> runs/_logs/queue12.out; i=$((i+1))
done
echo $init > runs/_logs/queue12.final
touch runs/_logs/queue12.done

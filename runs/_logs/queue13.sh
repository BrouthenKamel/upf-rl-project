# auto-resume a run until END (epoch s): each leg starts from the last saved model. args: END INIT(or none) NAME SIZE "FLAGS"
END=$1; init=$2; name=$3; size=$4; flags=$5; i=0
R="--pass-reward 1.0 --spacing 1.0 --keeper-shaping 1.0 --mirror --shot-shaping 2.0"
while [ $(date +%s) -lt $((END - 600)) ]; do
  n=${name}_r$i; ia=""
  [ "$init" != none ] && cp $init runs/marl/init_$n.pt && ia="--init runs/marl/init_$n.pt $([ $i -gt 0 ] && echo --continue-step)"
  h=$(awk -v e=$END -v t=$(date +%s) 'BEGIN{print (e-t)/3600}')
  .venv/bin/python -m marl.train --run-name $n --team-size $size --total-steps 1e12 --hours $h --eval-every 20 --eval-games 128 --seed $i $flags $R $ia > runs/_logs/$n.log 2>&1
  [ -f runs/marl/$n/model.pt ] && init=runs/marl/$n/model.pt
  echo "$n exited $(date +%H:%M)" >> runs/_logs/$name.out; i=$((i+1))
done
echo $init > runs/_logs/$name.final
touch runs/_logs/$name.done

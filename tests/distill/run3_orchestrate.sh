#!/bin/bash
# Unattended: wait for v2 data → sync to trainer → train run 3 (~105 min) → model on the 3 AV2 clips → rebuild Video tab.
KEY=~/.ssh/reality-view.pem; TR=ubuntu@<trainer-ip>; WORKERS="<worker2-ip> <worker3-ip> <worker1-ip>"
REPO=/Users/andrewherndon/dev/projects/headunit/reality-view
SP=/private/tmp/claude-501/-Users-andrewherndon-dev-projects-headunit-reality-view/e997139b-f4aa-4939-9392-aae9aca85204/scratchpad/run3
mkdir -p $SP; LOG=$SP/orchestrate.log; exec >> $LOG 2>&1
echo "$(date) start"
DEADLINE=$(( $(date +%s) + 75*60 ))
while :; do
  t=0; for ip in $WORKERS; do n=$(ssh -o ConnectTimeout=15 -i $KEY ubuntu@$ip 'ls ~/rv/distill/pairs 2>/dev/null | grep -c _valid'); t=$((t+${n:-0})); done
  echo "$(date) $t pairs"; [ $t -ge 4500 ] || [ $(date +%s) -ge $DEADLINE ] && break; sleep 300
done
ssh -i $KEY $TR 'rm -rf ~/rv/data3 && mkdir -p ~/rv/data3/pairs'
for ip in $WORKERS; do
  ssh -i $KEY ubuntu@$ip 'cd ~/rv/distill/pairs && ls *_valid.png | sed "s/_valid.png//" > /tmp/done.txt && sed "s/$/_in.png/;p;s/_in.png/_gt.png/;p;s/_gt.png/_hole.png/;p;s/_hole.png/_valid.png/" /tmp/done.txt | sort -u > /tmp/files.txt && tar cf /tmp/p3.tar -T /tmp/files.txt'
  scp -3 -q -i $KEY ubuntu@$ip:/tmp/p3.tar $TR:/tmp/p3_$ip.tar
done
ssh -i $KEY $TR 'cd ~/rv/data3/pairs && for t in /tmp/p3_*.tar; do tar xf $t; done; echo synced $(ls | grep -c _valid) pairs from $(ls | grep _valid | cut -c1-8 | sort -u | wc -l) drives'
VAL=$(ssh -i $KEY $TR 'cd ~/rv/data3/pairs && P=$(ls | grep _valid | cut -c1-8 | sort -u); echo $(echo "$P" | sed -n 1p),$(echo "$P" | sed -n "$(( $(echo "$P" | wc -l) / 2 ))p")')
SNAP=$(ssh -i $KEY $TR "cd ~/rv/data3/pairs && a=\$(ls ${VAL%%,*}*_in.png | sed -n 5p); b=\$(ls ${VAL##*,}*_in.png | sed -n 12p); echo \$HOME/rv/yard_chase_in.png,\$HOME/rv/data3/pairs/\$a,\$HOME/rv/data3/pairs/\$b")
echo "$(date) val=$VAL snap=$SNAP"
ssh -i $KEY $TR "cd ~/Fixer/src && PATH=/opt/pytorch/bin:\$PATH ~/fixerenv/bin/python ~/rv/train_fixer.py --pairs ~/rv/data3/pairs --out ~/rv/ft3 --minutes 105 --bs 2 --lr 2e-6 --val_logs $VAL --snap $SNAP > ~/rv/ft3.log 2>&1; tail -3 ~/rv/ft3.log"
echo "$(date) training finished"
ssh -i $KEY $TR 'cd ~/Fixer/src; for k in 1 2 3; do d=~/rv/clips/v2clip$k; [ -d $d/frames ] || continue; for m in independent temporal; do MODE=$m PATH=/opt/pytorch/bin:$PATH ~/fixerenv/bin/python ~/rv/temporal_infer.py $d ~/rv/ft3/fixer_ft.pkl $d/ft3_$m 0.5 2>&1 | grep flicker; done; cp $d/ft3_independent/score.txt $d/score_ind.txt; cp $d/ft3_temporal/score.txt $d/score_tmp.txt; rm -rf $d/independent $d/temporal; mv $d/ft3_independent $d/independent; mv $d/ft3_temporal $d/temporal; done; cd ~/rv/clips && tar cf /tmp/v3out.tar v2clip*/frames/*_in.png v2clip*/independent/*.png v2clip*/temporal/*.png v2clip*/poses.json v2clip*/score_*.txt; cp ~/rv/ft3/snap_*.jpg /tmp/ 2>/dev/null; ls ~/rv/ft3'
mkdir -p $SP/vid && scp -q -i $KEY $TR:/tmp/v3out.tar $SP/vid/ && (cd $SP/vid && tar xf v3out.tar)
scp -q -i $KEY "$TR:rv/ft3/snap_*.jpg" $SP/ 2>/dev/null; scp -q -i $KEY $TR:rv/ft3.log $SP/
cp -R $(dirname $SP)/vid2/carla_run1 $SP/vid/ 2>/dev/null
cd $REPO && sed -i '' 's/Model: one-step fine-tuned Fixer (run 2, "/Model: one-step fine-tuned Fixer (run 3, "/; s/trained on the OLD, misregistered renders)/trained on the corrected renders, moving objects masked)/' tests/t4/viewer/build_video.py
rm -rf tests/t4/viewer/video && .venv/bin/python tests/t4/viewer/build_video.py $SP/vid
echo "$(date) ALL DONE"

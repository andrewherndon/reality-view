#!/bin/bash
# Runs ON the trainer (nohup): train run 3 on the corrected pairs, then the model on the 3 AV2 clips. No laptop needed.
cd ~/rv/data3/pairs; P=$(ls | grep _valid | cut -c1-8 | sort -u); VAL=$(echo "$P" | sed -n 1p),$(echo "$P" | sed -n 30p)
a=$(ls ${VAL%%,*}*_in.png | sed -n 5p); b=$(ls ${VAL##*,}*_in.png | sed -n 12p)
SNAP=$HOME/rv/yard_chase_in.png,$HOME/rv/data3/pairs/$a,$HOME/rv/data3/pairs/$b
cd ~/Fixer/src
PATH=/opt/pytorch/bin:$PATH ~/fixerenv/bin/python ~/rv/train_fixer.py --pairs ~/rv/data3/pairs --out ~/rv/ft3 --minutes ${MIN:-55} --bs 2 --lr 2e-6 --val_logs $VAL --snap $SNAP > ~/rv/ft3.log 2>&1
for k in 1 2 3; do d=~/rv/clips/v2clip$k; [ -d $d/frames ] || continue
  for m in independent temporal; do MODE=$m PATH=/opt/pytorch/bin:$PATH ~/fixerenv/bin/python ~/rv/temporal_infer.py $d ~/rv/ft3/fixer_ft.pkl $d/ft3_$m 0.5 2>&1 | grep flicker >> ~/rv/ft3.log; done
done
echo RUN3_ALL_DONE >> ~/rv/ft3.log

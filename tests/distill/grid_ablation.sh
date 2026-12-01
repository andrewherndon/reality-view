#!/bin/bash
# grid_ablation.sh <tag> <extra args...>: short run (55 min) from the ORIGINAL Fixer → grid score + fill quality at end
T=$1; shift; cd ~/Fixer/src
PATH=/opt/pytorch/bin:$PATH $HOME/fixerenv/bin/python $HOME/rv/train_fixer.py --pairs $HOME/rv/data3/pairs --out $HOME/rv/grid_$T --tag "grid $T" \
  --target _gt --prefill blur --full_frame --accum 4 --lr 2e-5 --warmup 200 --lambda_gram 0 --lambda_gan 0 \
  --steps 900 --max_hours 0.9 --eval_every 900 --ckpt_every 900 --n_val 120 --n_train_eval 20 --no_stop_rules \
  --val_logs 00a6ffc1,0b1b993a --carla_exam $HOME/rv/c5/exam_da3 --carla_exam_rec $HOME/rv/c5/exam "$@" > $HOME/rv/grid_$T.out 2>&1

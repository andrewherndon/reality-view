#!/bin/bash
# launch_arm.sh <A|B>: overnight arm on this box (nohup; no laptop needed). Identical except the target.
ARM=$1; T=_gt; X=""
[ "$ARM" = B ] && T=_gta && X="--use_trust"
cd ~/Fixer/src
nohup env PATH=/opt/pytorch/bin:$PATH $HOME/fixerenv/bin/python $HOME/rv/train_fixer.py \
  --pairs $HOME/rv/data3/pairs --out $HOME/rv/arm$ARM --tag "arm$ARM $(date -u +%FT%TZ)" \
  --target $T $X --prefill blur --full_frame --accum 4 --train_decoder --lr 2e-5 --warmup 250 \
  --lambda_l2 1.0 --lambda_lpips 1.0 --lambda_gram 0 --lambda_gan 0.1 --gan_start 1000 \
  --steps 8000 --max_hours 8 --eval_every 1000 --ckpt_every 1000 \
  --val_logs 00a6ffc1,0b1b993a --carla_bench $HOME/rv/carla/bench1 --carla_run $HOME/rv/carla/run1 \
  --snap $HOME/rv/yard_chase_in.png > $HOME/rv/arm$ARM.out 2>&1 &
echo "arm $ARM launched"

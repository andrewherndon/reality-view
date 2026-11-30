#!/bin/bash
# On the trainer: run 5 — start from arm A step 1,000 (steadiest), mix AV2 (old + v3) with CARLA chase-view pairs,
# ~1/3 temporal samples (holes pre-filled with the degraded warped previous true frame), no GAN, CARLA Town10 exam.
cd ~/Fixer/src
nohup env PATH=/opt/pytorch/bin:$PATH $HOME/fixerenv/bin/python $HOME/rv/train_fixer.py \
  --pairs $HOME/rv/data3/pairs --pairs_w 0.25 --extra $HOME/rv/data_v3:0.35,$HOME/rv/c5/train_pairs:0.40 --p_temporal 0.8 \
  --init $HOME/rv/armA/ckpt_01000.pkl --out $HOME/rv/run5 --tag "run5 $(date -u +%FT%TZ)" \
  --target _gt --prefill blur --full_frame --accum 4 --train_decoder --lr 1e-5 --warmup 200 \
  --lambda_l2 1.0 --lambda_lpips 1.0 --lambda_gram 0 --lambda_gan 0 \
  --steps 7000 --max_hours 8 --eval_every 1000 --ckpt_every 1000 \
  --val_logs 00a6ffc1,0b1b993a --carla_bench $HOME/rv/carla/bench1 --carla_run $HOME/rv/carla/run1 --carla_every 4 \
  --carla_exam $HOME/rv/c5/exam_da3 --carla_exam_rec $HOME/rv/c5/exam \
  --snap $HOME/rv/yard_chase_in.png > $HOME/rv/run5.out 2>&1 &
echo "run5 launched"

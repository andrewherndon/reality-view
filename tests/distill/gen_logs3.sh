#!/bin/bash
# gen_logs3.sh <first> <count>: v3 pairs (lidar padding fix, ≤2 s gap, 2–10 m, 20 sources/drive) → ~/rv/distill/pairs_v3
export PATH=/opt/pytorch/bin:/usr/local/cuda/bin:$PATH
cd ~/rv/distill
aws s3 ls --no-sign-request s3://argoverse/datasets/av2/sensor/train/ | awk '{print $2}' | tr -d / | sed -n "$(($1+1)),$(($1+$2))p" > logs3_$1.txt
for L in $(cat logs3_$1.txt); do python av2_pairs.py train $L pairs_v3 20 2>&1 | grep -E "done|Error|Trace" | sed "s/^/$L /" >> gen3_$1.log; done
echo ALL_DONE >> gen3_$1.log

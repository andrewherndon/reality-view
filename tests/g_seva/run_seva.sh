#!/bin/sh
# Pipeline G (GPU box): SEVA (Stable Virtual Camera 1.1) renders the targets of a scene folder from the 9 posed photos.
#   sh run_seva.sh <cfg> <seed>      → ~/rv/g/work/img2img/yard/... (samples-rgb/*.png), timing in the log
CFG=${1:-3.0}; SEED=${2:-23}
cd ~/stable-virtual-camera && /usr/bin/time -f "wall %e s" ~/sevaenv/bin/python demo.py \
  --data_path ~/rv/g/data --data_items yard --task img2img --num_inputs 9 \
  --H 576 --W 768 --cfg $CFG --seed $SEED \
  --pretrained_model_name_or_path ~/seva_weights --weight_name modelv1.1.safetensors \
  --save_subdir cfg${CFG}_s${SEED} 2>&1 | grep -v -i "warn" | tail -15

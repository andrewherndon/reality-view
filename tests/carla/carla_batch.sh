#!/bin/bash
# carla_batch.sh <out_root> <spec>...   spec = Town:Weather:seed   → record 200 frames, render pairs (DA3), keep going
ROOT=$1; shift; mkdir -p $ROOT/pairs
for spec in "$@"; do IFS=: read T WX S <<< "$spec"; R=$ROOT/rec_${T}_${WX}_${S}
  [ -f $R/poses.json ] || N_NPC=${N_NPC:-100} bash ~/carla/record.sh $R ${FRAMES:-200} $T $S $WX >> $ROOT/batch.log 2>&1
  PATH=/opt/pytorch/bin:/usr/local/cuda/bin:$PATH python ~/rv/carla_pairs.py $R $ROOT/pairs 2 >> $ROOT/batch.log 2>&1
  echo "SPEC_DONE $spec" >> $ROOT/batch.log
done
echo BATCH_DONE >> $ROOT/batch.log

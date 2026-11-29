#!/bin/bash
# record.sh <out_dir> <n_frames> [town] [seed]: fresh CARLA server per recording (it doesn't survive client exits well)
pkill -f CarlaUE4 ; sleep 3
cd ~/carla && (nohup ./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Epic > server.log 2>&1 &)
for i in $(seq 1 40); do (echo > /dev/tcp/127.0.0.1/2000) 2>/dev/null && break; sleep 5; done; sleep 15
source ~/miniconda3/etc/profile.d/conda.sh && conda activate carla
timeout 2400 python carla_rig.py "$@" 2>&1 | grep -E "ego bbox|frame .*/|done|Error"
pkill -f CarlaUE4

#!/bin/bash
# T0 sustained: ResNet-50 at 1024x576 on the GPU back to back for ~10 min, head-unit UI left running.
# Logs per ~20 s chunk: avg ms per inference, GPU clock, hottest GPU and CPU zone, battery %.
cd ~/src/ncnn/benchmark
hot() { for z in /sys/class/thermal/thermal_zone*; do case $(cat $z/type) in $1*) cat $z/temp;; esac; done | sort -n | tail -1; }
echo "t_s  avg_ms  gpu_mhz  gpu_c  cpu_c  batt"
start=$(date +%s)
while [ $(( $(date +%s) - start )) -lt 600 ]; do
  ms=$(./benchncnn 600 1 0 0 0 param=models/resnet50.param shape=[1024,576,3] 2>&1 | grep "min =" | sed -E "s/.*avg = *//")
  printf "%4d  %6s  %7d  %5.1f  %5.1f  %4s\n" $(( $(date +%s) - start )) "$ms" \
    $(( $(cat /sys/class/devfreq/3d00000.gpu/cur_freq) / 1000000 )) \
    "$(echo "$(hot gpuss) / 1000" | bc -l)" "$(echo "$(hot cpu) / 1000" | bc -l)" "$(cat /sys/class/power_supply/BAT1/capacity)"
done

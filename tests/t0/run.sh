#!/bin/bash
# T0: Surface GPU (Adreno X1-85 / Turnip) vs CPU on standard CNNs (ncnn benchncnn).
# Run on the Surface. Pauses the head-unit Chromium during the run so it doesn't skew results.
#   prerequisites: sudo pacman -S vulkan-freedreno vulkan-tools cmake git gcc make
#                  ncnn built in ~/src/ncnn/build with -DNCNN_VULKAN=ON -DNCNN_BUILD_BENCHMARK=ON
set -u
OUT=${1:-/tmp/t0}; mkdir -p "$OUT"
vulkaninfo --summary > "$OUT/vulkaninfo-summary.txt" 2>&1
tr '\0' ' ' < /sys/firmware/devicetree/base/compatible > "$OUT/compatible.txt"
cd ~/src/ncnn/benchmark && cp ../build/benchmark/benchncnn .
pkill -STOP -x chromium
trap 'pkill -CONT -x chromium' EXIT
for run in 1 2; do ./benchncnn 10 10 0 -1 1 2>&1 | grep "min =" > "$OUT/cpu10-$run.txt"; done   # 10 threads
./benchncnn 10 4 0 -1 1 2>&1 | grep "min =" > "$OUT/cpu4.txt"                                     # 4 threads
for run in 1 2; do ./benchncnn 10 1 0 0 1 2>&1 | grep "min =" > "$OUT/gpu-$run.txt"; done        # Vulkan device 0
echo "results in $OUT"

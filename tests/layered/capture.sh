#!/bin/sh
# Capture viewer presets for pipeline A (current) and L (layered) side by side.
#   sh tests/layered/capture.sh <out_dir> [extra L query, e.g. "&ground=raw"]
OUT=${1:-tests/layered/out/cap}; X=$2; mkdir -p "$OUT"
CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
B="http://127.0.0.1:8001/tests/t4/viewer/?clean"
shot() { "$CH" --headless=new --use-angle=swiftshader --enable-unsafe-swiftshader --window-size=1280,720 \
  --virtual-time-budget=40000 --screenshot="$OUT/$1.png" "$2" 2>/dev/null; }
for v in chase low top context; do
  shot "A-$v" "$B&mesh=tex&view=$v" &
  shot "L-$v" "$B&pipe=L&view=$v$X" &
done
# off-axis orbit (high, front-left) to check the ground and cards hold from views no camera had
O="&cam=6,9,5,0,0,0.5,70"
shot "A-orbit" "$B&mesh=tex$O" & shot "L-orbit" "$B&pipe=L$O$X" &
wait

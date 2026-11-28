#!/bin/sh
# E1c: capture a viewer preset view with holes in magenta (color.png) and packed camera depth (depth.png).
#   sh tests/e1/capture_view.sh <view> <out_dir>      e.g. chase tests/e1/out/chase
V=$1; OUT=$2; mkdir -p "$OUT"
CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
U="http://127.0.0.1:8001/tests/t4/viewer/?mesh=tex&clean&holes&fill=0&view=$V"
for p in color depth; do
  X=""; [ $p = depth ] && X="&depthpass"
  "$CH" --headless=new --use-angle=swiftshader --enable-unsafe-swiftshader --window-size=1400,800 \
    --virtual-time-budget=30000 --screenshot="$OUT/$p.png" "$U$X" 2>/dev/null
done

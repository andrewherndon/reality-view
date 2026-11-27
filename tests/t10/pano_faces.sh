#!/bin/sh
# T10a: render 6 cube faces (95° fov) of the textured DA3 mesh from the car (holes = magenta) via the viewer.
#   sh tests/t10/pano_faces.sh <out_dir>     (viewer served on :8001 from the repo root)
OUT=${1:-tests/t10/out}; mkdir -p "$OUT"
CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
E="0,0,1.3"
shot() { "$CH" --headless=new --use-angle=swiftshader --enable-unsafe-swiftshader --window-size=1024,1024 \
  --virtual-time-budget=25000 --screenshot="$OUT/face-$1.png" \
  "http://127.0.0.1:8001/tests/t4/viewer/?mesh=tex&clean&holes&cam=$E,$2,95$3" 2>/dev/null; }
shot px 10,0,1.3
shot py 0,10,1.3
shot nx -10,0,1.3
shot ny 0,-10,1.3
shot pz 0,0,11.3 ",1,0,0"
shot nz 0,0,-8.7 ",1,0,0"

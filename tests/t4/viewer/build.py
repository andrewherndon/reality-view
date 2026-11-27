"""Prepare the T4 3D viewer: resized photos + camera rig as JSON.

    .venv/bin/python tests/t4/viewer/build.py
    python3 -m http.server 8001   (from the repo root) → http://localhost:8001/tests/t4/viewer/
"""
import json, math, pathlib, sys
from PIL import Image, ImageOps

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rig import CAMERAS, RIGS, WALL, CAR  # noqa: E402

PHOTOS = HERE.parents[2] / "photos"
(HERE / "img").mkdir(exist_ok=True)
cams = {}
for name, (f, x, y, z, yaw, pitch) in CAMERAS.items():
    im = ImageOps.exif_transpose(Image.open(PHOTOS / f)).convert("RGB")
    im = im.resize((1600, round(1600 * im.height / im.width)), Image.LANCZOS)
    im.save(HERE / "img" / f"{name}.jpg", quality=88)
    fpx = 13 / 43.27 * math.hypot(im.width, im.height)
    cams[name] = {"img": f"img/{name}.jpg", "pos": [x, y, z], "yaw": yaw, "pitch": pitch,
                  "fx": fpx / im.width, "fy": fpx / im.height, "dash": name == "dash"}
json.dump({"cams": cams, "rigs": RIGS, "wall": WALL, "car": CAR}, open(HERE / "rig.json", "w"), indent=1)
print(f"wrote {len(cams)} cameras")

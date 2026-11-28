"""Pipeline L → viewer assets: ground heightfield + ground textures (raw mosaic, and refined if present).

    .venv/bin/python tests/layered/export_viewer.py  → tests/t4/viewer/layered/{ground.json, ground-*.jpg}
"""
import json
import numpy as np
from PIL import Image
from common import OUT, VIEWER

o = VIEWER / "layered"; o.mkdir(exist_ok=True)
m = json.load(open(OUT / "ground/meta.json"))
H = np.load(OUT / "ground/height.npy")
bev = np.asarray(Image.open(OUT / "ground/bev.png")).copy()
cov = np.asarray(Image.open(OUT / "ground/cover.png")) > 0
bev[~cov] = (13, 15, 18)                                   # unseen ground: the viewer's background colour (as A's holes)
Image.fromarray(bev).save(o / "ground-raw.jpg", quality=92)
tex = {"raw": "ground-raw.jpg"}
for name in ["refined"]:          # (bev-sdxl.png: failed generator fill, ±20 m grid — figure only)
    p = OUT / f"ground/bev-{name}.png"
    if p.exists():
        Image.open(p).convert("RGB").save(o / f"ground-{name}.jpg", quality=92); tex[name] = f"ground-{name}.jpg"
json.dump({"ext": m["ext"], "cell": m["cell"], "n": H.shape[0], "height": np.round(H, 3).ravel().tolist(),
           "tex": tex}, open(o / "ground.json", "w"))
print("textures:", tex)

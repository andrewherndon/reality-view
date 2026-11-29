"""Pack frame sequences for the viewer's Video tab → tests/t4/viewer/video/<clip>/{stream}/NNNN.jpg + manifest.json.

    .venv/bin/python tests/t4/viewer/build_video.py <src_dir>   (src_dir holds clipN/{in_only,ft2,poses.json} and run0/)
"""
import glob, json, os, sys
import numpy as np
from PIL import Image

src = sys.argv[1]; V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video"); os.makedirs(V, exist_ok=True)
def put(clip, stream, i, im, w=960):
    d = f"{V}/{clip}/{stream}"; os.makedirs(d, exist_ok=True)
    im = im.convert("RGB"); im = im.resize((w, round(w * im.height / im.width))); im.save(f"{d}/{i:04d}.jpg", quality=85)
clips = []
for k in (1, 2, 3):
    c = f"{src}/clip{k}"
    if not os.path.isdir(c): continue
    ins = sorted(glob.glob(f"{c}/in_only/*_in.png")); log = json.load(open(f"{c}/poses.json"))["log"]
    for i, p in enumerate(ins):
        put(f"av2_{k}", "in", i, Image.open(p))
        for sub, st in (("ind", "ind"), ("tmp0.6", "tmp")):
            o = f"{c}/{sub}/{i:04d}.png"
            if os.path.exists(o): put(f"av2_{k}", st, i, Image.open(o))
    json.dump({"n": len(ins), "hz": 10, "desc": f"Argoverse 2 drive {log[:8]} (Pittsburgh/US city), chase view rendered from the 7 ring cameras. Left: A-style render (holes black). Then the one-step fine-tuned Fixer (run 2, 70 ms/frame on an L40S): every frame independent, and with the previous output warped forward (depth + ego motion) into the holes and blended 0.6 — flicker score drops ~5x. Camera pixels are always fresh, so moving cars stay current.",
               "streams": [{"dir": "in", "title": "A render (camera pixels, holes black)"},
                           {"dir": "ind", "title": "model, every frame independent (flickers)"},
                           {"dir": "tmp", "title": "model + previous output carried forward (temporal)"}]},
              open(f"{V}/av2_{k}/manifest.json", "w"))
    clips.append({"id": f"av2_{k}", "title": f"AV2 street {k}"})
r = f"{src}/run0"
if os.path.isdir(r):
    n = len(glob.glob(f"{r}/chase/*.jpg"))
    for i in range(n):
        put("carla_0", "gt", i, Image.open(f"{r}/chase/{i:04d}.jpg"))
        tiles = [Image.open(f"{r}/{c}/{i:04d}.jpg").resize((480, 360)) for c in ("front", "rear", "left", "right")]
        m = Image.new("RGB", (960, 720)); [m.paste(t, ((j % 2) * 480, (j // 2) * 360)) for j, t in enumerate(tiles)]
        put("carla_0", "fish", i, m)
    json.dump({"n": n, "hz": 10, "desc": "CARLA Town10HD, the Mustang with YOUR 4-fisheye rig (190°, grille / trunk / under each mirror), autopilot in traffic. Left: ground-truth chase camera. Right: the 4 fisheyes (front, rear / left, right). Pipelines will be added as extra streams and scored against the ground truth.",
               "streams": [{"dir": "gt", "title": "GROUND TRUTH chase camera"}, {"dir": "fish", "title": "4 fisheyes: front · rear / left · right"}]},
              open(f"{V}/carla_0/manifest.json", "w"))
    clips.append({"id": "carla_0", "title": "CARLA · your rig"})
json.dump(clips, open(f"{V}/clips.json", "w"), indent=1); print(clips)

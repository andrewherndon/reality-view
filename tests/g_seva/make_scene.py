"""Pipeline G (pose-conditioned view synthesis): build a SEVA scene folder from the 9 car photos.

Inputs: the 9 car photos with DA3's *joint* poses (same as pipeline A), 768x576.
Targets: the chase view, plus the two real 15-ft-back context photos as held-out ground truth (their DA3 poses;
cropped to a 4:3 landscape band) — the model never sees them, so its render can be scored against reality.

    .venv/bin/python tests/g_seva/make_scene.py → tests/g_seva/scene/{images/, transforms.json, train_test_split_9.json}
"""
import json, pathlib, sys
import numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "layered"))
import common

W, H = 768, 576
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="scene"); ap.add_argument("--fov", type=float, default=70)
ap.add_argument("--no_context", action="store_true", help="chase target only")
args = ap.parse_args()
OUT = pathlib.Path(__file__).resolve().parent / args.name; (OUT / "images").mkdir(parents=True, exist_ok=True)
(OUT / "gt").mkdir(exist_ok=True)
cams = common.load(level=False)
A = common.ALIGN; d = A["npz"]; names = A["names"]

def gl_c2w(Rc2car, C):                       # OpenCV camera → car, then flip to OpenGL axes
    M = np.eye(4); M[:3, :3] = Rc2car; M[:3, 3] = C
    return (M @ np.diag([1, -1, -1, 1])).tolist()

frames = []
for i, c in enumerate(cams):
    im = Image.fromarray(c.img).resize((W, H), Image.LANCZOS)
    im.save(OUT / "images" / f"{i:02d}_{c.key}.png")
    frames.append({"file_path": f"images/{i:02d}_{c.key}.png", "transform_matrix": gl_c2w(c.R.T, c.C),
                   "fl_x": c.f[0] * W, "fl_y": c.f[1] * H, "cx": c.c[0] * W, "cy": c.c[1] * H, "w": W, "h": H})

# held-out real views: the context photos (portrait; DA3 saw them padded to 4:3 and stretched)
E, K, depth = d["extrinsic"], d["intrinsic"], d["depth"]; Hp, Wp = depth.shape[1:]
for nm in ([] if args.no_context else ["15-ft-back-context.jpg", "15-ft-back-driver-context.jpg"]):
    k = names.index(nm)
    photo = ImageOps.exif_transpose(Image.open(common.ROOT / "photos" / nm)).convert("RGB")
    Wf, Hf = photo.size
    Wn = round(Hf * 4 / 3); ox = (Wn - Wf) // 2
    fx, fy = K[k][0, 0] * Wn / Wp, K[k][1, 1] * Hf / Hp
    cx, cy = K[k][0, 2] * Wn / Wp - ox, K[k][1, 2] * Hf / Hp
    hb = round(Wf * 3 / 4); y0 = round(cy - hb / 2)            # 4:3 band centred on the principal point
    crop = photo.crop((0, y0, Wf, y0 + hb)).resize((W, H), Image.LANCZOS); sc = W / Wf
    crop.save(OUT / "gt" / nm.replace(".jpg", ".png"))
    R, t = E[k][:, :3], E[k][:, 3]; Cd = -R.T @ t
    Cc = A["s"] * A["R"] @ Cd + A["t"]; Rc2car = A["R"] @ R.T
    frames.append({"file_path": None, "transform_matrix": gl_c2w(Rc2car, Cc), "fl_x": fx * sc, "fl_y": fy * sc,
                   "cx": cx * sc, "cy": (cy - y0) * sc, "w": W, "h": H, "name": nm})

# chase camera (viewer preset: eye, target, vertical fov 70°)
eye, tgt = np.array([-9.1, 0, 4.5]), np.array([0.5, 0, 0.4])
f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
Rc2car = np.stack([r, -u, f], 1)                              # OpenCV: x right, y down, z forward
fl = H / 2 / np.tan(np.radians(args.fov / 2))
frames.append({"file_path": None, "transform_matrix": gl_c2w(Rc2car, eye), "fl_x": fl, "fl_y": fl,
               "cx": W / 2, "cy": H / 2, "w": W, "h": H, "name": f"chase{args.fov:g}"})
json.dump({"frames": frames}, open(OUT / "transforms.json", "w"), indent=1, default=float)
n = len(cams)
json.dump({"train_ids": list(range(n)), "test_ids": list(range(n, len(frames)))}, open(OUT / f"train_test_split_{n}.json", "w"))
print(f"{n} inputs, targets: {[fr.get('name') for fr in frames[n:]]} → {OUT}")

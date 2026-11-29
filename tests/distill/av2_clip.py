"""AV2 → chase-view VIDEO clip (A-style render per frame), corrected geometry (av2_geom.py).

Every STRIDE-th front-centre frame: 7 ring cameras (undistorted, padded, each at its own capture pose) → DA3 depth
(known poses, lidar-scaled) → depth meshes → chase camera (9.1 m behind, 4.5 m up, rigid to the car).
Writes frames/NNNN_in.png (holes black), NNNN_hole.png, NNNN_depth.npy, poses.json.

    python av2_clip.py <split> <log_id> <out_dir> [n_frames] [stride] [first_index]
"""
import json, os, sys, time
import numpy as np, torch
from PIL import Image
from depth_anything_3.api import DepthAnything3
from av2_geom import CAMS, Log, Renderer, depth_for, lidar_scale

split, log, out = sys.argv[1:4]
NF = int(sys.argv[4]) if len(sys.argv) > 4 else 80
STRIDE = int(sys.argv[5]) if len(sys.argv) > 5 else 2
FIRST = int(sys.argv[6]) if len(sys.argv) > 6 else 20
W, H, FOV, CAR_X = 1280, 720, 70.0, 1.4
os.makedirs(f"{out}/frames", exist_ok=True)
L = Log(split, log)
eye = np.array([-9.1 + CAR_X, 0, 4.5]); tgt = np.array([0.5 + CAR_X, 0, 0.4])
f = tgt - eye; f /= np.linalg.norm(f); rr = np.cross(f, [0, 0, 1.0]); rr /= np.linalg.norm(rr); up = np.cross(rr, f)
Rch = np.stack([rr, -up, f], 1)
fl = H / 2 / np.tan(np.radians(FOV / 2)); Kch = np.array([[fl, 0, W / 2], [0, fl, H / 2], [0, 0, 1.0]])
w2c = np.eye(4); w2c[:3, :3] = Rch.T; w2c[:3, 3] = -Rch.T @ eye
model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
T0 = L.cam_ts[CAMS[0]]
idx = [FIRST + i * STRIDE for i in range(NF) if FIRST + i * STRIDE < len(T0)]
meta = {"log": log, "W": W, "H": H, "fov": FOV, "eye_ego": eye.tolist(), "R_c2ego": Rch.tolist(), "geometry": "v2", "frames": []}
t_start = time.time()
for j, fi in enumerate(idx):
    t = int(T0[fi])
    fr = L.frame(t); depth = depth_for(model, fr); lidar_scale(depth, fr, L.lidar_ref(t))
    rgb, hole, Z = Renderer(fr, depth).render(Kch, w2c, W, H)
    Image.fromarray(rgb).save(f"{out}/frames/{j:04d}_in.png")
    Image.fromarray((hole * 255).astype(np.uint8)).save(f"{out}/frames/{j:04d}_hole.png")
    np.save(f"{out}/frames/{j:04d}_depth.npy", Z.astype(np.float16))
    meta["frames"].append({"i": j, "t_ns": t, "city_from_ego": L.city_from_ego(t).tolist(), "holes": float(hole.mean())})
    json.dump(meta, open(f"{out}/poses.json", "w"))
    torch.cuda.empty_cache()
    print(f"frame {j + 1}/{len(idx)}: holes {hole.mean():.0%}, {(time.time() - t_start) / (j + 1):.1f} s/frame", flush=True)
print("done")

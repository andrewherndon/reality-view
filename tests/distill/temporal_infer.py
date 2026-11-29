"""Temporally stable chase video with the one-step model, no retraining: carry the previous output forward.

Frame t:
  1. forward-warp out[t-1] into the chase camera at t (its depth: A's depth, holes filled from the nearest camera
     depth; sky / far → 300 m), using ego poses (the chase camera is rigid to the car), z-buffered splat
  2. model input = A render at t where cameras saw something (always fresh → moving cars stay current),
     warped out[t-1] in A's holes, black only where neither exists (newly revealed)
  3. out[t] = model(input); in the holes, optionally blended with the warped previous output (EMA) for stability
Also reports a flicker score: mean |out[t] - warp(out[t-1])| over hole pixels (lower = steadier).

    cd ~/Fixer/src && python temporal_infer.py <clip_dir> <model.pkl> <out_dir> [ema 0..1]
"""
import json, os, sys, time
import numpy as np, torch, cv2
from PIL import Image
from scipy import ndimage
sys.path.insert(0, os.path.expanduser("~/Fixer/src"))
import transformer_engine  # noqa: F401
from pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import Pix2Pix_Turbo

clip, mpath, out = sys.argv[1:4]; EMA = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
MODE = os.environ.get("MODE", "temporal")              # temporal | independent
os.makedirs(out, exist_ok=True)
meta = json.load(open(f"{clip}/poses.json")); W, H = meta["W"], meta["H"]
fl = H / 2 / np.tan(np.radians(meta["fov"] / 2))
R_c2e, eye = np.array(meta["R_c2ego"]), np.array(meta["eye_ego"])
def world_from_cam(i):
    M = np.eye(4); M[:3, :3] = R_c2e; M[:3, 3] = eye
    return np.array(meta["frames"][i]["city_from_ego"]) @ M

net = Pix2Pix_Turbo(pretrained_path=mpath, timestep=250, batch_size=1); net.set_eval()
def run(img):
    x = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)[None].cuda() / 127.5 - 1
    Hc, Wc = H // 16 * 16, W // 16 * 16
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        p = net(x[..., :Hc, :Wc]).float().clamp(-1, 1)
    o = ((p[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).astype(np.uint8)
    full = img.copy(); full[:Hc, :Wc] = o; return full

ys, xs = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
rays = np.stack([(xs - W / 2) / fl, (ys - H / 2) / fl, np.ones_like(xs)], -1)          # camera z = 1
def fill_depth(d, hole):
    known = ~hole & (d > 0)
    idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    df = d[tuple(idx)].astype(np.float32)
    far = ndimage.distance_transform_edt(~known) > 40                                     # far from any camera pixel
    df[far & (ys < H * 0.55)] = 300.0                                                    # sky / far above the horizon
    return df
def warp(prev_img, prev_depth, Tw_prev, Tw_cur):
    P = rays * prev_depth[..., None]                                                     # prev camera coords
    M = np.linalg.inv(Tw_cur) @ Tw_prev
    Q = P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    z = Q[:, 2]; ok = z > 0.3
    u = (Q[:, 0] / np.maximum(z, 1e-6) * fl + W / 2).astype(np.int32); v = (Q[:, 1] / np.maximum(z, 1e-6) * fl + H / 2).astype(np.int32)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    order = np.argsort(-z[ok])                                                           # far first, near overwrite
    uu, vv, cc = u[ok][order], v[ok][order], prev_img.reshape(-1, 3)[ok][order]
    img = np.zeros((H, W, 3), np.uint8); valid = np.zeros((H, W), bool)
    img[vv, uu] = cc; valid[vv, uu] = True
    # close 1-px splat gaps
    k = np.ones((3, 3), np.uint8)
    dil = cv2.dilate(img, k); dv = cv2.dilate(valid.astype(np.uint8), k).astype(bool)
    img = np.where((~valid & dv)[..., None], dil, img); valid |= dv
    return img, valid

n = len(meta["frames"]); prev = None; flick = []; t0 = time.time()
for i in range(n):
    a = np.asarray(Image.open(f"{clip}/frames/{i:04d}_in.png").convert("RGB"))
    hole = np.asarray(Image.open(f"{clip}/frames/{i:04d}_hole.png")) > 127
    d = np.load(f"{clip}/frames/{i:04d}_depth.npy").astype(np.float32)
    inp = a.copy(); wimg = None
    if MODE == "temporal" and prev is not None:
        wimg, wval = warp(prev[0], prev[1], world_from_cam(i - 1), world_from_cam(i))
        m = hole & wval
        inp[m] = wimg[m]
    o = run(inp)
    if wimg is not None:
        m = hole & wval
        if EMA > 0:
            o[m] = (EMA * wimg[m].astype(np.float32) + (1 - EMA) * o[m].astype(np.float32)).astype(np.uint8)
        flick.append(np.abs(o[m].astype(np.float32) - wimg[m].astype(np.float32)).mean() if m.any() else 0)
    elif prev is not None:                                                                # independent: measure only
        wimg, wval = warp(prev[0], prev[1], world_from_cam(i - 1), world_from_cam(i)); m = hole & wval
        flick.append(np.abs(o[m].astype(np.float32) - wimg[m].astype(np.float32)).mean() if m.any() else 0)
    Image.fromarray(o).save(f"{out}/{i:04d}.png")
    prev = (o, fill_depth(d, hole))
msg = f"{MODE} ema={EMA}: flicker (mean |out - warped prev| in holes) {np.mean(flick):.1f}/255, {(time.time() - t0) / n * 1000:.0f} ms/frame incl. warp"
print(msg); open(f"{out}/score.txt", "w").write(msg + "\n")

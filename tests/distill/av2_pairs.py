"""Distillation data v2 (GPU): Argoverse 2 → (A-style render, REAL photo) pairs, corrected geometry (av2_geom.py).

Source frame t: 7 ring cameras (undistorted, padded so DA3 doesn't crop, each at its own capture pose) → DA3 depth
(known poses, lidar-scaled) → depth meshes. Target: each ring camera at a time the car has moved MIN_D..MAX_D,
undistorted; the source meshes are rendered into that real camera pose → input / hole / target / valid.
`valid` (loss mask) excludes: our own car (SegFormer "car" glued to the bottom edge in 8 frames) and every annotated
object that MOVED between source and target time (AV2 cuboids; projected at both times, dilated) — the render shows
it where it was, the photo where it is now, and the model must not learn to move or invent objects.

    python av2_pairs.py <split> <log_id> <out_dir> [n_sources]
"""
import io, json, os, sys
import numpy as np, pandas as pd, torch, cv2
from PIL import Image
from depth_anything_3.api import DepthAnything3
from av2_geom import CAMS, SQ, Log, Renderer, depth_for, lidar_scale, se3

split, log, out = sys.argv[1:4]; NSRC = int(sys.argv[4]) if len(sys.argv) > 4 else 6
RW, RH = 960, 720
MIN_D, MAX_D = 4.0, 12.0
os.makedirs(out, exist_ok=True)
L = Log(split, log)
ann = pd.read_feather(io.BytesIO(L.cat("annotations.feather")))
ann_ts = np.sort(ann.timestamp_ns.unique())

from transformers import SegformerForSemanticSegmentation
seg_m = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512").cuda().eval()
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).cuda()[:, None, None], torch.tensor([0.229, 0.224, 0.225]).cuda()[:, None, None]
def undist(c, t):
    raw = np.asarray(Image.open(io.BytesIO(L.cat(f"sensors/cameras/{c}/{t}.jpg"))).convert("RGB"))
    m1, m2, _, _ = L.maps[c]; return cv2.remap(raw, m1, m2, cv2.INTER_LINEAR)
ego_mask = {}
for c in CAMS:
    acc = None
    for t in L.cam_ts[c][np.linspace(0, len(L.cam_ts[c]) - 1, 8).astype(int)]:
        f = undist(c, int(t)); sz = (512, 384) if f.shape[1] > f.shape[0] else (384, 512)
        x = (torch.tensor(cv2.resize(f, sz), dtype=torch.float32).cuda().permute(2, 0, 1) / 255 - MEAN) / STD
        with torch.no_grad():
            lab = torch.nn.functional.interpolate(seg_m(pixel_values=x[None]).logits, size=sz[::-1], mode="bilinear").argmax(1)[0].cpu().numpy()
        car = (lab == 20).astype(np.uint8); n, cc, st, _ = cv2.connectedComponentsWithStats(car); bot = np.zeros_like(car)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] >= car.shape[0] - 1: bot[cc == k] = 1
        acc = bot if acc is None else acc & bot
    ego_mask[c] = cv2.dilate(acc, np.ones((9, 9), np.uint8))
del seg_m; torch.cuda.empty_cache()

def cuboids(t):
    ta = ann_ts[np.argmin(np.abs(ann_ts - t))]; A = ann[ann.timestamp_ns == ta]; C = L.city_from_ego(ta); res = {}
    s = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    for r in A.itertuples():
        M = C @ se3(r.qw, r.qx, r.qy, r.qz, r.tx_m, r.ty_m, r.tz_m)
        res[r.track_uuid] = (s * [r.length_m, r.width_m, r.height_m]) @ M[:3, :3].T + M[:3, 3]
    return res

def poly_mask(corners_list, K, cam_from_city, W, H):
    m = np.zeros((H, W), np.uint8)
    for P in corners_list:
        q = P @ cam_from_city[:3, :3].T + cam_from_city[:3, 3]; q = q[q[:, 2] > 0.5]
        if len(q) < 3: continue
        uv = q[:, :2] / q[:, 2:] @ K[:2, :2].T + K[:2, 2]
        cv2.fillConvexPoly(m, cv2.convexHull(np.clip(uv, -4 * W, 4 * W).astype(np.int32)), 1)
    return cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0

model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
T0 = L.cam_ts[CAMS[0]]
src_idx = np.linspace(20, len(T0) - 20, NSRC).astype(int)
meta, npair = [], 0
for si in src_idx:
    ts = int(T0[si]); Cs = L.city_from_ego(ts)
    fr = L.frame(ts); depth = depth_for(model, fr); lidar_scale(depth, fr, L.lidar_ref(ts)); R = Renderer(fr, depth)
    box_s = cuboids(ts)
    dist = np.array([np.linalg.norm(L.city_from_ego(int(t))[:2, 3] - Cs[:2, 3]) for t in T0])
    fwd = [i for i in range(si + 1, len(T0)) if MIN_D <= dist[i] <= MAX_D]; bwd = [i for i in range(si) if MIN_D <= dist[i] <= MAX_D]
    picks = fwd[:: max(1, len(fwd) // 2)][:2] + bwd[:: max(1, len(bwd) // 2)][:2]
    for ti in picks:
        tt = int(T0[ti]); box_t = cuboids(tt)
        moving = [k for k in set(box_s) | set(box_t)
                  if k not in box_s or k not in box_t or np.linalg.norm(box_s[k].mean(0) - box_t[k].mean(0)) > 0.3]
        for c in CAMS:
            tc = L.nearest(L.cam_ts[c], tt); real = undist(c, tc); h0, w0 = real.shape[:2]
            OW, OH = (RW, RH) if w0 > h0 else (RH, RW)
            _, _, ox, oy = L.maps[c]; K = L.Knew[c].copy(); K[0, 2] -= ox; K[1, 2] -= oy; K[0] *= OW / w0; K[1] *= OH / h0
            cam_to_ref = np.linalg.inv(Cs) @ L.city_from_ego(tc) @ L.ego_from_cam[c]
            inp, hole, _ = R.render(K, np.linalg.inv(cam_to_ref), OW, OH)
            if hole.mean() > 0.85: continue
            cam_from_city = np.linalg.inv(L.city_from_ego(tc) @ L.ego_from_cam[c])
            mov = poly_mask([box_s[k] for k in moving if k in box_s] + [box_t[k] for k in moving if k in box_t], K, cam_from_city, OW, OH)
            ego = cv2.resize(ego_mask[c], (OW, OH), interpolation=cv2.INTER_NEAREST) > 0
            valid = ~ego & ~mov
            name = f"{log[:8]}_{si:03d}_{ti:03d}_{c}"
            Image.fromarray(inp).save(f"{out}/{name}_in.png")
            Image.fromarray(cv2.resize(real, (OW, OH), interpolation=cv2.INTER_AREA)).save(f"{out}/{name}_gt.png")
            Image.fromarray((hole * 255).astype(np.uint8)).save(f"{out}/{name}_hole.png")
            Image.fromarray((valid * 255).astype(np.uint8)).save(f"{out}/{name}_valid.png")
            meta.append({"name": name, "moved_m": float(dist[ti]), "holes": float(hole.mean()), "moving_px": float(mov.mean())})
            npair += 1
    torch.cuda.empty_cache()
    print(f"source {si}: {npair} pairs so far", flush=True)
json.dump(meta, open(f"{out}/meta_{log[:8]}.json", "w"), indent=1)
print("done", npair)

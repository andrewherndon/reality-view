"""Distillation data (GPU): Argoverse 2 → (A-style render, REAL photo) training pairs.

The car moves, so a camera at a later/earlier time is a real photo from a viewpoint the source frame never had.
Source frame t: 7 ring cameras → DA3 depth (known poses, lidar-scaled) → per-camera depth meshes (as A).
Target: each ring camera at a time when the ego has moved MIN_D..MAX_D metres (forward or back) → render the source
meshes into that real camera pose (nvdiffrast, each source camera textured by its own photo, nearest-surface blend)
→ input.png (holes black, like A's background) + hole.png + target.png (the real photo). Same damage as A's chase
render (disocclusion holes, grazing-angle smears, cross-camera seams); the target is truth, not a teacher's guess.

    python av2_pairs.py <split> <log_id> <out_dir> [n_sources]
"""
import io, json, os, subprocess, sys
import numpy as np, pandas as pd, torch, cv2
import nvdiffrast.torch as dr
from PIL import Image
from scipy.spatial.transform import Rotation
from depth_anything_3.api import DepthAnything3

split, log, out = sys.argv[1:4]; NSRC = int(sys.argv[4]) if len(sys.argv) > 4 else 6
S3 = f"s3://argoverse/datasets/av2/sensor/{split}/{log}/"
CAMS = ["ring_front_center", "ring_front_left", "ring_front_right", "ring_side_left", "ring_side_right",
        "ring_rear_left", "ring_rear_right"]
RW, RH = 960, 720                    # training resolution (landscape cams; front centre is portrait → 720x960)
MIN_D, MAX_D = 4.0, 12.0
os.makedirs(out, exist_ok=True)

def s3cat(key):
    return subprocess.run(["aws", "s3", "cp", "--no-sign-request", S3 + key, "-"], capture_output=True, check=True).stdout
def ls(prefix, suf):
    return sorted(int(l.split()[-1][:-len(suf)]) for l in subprocess.run(
        ["aws", "s3", "ls", "--no-sign-request", S3 + prefix], capture_output=True, text=True).stdout.splitlines()
        if l.endswith(suf))
def se3(qw, qx, qy, qz, tx, ty, tz):
    M = np.eye(4); M[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix(); M[:3, 3] = [tx, ty, tz]; return M

intr = pd.read_feather(io.BytesIO(s3cat("calibration/intrinsics.feather"))).set_index("sensor_name")
extr = pd.read_feather(io.BytesIO(s3cat("calibration/egovehicle_SE3_sensor.feather"))).set_index("sensor_name")
poses = pd.read_feather(io.BytesIO(s3cat("city_SE3_egovehicle.feather"))).sort_values("timestamp_ns")
pt = poses.timestamp_ns.to_numpy()
def city_from_ego(t):
    r = poses.iloc[int(np.argmin(np.abs(pt - t)))]
    return se3(r.qw, r.qx, r.qy, r.qz, r.tx_m, r.ty_m, r.tz_m)
ego_from_cam = {c: se3(*extr.loc[c][["qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m"]]) for c in CAMS}
Kraw = {c: np.array([[intr.loc[c].fx_px, 0, intr.loc[c].cx_px], [0, intr.loc[c].fy_px, intr.loc[c].cy_px], [0, 0, 1.0]])
        for c in CAMS}
cam_ts = {c: np.array(ls(f"sensors/cameras/{c}/", ".jpg")) for c in CAMS}
lidar_ts = np.array(ls("sensors/lidar/", ".feather"))
def nearest(arr, t): return int(arr[np.argmin(np.abs(arr - t))])
def img(c, t): return np.asarray(Image.open(io.BytesIO(s3cat(f"sensors/cameras/{c}/{t}.jpg"))).convert("RGB"))

# own-car pixels per camera: SegFormer (ADE20K) "car" component touching the bottom edge, present in all of 8
# frames spread over the log (a real car ahead doesn't stay glued to the bottom edge for the whole drive)
from transformers import SegformerForSemanticSegmentation
seg_m = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512").cuda().eval()
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).cuda()[:, None, None], torch.tensor([0.229, 0.224, 0.225]).cuda()[:, None, None]
ego_mask = {}
for c in CAMS:
    acc_m = None
    for t in cam_ts[c][np.linspace(0, len(cam_ts[c]) - 1, 8).astype(int)]:
        f = img(c, int(t)); sz = (512, 384) if f.shape[1] > f.shape[0] else (384, 512)
        x = (torch.tensor(cv2.resize(f, sz), dtype=torch.float32).cuda().permute(2, 0, 1) / 255 - MEAN) / STD
        with torch.no_grad():
            lg = seg_m(pixel_values=x[None]).logits
        lab = torch.nn.functional.interpolate(lg, size=sz[::-1], mode="bilinear").argmax(1)[0].cpu().numpy()
        car = (lab == 20).astype(np.uint8)
        n, cc, st, _ = cv2.connectedComponentsWithStats(car)
        bot = np.zeros_like(car)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] >= car.shape[0] - 1:
                bot[cc == k] = 1
        acc_m = bot if acc_m is None else acc_m & bot
    ego_mask[c] = cv2.dilate(acc_m, np.ones((9, 9), np.uint8))
    print(f"{c:18} own-car pixels {acc_m.mean():.1%}")
del seg_m; torch.cuda.empty_cache()
model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
ctx = dr.RasterizeCudaContext()
T0 = cam_ts[CAMS[0]]
src_idx = np.linspace(20, len(T0) - 20, NSRC).astype(int)
meta, npair = [], 0
for si in src_idx:
    ts = int(T0[si]); C_se = city_from_ego(ts)                       # source ego frame = world for this sample
    imgs = {c: img(c, nearest(cam_ts[c], ts)) for c in CAMS}
    E = {c: np.linalg.inv(ego_from_cam[c]) for c in CAMS}             # source ego → camera
    paths = []
    for c in CAMS:
        p = f"/tmp/av2_{c}.jpg"; Image.fromarray(imgs[c]).save(p, quality=95); paths.append(p)
    pred = model.inference(paths, extrinsics=np.stack([E[c] for c in CAMS]).astype(np.float32),
                           intrinsics=np.stack([Kraw[c] for c in CAMS]).astype(np.float32), process_res=756)
    depth, Kp = pred.depth.copy(), pred.intrinsics
    L = pd.read_feather(io.BytesIO(s3cat(f"sensors/lidar/{nearest(lidar_ts, ts)}.feather")))[["x", "y", "z"]].to_numpy()
    for k, c in enumerate(CAMS):                                     # lidar scale per camera (data generation only)
        pc = L @ E[c][:3, :3].T + E[c][:3, 3]; z = pc[:, 2]; ok = z > 1
        uv = pc[ok, :2] / z[ok, None] @ Kp[k][:2, :2].T + Kp[k][:2, 2]; h, w = depth[k].shape
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        depth[k] *= np.median(z[ok][inb] / depth[k][uv[inb, 1].astype(int), uv[inb, 0].astype(int)])
    # meshes in the source ego frame
    meshes = []
    for k, c in enumerate(CAMS):
        d = depth[k]; h, w = d.shape; K = Kp[k]
        jj, ii = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
        pc = np.stack([(ii - K[0, 2]) / K[0, 0] * d, (jj - K[1, 2]) / K[1, 1] * d, d], -1).reshape(-1, 3)
        Pw = pc @ ego_from_cam[c][:3, :3].T + ego_from_cam[c][:3, 3]
        egob = (Pw[:, 0] > -1.2) & (Pw[:, 0] < 4.2) & (np.abs(Pw[:, 1]) < 1.15) & (Pw[:, 2] < 2.0)
        g = np.arange(h * w).reshape(h, w)
        a, b, c_, e = g[:-1, :-1].ravel(), g[:-1, 1:].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel()
        z = d.ravel(); faces = []
        for fc in (np.stack([a, c_, b], 1), np.stack([b, c_, e], 1)):
            zz = z[fc]; faces.append(fc[(zz.max(1) / np.maximum(zz.min(1), 1e-6) < 1.07) & ~egob[fc].any(1) & (zz.max(1) < 80)])
        meshes.append((torch.tensor(np.c_[Pw, np.ones(len(Pw))], dtype=torch.float32, device="cuda"),
                       torch.tensor(np.concatenate(faces), dtype=torch.int32, device="cuda"),
                       torch.tensor(np.stack([ii.ravel() / w, jj.ravel() / h], 1), dtype=torch.float32, device="cuda"),
                       torch.tensor(cv2.resize(imgs[c], (w * 2, h * 2), interpolation=cv2.INTER_AREA), dtype=torch.float32,
                                    device="cuda")[None].contiguous() / 255))
    # targets: times where the ego moved MIN_D..MAX_D from the source, forward and backward
    ego_xy = np.array([city_from_ego(t)[:2, 3] for t in T0])
    dist = np.linalg.norm(ego_xy - C_se[:2, 3], axis=1)
    cands = [i for i in range(len(T0)) if MIN_D <= dist[i] <= MAX_D]
    picks = [i for i in cands if i > si][:: max(1, len([i for i in cands if i > si]) // 2)][:2] + \
            [i for i in cands if i < si][:: max(1, len([i for i in cands if i < si]) // 2)][:2]
    for ti in picks:
        tt = int(T0[ti]); C_te = city_from_ego(tt)
        for c in CAMS:
            tc = nearest(cam_ts[c], tt); real = img(c, tc); h0, w0 = real.shape[:2]
            OW, OH = (RW, RH) if w0 > h0 else (RH, RW)
            K = Kraw[c].copy(); K[0] *= OW / w0; K[1] *= OH / h0
            # source ego → target camera
            w2c = np.linalg.inv(ego_from_cam[c]) @ np.linalg.inv(C_te) @ C_se
            n_, f_ = 0.1, 300.0
            P = np.array([[2 * K[0, 0] / OW, 0, 1 - 2 * K[0, 2] / OW, 0], [0, 2 * K[1, 1] / OH, 1 - 2 * K[1, 2] / OH, 0],
                          [0, 0, (f_ + n_) / (f_ - n_), -2 * f_ * n_ / (f_ - n_)], [0, 0, 1, 0]])
            mvp = torch.tensor(P @ w2c, dtype=torch.float32, device="cuda")
            zbest = torch.full((OH, OW), 1e9, device="cuda"); layers = []
            for V, F, UV, tex in meshes:
                clip = (V @ mvp.T)[None]
                rast, _ = dr.rasterize(ctx, clip, F, (OH, OW))
                uv, _ = dr.interpolate(UV[None], rast, F)
                col = dr.texture(tex, uv.contiguous(), filter_mode="linear")[0]
                hit = rast[0, ..., 3] > 0
                zc, _ = dr.interpolate(clip[..., 3:4].contiguous(), rast, F)          # camera z (clip w)
                zk = torch.where(hit, zc[0, ..., 0], torch.full_like(zc[0, ..., 0], 1e9))
                layers.append((zk, col, hit)); zbest = torch.minimum(zbest, zk)
            acc = torch.zeros(OH, OW, 3, device="cuda"); ws = torch.zeros(OH, OW, 1, device="cuda")
            for zk, col, hit in layers:
                wk = (hit & (zk < zbest * 1.05 + 0.1)).float()[..., None]; acc += col * wk; ws += wk
            hole = (ws[..., 0] == 0).cpu().numpy()
            if hole.mean() > 0.85:
                continue
            inp = ((acc / ws.clamp(min=1)).cpu().numpy() * 255).astype(np.uint8); inp[hole] = 0
            tgt = cv2.resize(real, (OW, OH), interpolation=cv2.INTER_AREA)
            name = f"{log[:8]}_{si:03d}_{ti:03d}_{c}"
            Image.fromarray(inp).save(f"{out}/{name}_in.png"); Image.fromarray(tgt).save(f"{out}/{name}_gt.png")
            Image.fromarray((hole * 255).astype(np.uint8)).save(f"{out}/{name}_hole.png")
            ego = cv2.resize(ego_mask[c], (OW, OH), interpolation=cv2.INTER_NEAREST) > 0
            Image.fromarray(((~ego) * 255).astype(np.uint8)).save(f"{out}/{name}_valid.png")   # loss mask
            meta.append({"name": name, "moved_m": float(np.linalg.norm(C_te[:2, 3] - C_se[:2, 3])), "holes": float(hole.mean())})
            npair += 1
    print(f"source {si}: {npair} pairs so far", flush=True)
json.dump(meta, open(f"{out}/meta_{log[:8]}.json", "w"), indent=1)
print("done", npair)

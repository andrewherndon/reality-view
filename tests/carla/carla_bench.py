"""CARLA benchmark: pipeline A on YOUR fisheye rig (as the Mustang would run it), scored against the ground-truth chase camera.

Per frame: each 190° equidistant fisheye → 3 virtual pinhole views (yaw −55°, 0, +55°; 100° hfov; 768²) → DA3 with
the known rig poses → metric scale from each camera's known mount height (ground-plane fit, no lidar — the car has
none) → depth meshes (av2_geom.Renderer) → chase camera (9.1 m behind, 4.5 m up). Score vs CARLA's ground-truth chase
frame on pixels A covers, excluding our own car (projected bbox): PSNR, plus coverage.
Writes <out>/NNNN_in.png, _hole.png, _depth.npy, _gt.jpg, _car.png and bench.json.

    python carla_bench.py <run_dir> <out_dir> [stride]
"""
import glob, json, math, os, sys, time
import numpy as np, cv2, torch
from PIL import Image
sys.path.insert(0, os.path.expanduser("~/rv/distill"))
import av2_geom
from depth_anything_3.api import DepthAnything3

run, out = sys.argv[1:3]; STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 5
os.makedirs(out, exist_ok=True)
cal = json.load(open(f"{run}/calib.json")); fc = cal["fisheye"]; RIG = cal["rig_ourframe"]
VS, HFOV, YAWS = 768, 100.0, (-55.0, 0.0, 55.0)
av2_geom.SQ = VS
VIEWS = [f"{c}_{int(a)}" for c in RIG for a in YAWS]; av2_geom.CAMS = VIEWS
fv = VS / 2 / math.tan(math.radians(HFOV / 2)); Kv = np.array([[fv, 0, VS / 2], [0, fv, VS / 2], [0, 0, 1.0]])

def basis(yaw, pitch):                         # our frame: x fwd, y left, z up → (fwd, right, down)
    y, p = math.radians(yaw), math.radians(pitch)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([math.sin(y), -math.cos(y), 0.0]); return f, r, np.cross(f, r)
view = {}
jj, ii = np.mgrid[0:VS, 0:VS].astype(np.float32) + 0.5
ray = np.stack([(ii - VS / 2) / fv, (jj - VS / 2) / fv, np.ones_like(ii)], -1)
for c, (x, y, z, yaw, pitch) in RIG.items():
    f, r, d = basis(yaw, pitch); left = -r
    for a in YAWS:
        al = math.radians(a)
        f2 = math.cos(al) * f + math.sin(al) * left; r2 = math.cos(al) * r + math.sin(al) * f
        R = np.stack([r2, d, f2], 1)                                         # OpenCV cam → ego
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [x, y, z]
        dirs = ray @ R.T                                                     # ego directions
        fw, rt, dn = dirs @ f, dirs @ r, dirs @ d
        th = np.arccos(np.clip(fw / np.linalg.norm(dirs, axis=-1), -1, 1)); s = np.maximum(np.hypot(rt, dn), 1e-9)
        mu = (fc["cx"] + fc["f"] * th * rt / s - 0.5).astype(np.float32); mv = (fc["cy"] + fc["f"] * th * dn / s - 0.5).astype(np.float32)
        valid = (th <= math.radians(fc["fov_deg"] / 2 - 2)).astype(np.uint8)
        view[f"{c}_{int(a)}"] = dict(T=T, K=Kv, mu=mu, mv=mv, valid=valid, cam=c, h=z)

# chase camera (same as the viewer / CARLA GT)
W, H = cal["chase"]["W"], cal["chase"]["H"]; fl = H / 2 / math.tan(math.radians(cal["chase"]["fov_v"] / 2))
Kch = np.array([[fl, 0, W / 2], [0, fl, H / 2], [0, 0, 1.0]]); eye = np.array(cal["chase"]["eye"]); tgt = np.array(cal["chase"]["target"])
fwd = tgt - eye; fwd /= np.linalg.norm(fwd); rr = np.cross(fwd, [0, 0, 1.0]); rr /= np.linalg.norm(rr); up = np.cross(rr, fwd)
Rch = np.stack([rr, -up, fwd], 1); w2c = np.eye(4); w2c[:3, :3] = Rch.T; w2c[:3, 3] = -Rch.T @ eye
# our car in the chase view (CARLA Mustang bbox 4.72 × 1.89 × 1.30 m, centre x ≈ 0)
corners = np.array([[x, y, z] for x in (-2.40, 2.45) for y in (-0.98, 0.98) for z in (0.0, 1.35)])
q = (corners - eye) @ Rch; uv = q[:, :2] / q[:, 2:] * fl + [W / 2, H / 2]
carm = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(carm, cv2.convexHull(uv.astype(np.int32)), 1); carm = cv2.dilate(carm, np.ones((9, 9), np.uint8)) > 0

def ground_scale(dep, K, v, h):
    """scale so the ground plane in this view lies at the camera's known mount height (RANSAC on the lower half)"""
    hh, ww = dep.shape; y_, x_ = np.mgrid[0:hh, 0:ww]
    P = np.stack([(x_ - K[0, 2]) / K[0, 0] * dep, (y_ - K[1, 2]) / K[1, 1] * dep, dep], -1)
    m = (y_ > hh * 0.5) & (cv2.resize(v, (ww, hh), interpolation=cv2.INTER_NEAREST) > 0)
    G = P[m][::7]; rng = np.random.default_rng(0); best, bi = None, 0
    if len(G) < 100: return None
    for _ in range(300):
        a, b, c_ = G[rng.choice(len(G), 3, replace=False)]; n = np.cross(b - a, c_ - a); L = np.linalg.norm(n)
        if L < 1e-9: continue
        n /= L; inl = (np.abs((G - a) @ n) < 0.02 * np.median(G[:, 2])).sum()
        if inl > bi: bi, best = inl, (n, a)
    if bi < 0.3 * len(G): return None
    n, a = best; return h / abs(a @ n)

model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
frames = sorted(glob.glob(f"{run}/chase/*.jpg"))[::STRIDE]; res = []; t0 = time.time()
for j, gp in enumerate(frames):
    i = int(os.path.basename(gp)[:4]); fish = {c: cv2.cvtColor(cv2.imread(f"{run}/{c}/{i:04d}.jpg"), cv2.COLOR_BGR2RGB) for c in RIG}
    fr = {}
    for k, vv in view.items():
        img = cv2.remap(fish[vv["cam"]], vv["mu"], vv["mv"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        img[vv["valid"] == 0] = 0
        fr[k] = {"img": img, "T": vv["T"], "K": vv["K"], "valid": vv["valid"]}
    try:
        depth = av2_geom.depth_for(model, fr)
    except Exception as e:                       # DA3 pose alignment can fail on a frame (degenerate); skip it
        print(f"frame {i}: skipped ({type(e).__name__})", flush=True); continue
    sc = {}
    for c in RIG:                                                            # per fisheye: scale from its centre view
        d0, K0 = depth[f"{c}_0"]; s = ground_scale(d0, K0, view[f"{c}_0"]["valid"], RIG[c][2]); sc[c] = s
    good = [s for s in sc.values() if s]; fallback = float(np.median(good)) if good else 1.0
    for k in VIEWS:
        d, K = depth[k]; depth[k] = (d * (sc[view[k]["cam"]] or fallback), K)
    rgb, hole, Z = av2_geom.Renderer(fr, depth, ego_box=(-2.5, 2.55, 1.05, 1.6)).render(Kch, w2c, W, H)
    gt = cv2.cvtColor(cv2.imread(gp), cv2.COLOR_BGR2RGB)
    m = ~hole & ~carm
    mse = ((rgb[m].astype(np.float32) - gt[m].astype(np.float32)) ** 2).mean()
    psnr = 10 * math.log10(255 ** 2 / max(mse, 1e-6))
    res.append({"frame": i, "psnr_covered": psnr, "coverage": float(m.sum() / (~carm).sum()),
                "scales": {c: (round(s, 3) if s else None) for c, s in sc.items()}})
    Image.fromarray(rgb).save(f"{out}/{j:04d}_in.png"); Image.fromarray((hole * 255).astype(np.uint8)).save(f"{out}/{j:04d}_hole.png")
    np.save(f"{out}/{j:04d}_depth.npy", Z.astype(np.float16)); Image.fromarray(gt).save(f"{out}/{j:04d}_gt.jpg", quality=95)
    if j == 0: Image.fromarray((carm * 255).astype(np.uint8)).save(f"{out}/car.png")
    torch.cuda.empty_cache()
    print(f"frame {i}: PSNR {psnr:.2f} dB on {res[-1]['coverage']:.0%} covered, scales {res[-1]['scales']}, {(time.time() - t0) / (j + 1):.1f} s/frame", flush=True)
json.dump({"frames": res, "mean_psnr_covered": float(np.mean([r["psnr_covered"] for r in res])),
           "mean_coverage": float(np.mean([r["coverage"] for r in res]))}, open(f"{out}/bench.json", "w"), indent=1)
print("done", np.mean([r["psnr_covered"] for r in res]), np.mean([r["coverage"] for r in res]))

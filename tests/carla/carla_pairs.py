"""CARLA chase-view training pairs from YOUR fisheye rig (the exam-matched data for run 5).

Per frame (every STRIDE-th): the 4 fisheyes → 12 virtual pinhole views → depth (DA3 with known rig poses + ground-plane
scale, exactly as on the car; or --gtdepth: CARLA's true range, for the diagnostic) → depth meshes → chase render.
Writes into <out>/ (names <rec>_<frame>):
  _in.png (render, holes black) _hole.png _gt.png (TRUE chase frame) _valid.png (our own car excluded)
  _veh.png  vehicles within 8 m of our car in the true frame (close-vehicle score)
  _prev.png/_prevok.png  the previous true frame warped into this view with true depth + exact poses (temporal training)
  _rdepth.npy  render depth (what the live system would use to warp its previous output)

    python carla_pairs.py <recording_dir> <out_dir> [stride] [--gtdepth]
"""
import glob, json, math, os, sys, time
import numpy as np, cv2, torch
sys.path.insert(0, os.path.expanduser("~/rv/distill")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import av2_geom

rec, out = sys.argv[1], sys.argv[2]; STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 2
GTD = "--gtdepth" in sys.argv
os.makedirs(out, exist_ok=True); rid = os.path.basename(rec.rstrip("/"))
cal = json.load(open(f"{rec}/calib.json")); poses = json.load(open(f"{rec}/poses.json")); fc = cal["fisheye"]; RIG = cal["rig_ourframe"]
VS, HFOV, YAWS = 768, 100.0, (-55.0, 0.0, 55.0)
av2_geom.SQ = VS; VIEWS = [f"{c}_{int(a)}" for c in RIG for a in YAWS]; av2_geom.CAMS = VIEWS
fv = VS / 2 / math.tan(math.radians(HFOV / 2)); Kv = np.array([[fv, 0, VS / 2], [0, fv, VS / 2], [0, 0, 1.0]])
VEH = [14, 15, 16, 18, 19]                     # CARLA semantic tags: car, truck, bus, motorcycle, bicycle

def basis(yaw, pitch):
    y, p = math.radians(yaw), math.radians(pitch)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([math.sin(y), -math.cos(y), 0.0]); return f, r, np.cross(f, r)
view = {}
jj, ii = np.mgrid[0:VS, 0:VS].astype(np.float32) + 0.5
ray = np.stack([(ii - VS / 2) / fv, (jj - VS / 2) / fv, np.ones_like(ii)], -1); raylen = np.linalg.norm(ray, axis=-1)
for c, (x, y, z, yaw, pitch) in RIG.items():
    f, r, d = basis(yaw, pitch); left = -r
    for a in YAWS:
        al = math.radians(a); f2 = math.cos(al) * f + math.sin(al) * left; r2 = math.cos(al) * r + math.sin(al) * f
        R = np.stack([r2, d, f2], 1); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [x, y, z]
        dirs = ray @ R.T; fw, rt, dn = dirs @ f, dirs @ r, dirs @ d
        th = np.arccos(np.clip(fw / np.linalg.norm(dirs, axis=-1), -1, 1)); s = np.maximum(np.hypot(rt, dn), 1e-9)
        mu = (fc["cx"] + fc["f"] * th * rt / s - 0.5).astype(np.float32); mv = (fc["cy"] + fc["f"] * th * dn / s - 0.5).astype(np.float32)
        view[f"{c}_{int(a)}"] = dict(T=T, K=Kv, mu=mu, mv=mv, valid=(th <= math.radians(fc["fov_deg"] / 2 - 2)).astype(np.uint8), cam=c)

W, H = cal["chase"]["W"], cal["chase"]["H"]; fl = H / 2 / math.tan(math.radians(cal["chase"]["fov_v"] / 2))
Kch = np.array([[fl, 0, W / 2], [0, fl, H / 2], [0, 0, 1.0]]); eye = np.array(cal["chase"]["eye"]); tgt = np.array(cal["chase"]["target"])
fwd = tgt - eye; fwd /= np.linalg.norm(fwd); rr = np.cross(fwd, [0, 0, 1.0]); rr /= np.linalg.norm(rr); up = np.cross(rr, fwd)
Rch = np.stack([rr, -up, fwd], 1); w2c = np.eye(4); w2c[:3, :3] = Rch.T; w2c[:3, 3] = -Rch.T @ eye
E = np.eye(4); E[:3, :3] = Rch; E[:3, 3] = eye
corners = np.array([[x, y, z] for x in (-2.40, 2.45) for y in (-0.98, 0.98) for z in (0.0, 1.35)])
q = (corners - eye) @ Rch; uvc = q[:, :2] / q[:, 2:] * fl + [W / 2, H / 2]
carm = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(carm, cv2.convexHull(uvc.astype(np.int32)), 1); carm = cv2.dilate(carm, np.ones((9, 9), np.uint8)) > 0
cj, ci = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
cray = np.stack([(ci - W / 2) / fl, (cj - H / 2) / fl, np.ones_like(ci)], -1)

def ue_matrix(loc, rot):
    yaw, pitch, roll = (math.radians(a) for a in rot)
    cy, sy, cr, sr, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    M = np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, loc[0]], [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, loc[1]],
                  [sp, -cp * sr, cp * cr, loc[2]], [0, 0, 0, 1.0]]); S = np.diag([1, -1, 1, 1.0]); return S @ M @ S
def wfc(i): return ue_matrix(poses[i]["loc"], poses[i]["rot"]) @ E

def ground_scale(dep, K, v, h):
    hh, ww = dep.shape; y_, x_ = np.mgrid[0:hh, 0:ww]
    P = np.stack([(x_ - K[0, 2]) / K[0, 0] * dep, (y_ - K[1, 2]) / K[1, 1] * dep, dep], -1)
    m = (y_ > hh * 0.5) & (cv2.resize(v, (ww, hh), interpolation=cv2.INTER_NEAREST) > 0); G = P[m][::7]
    if len(G) < 100: return None
    rng = np.random.default_rng(0); best, bi = None, 0
    for _ in range(300):
        a, b, c_ = G[rng.choice(len(G), 3, replace=False)]; n = np.cross(b - a, c_ - a); L = np.linalg.norm(n)
        if L < 1e-9: continue
        n /= L; inl = (np.abs((G - a) @ n) < 0.02 * np.median(G[:, 2])).sum()
        if inl > bi: bi, best = inl, (n, a)
    if bi < 0.3 * len(G): return None
    n, a = best; return h / abs(a @ n)

model = None
if not GTD:
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
idx = list(range(0, len(poses), STRIDE)); prev = None; meta = []; t0 = time.time()
for j, i in enumerate(idx):
    fish = {c: cv2.cvtColor(cv2.imread(f"{rec}/{c}/{i:04d}.jpg"), cv2.COLOR_BGR2RGB) for c in RIG}
    fr = {}
    for k, vv in view.items():
        img = cv2.remap(fish[vv["cam"]], vv["mu"], vv["mv"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT); img[vv["valid"] == 0] = 0
        fr[k] = {"img": img, "T": vv["T"], "K": vv["K"], "valid": vv["valid"]}
    try:
        if GTD:
            depth = {}
            for k, vv in view.items():
                rg = cv2.imread(f"{rec}/{vv['cam']}/{i:04d}_range.png", -1).astype(np.float32) / 100
                rv = cv2.remap(rg, vv["mu"], vv["mv"], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
                d = cv2.resize(rv / raylen, (378, 378), interpolation=cv2.INTER_NEAREST); d[d > 300] = 300
                Kd = Kv.copy(); Kd[:2] *= 378 / VS; depth[k] = (d.astype(np.float32), Kd)
        else:
            depth = av2_geom.depth_for(model, fr)
            sc = {}
            for c in RIG:
                d0, K0 = depth[f"{c}_0"]; sc[c] = ground_scale(d0, K0, view[f"{c}_0"]["valid"], RIG[c][2])
            good = [s for s in sc.values() if s]; fb = float(np.median(good)) if good else 1.0
            for k in VIEWS: d, K = depth[k]; depth[k] = (d * (sc[view[k]["cam"]] or fb), K)
    except Exception as e:
        print(f"frame {i}: skipped ({type(e).__name__})", flush=True); prev = None; continue
    rgb, hole, Z = av2_geom.Renderer(fr, depth, ego_box=(-2.5, 2.55, 1.05, 1.6)).render(Kch, w2c, W, H)
    gt = cv2.cvtColor(cv2.imread(f"{rec}/chase/{i:04d}.jpg"), cv2.COLOR_BGR2RGB)
    gz = np.load(f"{rec}/chase/{i:04d}_depth.npy").astype(np.float32); seg = cv2.imread(f"{rec}/chase/{i:04d}_seg.png", 0)
    P = (cray * gz[..., None]).reshape(-1, 3) @ E[:3, :3].T + E[:3, 3]
    near = (np.hypot(P[:, 0], P[:, 1]) < 8.0).reshape(H, W)
    veh = np.isin(seg, VEH) & near & ~carm
    n = f"{rid}_{i:04d}"
    cv2.imwrite(f"{out}/{n}_in.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)); cv2.imwrite(f"{out}/{n}_gt.png", cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
    cv2.imwrite(f"{out}/{n}_hole.png", hole.astype(np.uint8) * 255); cv2.imwrite(f"{out}/{n}_valid.png", (~carm).astype(np.uint8) * 255)
    cv2.imwrite(f"{out}/{n}_veh.png", veh.astype(np.uint8) * 255); np.save(f"{out}/{n}_rdepth.npy", Z.astype(np.float16))
    if prev is not None:                                    # previous TRUE frame warped into this view (true depth, exact poses)
        Q = (cray * gz[..., None]).reshape(-1, 3); M = np.linalg.inv(wfc(prev[0])) @ wfc(i); Q = Q @ M[:3, :3].T + M[:3, 3]
        u = Q[:, 0] / np.maximum(Q[:, 2], 1e-6) * fl + W / 2 - 0.5; v = Q[:, 1] / np.maximum(Q[:, 2], 1e-6) * fl + H / 2 - 0.5
        ok = ((Q[:, 2] > 0.3) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1) & (gz.reshape(-1) < 900)).reshape(H, W)
        wp = cv2.remap(prev[1], u.reshape(H, W).astype(np.float32), v.reshape(H, W).astype(np.float32), cv2.INTER_LINEAR)
        ok &= ~carm & (np.abs(wp.astype(np.float32) - gt).mean(-1) < 25)   # drop disocclusions / movers that changed
        cv2.imwrite(f"{out}/{n}_prev.png", cv2.cvtColor(wp, cv2.COLOR_RGB2BGR)); cv2.imwrite(f"{out}/{n}_prevok.png", ok.astype(np.uint8) * 255)
    prev = (i, gt)
    meta.append({"name": n, "frame": i, "holes": float(hole.mean()), "close_vehicle_px": float(veh.mean())})
    torch.cuda.empty_cache()
    if j % 10 == 0: print(f"{rid} frame {i}: holes {hole.mean():.0%}, close-vehicle px {veh.mean():.1%}, {(time.time() - t0) / (j + 1):.1f} s/frame", flush=True)
json.dump(meta, open(f"{out}/meta_{rid}{'_gtd' if GTD else ''}.json", "w"), indent=1)
print("done", len(meta), flush=True)

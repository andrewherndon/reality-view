"""T5f (GPU): 3D Gaussian splatting from the phone photos, initialised from DA3 (poses + depth).

Car frame throughout (same alignment as the viewer). Trains with gsplat, densifies with its default
strategy, writes a standard 3DGS .ply plus a few rendered views.

    python train_splat.py da3_12_hi.npz rig.json upright/ out/ [iters]
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

npz, rigp, photos, out = sys.argv[1:5]
ITERS = int(sys.argv[5]) if len(sys.argv) > 5 else 4000
UP = 2                                    # train at 2x DA3's resolution (~1512 px wide)
os.makedirs(out, exist_ok=True)
dev = "cuda"
d = np.load(npz)
names = [str(n) for n in d["names"]]
rig = json.load(open(rigp))               # {file: [x, y, z]} rough rig positions, for the car-frame alignment

# ---- align DA3 world → car frame (similarity on camera centres) ----
E, K, depth = d["extrinsic"], d["intrinsic"], d["depth"]
R, t = E[:, :, :3], E[:, :, 3]
C = np.einsum("nji,nj->ni", R, -t)
idx = [i for i, n in enumerate(names) if n in rig]
A, B = C[idx], np.array([rig[names[i]] for i in idx])
ma, mb = A.mean(0), B.mean(0); U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma) / len(A))
D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); Rm = U @ D @ Vt
s = (S * np.diag(D)).sum() / ((A - ma) ** 2).sum() * len(A); tm = mb - s * Rm @ ma

Hp, Wp = depth.shape[1:]
views = []
for i, n in enumerate(names):
    im = Image.open(f"{photos}/{n}").convert("RGB"); W0, H0 = im.size
    sc = max(Wp / W0, Hp / H0); ox = (W0 * sc - Wp) / 2; oy = (H0 * sc - Hp) / 2
    big = im.resize((round(W0 * sc * UP), round(H0 * sc * UP)), Image.LANCZOS)
    big = big.crop((round(ox * UP), round(oy * UP), round(ox * UP) + Wp * UP, round(oy * UP) + Hp * UP))
    img = torch.tensor(np.asarray(big), dtype=torch.float32, device=dev) / 255
    mask = (img.max(-1).values > 0.02).float()             # black padding (context shots) not supervised
    Rc = R[i] @ Rm.T; Cc = s * Rm @ C[i] + tm
    w2c = np.eye(4); w2c[:3, :3] = Rc; w2c[:3, 3] = -Rc @ Cc
    Ki = K[i].copy(); Ki[:2] *= UP
    views.append(dict(name=n, img=img, mask=mask, w2c=torch.tensor(w2c, dtype=torch.float32, device=dev),
                      K=torch.tensor(Ki, dtype=torch.float32, device=dev)))
H, W = Hp * UP, Wp * UP
print(f"{len(views)} views at {W}x{H}, scale {s:.3f}")

# ---- init from DA3 points ----
pts = d["points"].reshape(-1, 3); col = d["colors"].reshape(-1, 3).astype(np.float32) / 255
conf = d["depth_conf"].reshape(-1)
keep = (col.max(1) > 0.02) & (conf > np.percentile(conf, 20))
pts, col = (s * (Rm @ pts[keep].T)).T + tm, col[keep]
near = np.linalg.norm(pts[:, :2], axis=1) < 40
pts, col = pts[near], col[near]
sel = np.random.default_rng(0).choice(len(pts), min(400_000, len(pts)), replace=False)
pts, col = torch.tensor(pts[sel], dtype=torch.float32, device=dev), torch.tensor(col[sel], dtype=torch.float32, device=dev)
dist = torch.cdist(pts[::50][:20000], pts[::50][:20000]).topk(4, largest=False).values[:, 1:].mean().item()
N = len(pts)
params = torch.nn.ParameterDict({
    "means": pts.clone(),
    "scales": torch.full((N, 3), math.log(max(dist, 0.01)), device=dev),
    "quats": F.normalize(torch.randn(N, 4, device=dev), dim=-1),
    "opacities": torch.logit(torch.full((N,), 0.5, device=dev)),
    "sh0": ((col - 0.5) / 0.28209).unsqueeze(1),
    "shN": torch.zeros(N, 15, 3, device=dev),
}).to(dev)
lrs = {"means": 1.6e-4 * 10, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
opts = {k: torch.optim.Adam([params[k]], lr=v, eps=1e-15) for k, v in lrs.items()}
strategy = DefaultStrategy(refine_stop_iter=int(ITERS * 0.6), verbose=False)
strategy.check_sanity(params, opts)
state = strategy.initialize_state(scene_scale=10.0)


def render(w2c, K, sh_deg=3):
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    img, alpha, info = rasterization(params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
                                     torch.sigmoid(params["opacities"]), colors, w2c[None], K[None], W, H,
                                     sh_degree=sh_deg, packed=False, absgrad=False)
    return img[0].clamp(0, 1), info


t0 = time.time()
for it in range(ITERS):
    v = views[it % len(views)]
    sh = min(3, it // 1000)
    img, info = render(v["w2c"], v["K"], sh)
    strategy.step_pre_backward(params, opts, state, it, info)
    l1 = ((img - v["img"]).abs().mean(-1) * v["mask"]).sum() / v["mask"].sum()
    l1.backward()
    for o in opts.values():
        o.step(); o.zero_grad(set_to_none=True)
    strategy.step_post_backward(params, opts, state, it, info, packed=False)
    if it % 500 == 0 or it == ITERS - 1:
        print(f"it {it:5d}  L1 {l1.item():.4f}  gaussians {len(params['means']):,}  {time.time() - t0:.0f}s", flush=True)

# ---- export standard 3DGS ply ----
with torch.no_grad():
    m = params["means"].cpu().numpy(); n_ = len(m)
    fields = [m, np.zeros_like(m), params["sh0"].squeeze(1).cpu().numpy(),
              params["shN"].transpose(1, 2).reshape(n_, -1).cpu().numpy(),
              params["opacities"][:, None].cpu().numpy(), params["scales"].cpu().numpy(),
              F.normalize(params["quats"], dim=-1).cpu().numpy()]
    arr = np.concatenate(fields, 1).astype(np.float32)
    names_ = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{k}" for k in range(45)] + \
             ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    with open(f"{out}/scene.ply", "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n_).encode())
        fh.write("".join(f"property float {k}\n" for k in names_).encode())
        fh.write(b"end_header\n"); fh.write(arr.tobytes())
    print("wrote", f"{out}/scene.ply", n_, "gaussians")

    # ---- renders: training view check + chase / low views (car frame: x fwd, y left, z up) ----
    def look(eye, target):
        eye, target = np.array(eye, float), np.array(target, float)
        f = target - eye; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); dn = np.cross(f, r)
        Rw = np.stack([r, dn, f]); w2c = np.eye(4); w2c[:3, :3] = Rw; w2c[:3, 3] = -Rw @ eye
        return torch.tensor(w2c, dtype=torch.float32, device=dev)
    fx = W / 2 / math.tan(math.radians(35))
    Kc = torch.tensor([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    shots = {"chase": look([-9.1, 0, 4.5], [0.5, 0, 0.4]), "low": look([-6, 3.5, 1.4], [0, 0, 0.6]),
             "context": look([-13.2, -0.8, 1.6], [3, -0.6, 1.3])}
    for name, w2c in shots.items():
        Image.fromarray((render(w2c, Kc)[0].cpu().numpy() * 255).astype(np.uint8)).save(f"{out}/{name}.png")
    v = views[0]
    Image.fromarray((render(v["w2c"], v["K"])[0].cpu().numpy() * 255).astype(np.uint8)).save(f"{out}/train-{v['name']}.png")
print("done")

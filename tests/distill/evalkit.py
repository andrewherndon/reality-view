"""Evaluation shared by training and stand-alone scoring (review §3).

- AV2 pairs: covered-pixel and hole-pixel L2 + LPIPS (spatial LPIPS averaged inside each region), plus the identity
  baseline (the input itself) on covered pixels.
- CARLA (the real task: chase view, your fisheye rig, ground truth): PSNR + LPIPS on covered / hole pixels vs the GT
  chase frame (our own car masked), identity PSNR on covered pixels, and a GT-gated temporal metric: out[t−2] warped to
  t with GT chase depth + exact ego poses, scored only where the GT itself is consistent under the same warp
  (static, unoccluded); reported for holes, covered pixels, and as temporal fidelity |Δout − Δgt|.
"""
import glob, json, math, os
import numpy as np, cv2, torch
import lpips

_lp = None
def lp_spatial():
    global _lp
    if _lp is None: _lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).cuda().eval().requires_grad_(False)
    return _lp

def to_t(im): return torch.tensor(im, dtype=torch.float32).permute(2, 0, 1)[None].cuda() / 127.5 - 1

def region_stats(out, gt, masks):
    """out/gt uint8 HxWx3; masks name→bool HxW. Returns name→(L2 in [-1,1]², LPIPS mean, PSNR)."""
    lmap = lp_spatial()(to_t(out), to_t(gt))[0, 0].detach().cpu().numpy()
    d = (out.astype(np.float32) - gt.astype(np.float32)) / 127.5
    res = {}
    for k, m in masks.items():
        if m.sum() < 100: res[k] = (float("nan"),) * 3; continue
        mse = float((d[m] ** 2).mean()); mse255 = mse * 127.5 ** 2
        res[k] = (mse, float(lmap[m].mean()), 10 * math.log10(255 ** 2 / max(mse255, 1e-6)))
    return res

def prefill(img, hole, mode):
    if mode == "black" or not hole.any(): return img
    # normalised-convolution fill: blurred nearest colours, so the DiT never sees large constant black latents
    k = (~hole).astype(np.float32); acc = img.astype(np.float32) * k[..., None]; out = img.copy()
    for s in (4, 16, 64):
        num = cv2.GaussianBlur(acc, (0, 0), s); den = cv2.GaussianBlur(k, (0, 0), s)[..., None]
        fill = num / np.maximum(den, 1e-6); m = hole & (den[..., 0] > 1e-3) & (out.sum(-1) == 0)
        out[m] = np.clip(fill[m], 0, 255).astype(np.uint8)
    out[hole & (out.sum(-1) == 0)] = 110
    return out

# ---------------------------------------------------------------- CARLA
def ue_matrix(loc, rot):
    """CARLA Transform.get_matrix (UE, left-handed) → right-handed (y flipped) 4×4, our frame: x fwd, y left, z up."""
    yaw, pitch, roll = (math.radians(a) for a in rot)
    cy, sy, cr, sr, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    M = np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, loc[0]],
                  [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, loc[1]],
                  [sp, -cp * sr, cp * cr, loc[2]], [0, 0, 0, 1.0]])
    S = np.diag([1, -1, 1, 1.0]); return S @ M @ S

class Carla:
    def __init__(self, bench_dir, run_dir, stride=2):
        self.files = sorted(glob.glob(f"{bench_dir}/*_in.png")); self.stride = stride
        cal = json.load(open(f"{run_dir}/calib.json")); self.poses = json.load(open(f"{run_dir}/poses.json"))
        self.run = run_dir; self.car = cv2.imread(f"{bench_dir}/car.png", 0) > 127
        W, H = cal["chase"]["W"], cal["chase"]["H"]; self.W, self.H = W, H
        self.fl = H / 2 / math.tan(math.radians(cal["chase"]["fov_v"] / 2))
        eye, tgt = np.array(cal["chase"]["eye"]), np.array(cal["chase"]["target"])
        f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
        self.E = np.eye(4); self.E[:3, :3] = np.stack([r, -u, f], 1); self.E[:3, 3] = eye     # chase cam → ego
        jj, ii = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
        self.ray = np.stack([(ii - W / 2) / self.fl, (jj - H / 2) / self.fl, np.ones_like(ii)], -1)

    def frame(self, path):
        j = int(os.path.basename(path)[:4]); i = j * self.stride
        a = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB); hole = cv2.imread(path.replace("_in.png", "_hole.png"), 0) > 127
        gt = cv2.cvtColor(cv2.imread(path.replace("_in.png", "_gt.jpg")), cv2.COLOR_BGR2RGB)
        return i, a, hole, gt

    def world_from_cam(self, i):
        p = self.poses[i]; return ue_matrix(p["loc"], p["rot"]) @ self.E

    def warp_prev(self, img_prev, i_prev, i):
        z = np.load(f"{self.run}/chase/{i:04d}_depth.npy").astype(np.float32)
        P = self.ray * z[..., None]
        M = np.linalg.inv(self.world_from_cam(i_prev)) @ self.world_from_cam(i)
        Q = P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        u = Q[:, 0] / np.maximum(Q[:, 2], 1e-6) * self.fl + self.W / 2 - 0.5; v = Q[:, 1] / np.maximum(Q[:, 2], 1e-6) * self.fl + self.H / 2 - 0.5
        ok = ((Q[:, 2] > 0.3) & (u >= 0) & (u < self.W - 1) & (v >= 0) & (v < self.H - 1) & (z.reshape(-1) < 900)).reshape(self.H, self.W)
        w = cv2.remap(img_prev, u.reshape(self.H, self.W).astype(np.float32), v.reshape(self.H, self.W).astype(np.float32), cv2.INTER_LINEAR)
        return w, ok

    def score(self, model_fn, every=1, prefill_mode="black"):
        """model_fn(uint8 HxWx3 input) → uint8 output. Returns dict of means."""
        rows, prev = [], None
        for k, p in enumerate(self.files[::every]):
            i, a, hole, gt = self.frame(p)
            o = model_fn(prefill(a, hole, prefill_mode))
            cov = ~hole & ~self.car; hol = hole & ~self.car
            st = region_stats(o, gt, {"covered": cov, "hole": hol}); idn = region_stats(a, gt, {"covered": cov})
            row = {"frame": i, "psnr_cov": st["covered"][2], "psnr_hole": st["hole"][2], "lpips_cov": st["covered"][1],
                   "lpips_hole": st["hole"][1], "psnr_cov_identity": idn["covered"][2]}
            if prev is not None and i - prev[0] == self.stride * every:
                wo, ok = self.warp_prev(prev[1], prev[0], i); wg, _ = self.warp_prev(prev[2], prev[0], i)
                static = ok & ~self.car & (np.abs(gt.astype(np.float32) - wg).mean(-1) < 10)
                do = np.abs(o.astype(np.float32) - wo).mean(-1); dg = (gt.astype(np.float32) - wg)
                fid = np.abs((o.astype(np.float32) - wo) - dg).mean(-1)
                for nm, m in (("hole", static & hole), ("cov", static & ~hole)):
                    row[f"flicker_{nm}"] = float(do[m].mean()) if m.sum() > 100 else float("nan")
                row["temporal_fidelity"] = float(fid[static].mean()) if static.sum() > 100 else float("nan")
            rows.append(row); prev = (i, o, gt)
        keys = [k for k in rows[0] if k != "frame"] + ["flicker_hole", "flicker_cov", "temporal_fidelity"]
        return {k: float(np.nanmean([r.get(k, np.nan) for r in rows])) for k in dict.fromkeys(keys)}, rows

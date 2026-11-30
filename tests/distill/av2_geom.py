"""Corrected AV2 geometry for A-style renders (shared by av2_clip.py and av2_pairs.py).

Fixes (review 2026-11-29):
- Lens distortion: AV2 ring cameras have k1 ≈ −0.28 (barrel). Every photo is undistorted to a pinhole first
  (cv2, k1..k3; new K keeps the valid area).
- DA3 batch crop: DA3 centre-crops a mixed portrait/landscape batch to the smallest common shape. Every photo is now
  padded to the same square canvas (valid-area mask kept), so nothing is cropped; texture coordinates come from the
  intrinsics, not from i/w.
- Rolling capture: each camera is placed with the ego pose at ITS OWN timestamp, expressed in the reference ego frame;
  the lidar sweep likewise at its own timestamp (per-camera metric scale).
- Blending: cameras are weighted by source distance (1/d²) and feathered towards their image borders, instead of an
  equal-weight average of every camera within 5 % depth; textures are full-resolution with mipmaps.
"""
import io, subprocess
import numpy as np, pandas as pd, torch, cv2
import nvdiffrast.torch as dr
from PIL import Image
from scipy.spatial.transform import Rotation

CAMS = ["ring_front_center", "ring_front_left", "ring_front_right", "ring_side_left", "ring_side_right",
        "ring_rear_left", "ring_rear_right"]
SQ = 2048                                     # common square canvas (px) for every camera


def se3(qw, qx, qy, qz, tx, ty, tz):
    M = np.eye(4); M[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix(); M[:3, 3] = [tx, ty, tz]; return M


class Log:
    def __init__(self, split, log):
        self.S3 = f"s3://argoverse/datasets/av2/sensor/{split}/{log}/"; self.log = log
        intr = pd.read_feather(io.BytesIO(self.cat("calibration/intrinsics.feather"))).set_index("sensor_name")
        extr = pd.read_feather(io.BytesIO(self.cat("calibration/egovehicle_SE3_sensor.feather"))).set_index("sensor_name")
        p = pd.read_feather(io.BytesIO(self.cat("city_SE3_egovehicle.feather"))).sort_values("timestamp_ns")
        self.pt = p.timestamp_ns.to_numpy(); self.poses = p
        self.ego_from_cam = {c: se3(*extr.loc[c][["qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m"]]) for c in CAMS}
        self.K, self.dist, self.size = {}, {}, {}
        for c in CAMS:
            r = intr.loc[c]
            self.K[c] = np.array([[r.fx_px, 0, r.cx_px], [0, r.fy_px, r.cy_px], [0, 0, 1.0]])
            self.dist[c] = np.array([r.k1, r.k2, 0, 0, r.k3]); self.size[c] = (int(r.width_px), int(r.height_px))
        self.cam_ts = {c: self.ls(f"sensors/cameras/{c}/", ".jpg") for c in CAMS}
        self.lidar_ts = self.ls("sensors/lidar/", ".feather")
        # undistortion maps → pinhole with new K (valid area only), placed centred on the SQ×SQ canvas
        self.Knew, self.maps, self.valid = {}, {}, {}
        for c in CAMS:
            w, h = self.size[c]
            Kn, _ = cv2.getOptimalNewCameraMatrix(self.K[c], self.dist[c], (w, h), 0.0, (w, h))
            ox, oy = (SQ - w) // 2, (SQ - h) // 2
            Kc = Kn.copy(); Kc[0, 2] += ox; Kc[1, 2] += oy
            m1, m2 = cv2.initUndistortRectifyMap(self.K[c], self.dist[c], None, Kn, (w, h), cv2.CV_32FC1)
            self.Knew[c], self.maps[c] = Kc, (m1, m2, ox, oy)
            v = np.zeros((SQ, SQ), np.uint8); v[oy:oy + h, ox:ox + w] = 1
            self.valid[c] = v

    def cat(self, key):
        return subprocess.run(["aws", "s3", "cp", "--no-sign-request", self.S3 + key, "-"], capture_output=True, check=True).stdout

    def ls(self, prefix, suf):
        return np.array(sorted(int(l.split()[-1][:-len(suf)]) for l in subprocess.run(
            ["aws", "s3", "ls", "--no-sign-request", self.S3 + prefix], capture_output=True, text=True).stdout.splitlines()
            if l.endswith(suf)))

    def city_from_ego(self, t):
        i = int(np.searchsorted(self.pt, t)); i = min(max(i, 1), len(self.pt) - 1)
        a, b = self.poses.iloc[i - 1], self.poses.iloc[i]
        s = np.clip((t - a.timestamp_ns) / max(b.timestamp_ns - a.timestamp_ns, 1), 0, 1)
        Ma = se3(a.qw, a.qx, a.qy, a.qz, a.tx_m, a.ty_m, a.tz_m); Mb = se3(b.qw, b.qx, b.qy, b.qz, b.tx_m, b.ty_m, b.tz_m)
        from scipy.spatial.transform import Slerp
        R = Slerp([0, 1], Rotation.from_matrix([Ma[:3, :3], Mb[:3, :3]]))(s).as_matrix()
        M = np.eye(4); M[:3, :3] = R; M[:3, 3] = (1 - s) * Ma[:3, 3] + s * Mb[:3, 3]; return M

    @staticmethod
    def nearest(arr, t): return int(arr[np.argmin(np.abs(arr - t))])

    def frame(self, t_ref):
        """photos for the frame nearest t_ref: undistorted, padded to SQ×SQ; per camera its own capture time.
        Returns dict c → (img SQ×SQ×3, ref_ego_from_cam 4×4, Kc, valid)."""
        out = {}
        Cref_inv = np.linalg.inv(self.city_from_ego(t_ref))
        for c in CAMS:
            tc = self.nearest(self.cam_ts[c], t_ref)
            raw = np.asarray(Image.open(io.BytesIO(self.cat(f"sensors/cameras/{c}/{tc}.jpg"))).convert("RGB"))
            m1, m2, ox, oy = self.maps[c]; h, w = raw.shape[:2]
            und = cv2.remap(raw, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            img = np.zeros((SQ, SQ, 3), np.uint8); img[oy:oy + h, ox:ox + w] = und
            T = Cref_inv @ self.city_from_ego(tc) @ self.ego_from_cam[c]               # camera → reference ego
            out[c] = {"img": img, "T": T, "K": self.Knew[c], "valid": self.valid[c], "t": tc}
        return out

    def lidar_ref(self, t_ref):
        """lidar sweep nearest t_ref, in the reference ego frame (motion-corrected to t_ref)."""
        tl = self.nearest(self.lidar_ts, t_ref)
        L = pd.read_feather(io.BytesIO(self.cat(f"sensors/lidar/{tl}.feather")))[["x", "y", "z"]].to_numpy()
        M = np.linalg.inv(self.city_from_ego(t_ref)) @ self.city_from_ego(tl)
        return L @ M[:3, :3].T + M[:3, 3]


def depth_for(model, fr, process_res=756):
    """DA3 with known poses on the padded square photos (no batch crop); lidar-scaled per camera.
    Returns c → (depth h×w in metres, K at depth resolution)."""
    paths, E, K = [], [], []
    for k, c in enumerate(CAMS):
        p = f"/tmp/av2g_{k}.jpg"; Image.fromarray(fr[c]["img"]).save(p, quality=95); paths.append(p)
        E.append(np.linalg.inv(fr[c]["T"])); K.append(fr[c]["K"])
    pred = model.inference(paths, extrinsics=np.stack(E).astype(np.float32), intrinsics=np.stack(K).astype(np.float32),
                           process_res=process_res)
    return {c: (pred.depth[k].copy(), pred.intrinsics[k]) for k, c in enumerate(CAMS)}


def lidar_scale(depth, fr, L):
    for c in CAMS:
        d, K = depth[c]; E = np.linalg.inv(fr[c]["T"])
        pc = L @ E[:3, :3].T + E[:3, 3]; z = pc[:, 2]; ok = z > 1
        uv = pc[ok, :2] / z[ok, None] @ K[:2, :2].T + K[:2, 2]; h, w = d.shape
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        vm = cv2.resize(fr[c]["valid"], (w, h), interpolation=cv2.INTER_NEAREST)       # ignore lidar points that land in
        inb[inb] &= vm[uv[inb, 1].astype(int), uv[inb, 0].astype(int)] > 0              # the padding (biased front cam +5 %)
        dd = d[uv[inb, 1].astype(int), uv[inb, 0].astype(int)]; good = dd > 0.1
        depth[c] = (d * np.median(z[ok][inb][good] / dd[good]), K)


class Renderer:
    """per-camera depth meshes (cut at depth jumps, own-car box and padding removed) → any pinhole camera."""
    def __init__(self, fr, depth, ego_box=(-1.2, 4.2, 1.15, 2.0)):
        self.ctx = dr.RasterizeCudaContext(); self.meshes = []
        for c in CAMS:
            d, K = depth[c]; h, w = d.shape; T = fr[c]["T"]
            jj, ii = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
            pc = np.stack([(ii - K[0, 2]) / K[0, 0] * d, (jj - K[1, 2]) / K[1, 1] * d, d], -1).reshape(-1, 3)
            P = pc @ T[:3, :3].T + T[:3, 3]
            Kc = fr[c]["K"]                                                           # texture coords from intrinsics
            u = ((ii - K[0, 2]) / K[0, 0] * Kc[0, 0] + Kc[0, 2]) / SQ; v = ((jj - K[1, 2]) / K[1, 1] * Kc[1, 1] + Kc[1, 2]) / SQ
            val = cv2.resize(fr[c]["valid"], (w, h), interpolation=cv2.INTER_NEAREST).ravel() > 0
            x0, x1, hy, hz = ego_box
            egob = (P[:, 0] > x0) & (P[:, 0] < x1) & (np.abs(P[:, 1]) < hy) & (P[:, 2] < hz)
            g = np.arange(h * w).reshape(h, w)
            a, b, c_, e = g[:-1, :-1].ravel(), g[:-1, 1:].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel()
            z = d.ravel(); faces = []
            for fc in (np.stack([a, c_, b], 1), np.stack([b, c_, e], 1)):
                zz = z[fc]
                faces.append(fc[(zz.max(1) / np.maximum(zz.min(1), 1e-6) < 1.07) & ~egob[fc].any(1) & val[fc].all(1) & (zz.max(1) < 80)])
            # feather: distance of each depth pixel to the edge of the valid image area (normalised)
            vm = cv2.resize(fr[c]["valid"], (w, h), interpolation=cv2.INTER_NEAREST)
            fe = np.clip(cv2.distanceTransform(vm, cv2.DIST_L2, 3) / (0.08 * w), 0, 1).ravel()
            attr = np.stack([u.ravel(), v.ravel(), z, fe], 1)
            self.meshes.append((torch.tensor(np.c_[P, np.ones(len(P))], dtype=torch.float32, device="cuda"),
                                torch.tensor(np.concatenate(faces), dtype=torch.int32, device="cuda"),
                                torch.tensor(attr, dtype=torch.float32, device="cuda"),
                                torch.tensor(fr[c]["img"], dtype=torch.float32, device="cuda")[None].contiguous() / 255))

    def render(self, K, w2c, W, H):
        n, f = 0.1, 300.0
        P = np.array([[2 * K[0, 0] / W, 0, 2 * K[0, 2] / W - 1, 0], [0, 2 * K[1, 1] / H, 2 * K[1, 2] / H - 1, 0],
                      [0, 0, (f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, 1, 0]])
        mvp = torch.tensor(P @ w2c, dtype=torch.float32, device="cuda")
        layers, zbest = [], torch.full((H, W), 1e9, device="cuda")
        for V, F, A, tex in self.meshes:
            clip = (V @ mvp.T)[None]
            rast, rdb = dr.rasterize(self.ctx, clip, F, (H, W))
            at, at_da = dr.interpolate(A[None], rast, F, rast_db=rdb, diff_attrs=[0, 1])
            zc, _ = dr.interpolate(clip[..., 3:4].contiguous(), rast, F)
            col = dr.texture(tex, at[..., :2].contiguous(), at_da[..., :4].contiguous(), filter_mode="linear-mipmap-linear",
                             max_mip_level=6)[0]
            hit = rast[0, ..., 3] > 0; zk = torch.where(hit, zc[0, ..., 0], torch.full_like(zc[0, ..., 0], 1e9))
            wsrc = at[0, ..., 3].clamp(min=1e-3) ** 2 / at[0, ..., 2].clamp(min=0.5) ** 2    # feather² / source distance²
            layers.append((zk, col, hit, wsrc)); zbest = torch.minimum(zbest, zk)
        acc = torch.zeros(H, W, 3, device="cuda"); ws = torch.zeros(H, W, 1, device="cuda")
        for zk, col, hit, wsrc in layers:
            wk = ((hit & (zk < zbest * 1.05 + 0.1)).float() * wsrc)[..., None]; acc += col * wk; ws += wk
        hole = (ws[..., 0] <= 1e-9).cpu().numpy()
        rgb = (acc / ws.clamp(min=1e-9)).clamp(0, 1).cpu().numpy()
        rgb = np.round(rgb * 255).astype(np.uint8); rgb[hole] = 0
        return rgb, hole, np.where(hole, 0, zbest.cpu().numpy()).astype(np.float32)

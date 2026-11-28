"""Pipeline C (GEN3C) input: 2 key frames + a camera path, in the car frame (car cameras only).

Key frame 0: the dash photo, cropped above the hood to 1280x704 (GEN3C's resolution), with its DA3 depth.
  GEN3C starts its video from key frame 0's image, so it must be a real, clean photo.
Key frame 1: A's stage-1 chase render (all 9 cameras fused by A's mesh + multi-view texturing) with its depth pass
  and hole mask. GEN3C only uses the 2 best key frames per segment, so fusing the rig into one render is how all 9
  cameras reach it.
Path: 121 frames from the dash pose to the chase pose (smooth, frames 0-90), then held at the chase pose (91-120);
the last frame is GEN3C's chase view.

    .venv/bin/python tests/gen3c/make_npz.py → tests/gen3c/in/yard.npz
"""
import pathlib, sys
import numpy as np, cv2
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/layered"))
import common  # noqa: E402

W, H = 1280, 704
I = ROOT / "tests/gen3c/in"
cams = {c.key: c for c in common.load(level=False)}

def w2c(Rc2w, C):
    M = np.eye(4); M[:3, :3] = Rc2w.T; M[:3, 3] = -Rc2w.T @ C; return M

# ---- key frame 0: dash photo, top 60 % (above the hood), central columns to 1280:704
d = cams["dash"]; ph, pw = d.img.shape[:2]
y1 = int(0.6 * ph); cw = int(round(y1 * W / H)); x0 = (pw - cw) // 2
img0 = cv2.resize(d.img[:y1, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
sx, sy = W / cw, H / y1
K0 = np.array([[d.f[0] * pw * sx, 0, (d.c[0] * pw - x0) * sx], [0, d.f[1] * ph * sy, d.c[1] * ph * sy], [0, 0, 1]])
dep = cv2.resize(d.depth, (pw, ph), interpolation=cv2.INTER_LINEAR)[:y1, x0:x0 + cw]
dep0 = cv2.resize(dep, (W, H), interpolation=cv2.INTER_NEAREST)
lay = cv2.resize(d.layer, (pw, ph), interpolation=cv2.INTER_NEAREST)[:y1, x0:x0 + cw]
m0 = cv2.resize((lay != 2).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)  # sky: no depth
E0 = w2c(d.R.T, d.C)

# ---- key frame 1: A's stage-1 chase render (viewer capture), its depth pass and holes
eye, tgt = np.array([-9.1, 0, 4.5]), np.array([0.5, 0, 0.4])
f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
Rch = np.stack([r, -u, f], 1)
fl = H / 2 / np.tan(np.radians(35))
K1 = np.array([[fl, 0, W / 2], [0, fl, H / 2], [0, 0, 1]])
c1 = np.asarray(Image.open(I / "chase_color.png").convert("RGB"))
hole = (c1[..., 0].astype(int) - c1[..., 1] > 60) & (c1[..., 2].astype(int) - c1[..., 1] > 60)
hole = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
dp = np.asarray(Image.open(I / "chase_depth.png").convert("RGB")).astype(np.int64)
dep1 = ((dp[..., 0] * 65536 + dp[..., 1] * 256 + dp[..., 2]) / 1000.0).astype(np.float32)
m1 = (~hole & (dep1 > 0.3) & (dep1 < 200)).astype(np.float32)
img1 = np.where(hole[..., None], 0, c1)
E1 = w2c(Rch, eye)

# ---- path: dash → chase (smoothstep over frames 0..90), hold 91..120
T = 121; s = np.clip(np.arange(T) / 90, 0, 1); s = s * s * (3 - 2 * s)
slerp = Slerp([0, 1], Rotation.from_matrix([d.R.T, Rch]))
Rs = slerp(s).as_matrix(); Cs = (1 - s)[:, None] * d.C + s[:, None] * eye
w2cs = np.stack([w2c(Rs[i], Cs[i]) for i in range(T)])
Ks = (1 - s)[:, None, None] * K0 + s[:, None, None] * K1

to_t = lambda im: (np.asarray(im, np.float32).transpose(2, 0, 1) / 127.5 - 1)
np.savez(I / "yard.npz",
         images_key_frames=np.stack([to_t(img0), to_t(img1)]).astype(np.float32),
         depth_key_frames=np.stack([dep0, dep1])[:, None].astype(np.float32),
         mask_key_frames=np.stack([m0, m1])[:, None].astype(np.float32),
         K_key_frames=np.stack([K0, K1]).astype(np.float32),
         w2cs_key_frames=np.stack([E0, E1]).astype(np.float32),
         w2cs_all=w2cs.astype(np.float32), Ks_all=Ks.astype(np.float32))
Image.fromarray(img0.astype(np.uint8)).save(I / "key0_dash.png")
print(f"key0 dash {img0.shape}, depth median {np.median(dep0):.1f} m; key1 chase holes {hole.mean():.0%}; path {T} frames")

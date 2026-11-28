"""Pipeline D (GPU): Depth Anything 3's feed-forward Gaussian head on the 9 car photos, rendered at the chase camera.

DA3-GIANT predicts pixel-aligned 3D Gaussians in one forward pass (no per-scene optimisation). Its frame is mapped to
the car frame by a similarity between its predicted camera centres and ours (cams_car.json, from the 9-photo DA3
geometry), and the chase camera is rendered with DA3's own Gaussian rasteriser.

    python render_da3gs.py <upright_photo_dir> cams_car.json <out_dir>
"""
import json, os, sys, time
import numpy as np, torch
from PIL import Image
from depth_anything_3.api import DepthAnything3
from depth_anything_3.model.utils.gs_renderer import run_renderer_in_chunk_w_trj_mode

src, cj, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
J = json.load(open(cj)); files = list(J["cams"])
m = DepthAnything3.from_pretrained("depth-anything/DA3-GIANT").to("cuda")
paths = [f"{src}/{f}" for f in files]
torch.cuda.synchronize(); t = time.time()
pred = m.inference(paths, infer_gs=True, process_res=756)
torch.cuda.synchronize(); print(f"DA3-GIANT + Gaussian head, 9 images: {time.time() - t:.1f} s (incl. first-call warm-up)", flush=True)
g = pred.gaussians
E = np.asarray(pred.extrinsics)                                   # (N,3,4) or (N,4,4) world→camera
E = E[:, :3, :4]
if getattr(pred, "is_metric", False) and getattr(pred, "scale_factor", None) is not None:
    E = E.copy(); E[:, :3, 3] /= pred.scale_factor                 # same convention as DA3's own gs_video export
Cg = np.stack([-e[:, :3].T @ e[:, 3] for e in E])
Cc = np.array([J["cams"][f]["C"] for f in files])
ma, mb = Cg.mean(0), Cc.mean(0); A, B = Cg - ma, Cc - mb            # similarity gs-world → car
U, S, Vt = np.linalg.svd(B.T @ A / len(A)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (A ** 2).sum() * len(A); tt = mb - s * R @ ma
print(f"similarity residual {np.linalg.norm((s * (R @ Cg.T)).T + tt - Cc, axis=1).mean():.2f} m (mean over cameras)")

def render(c2w_car_R, eye_car, W, H, fov, name):
    C = R.T @ (np.array(eye_car) - tt) / s                          # chase centre in gs world
    Rc2w = R.T @ np.array(c2w_car_R)                               # camera axes in gs world
    w2c = np.eye(4); w2c[:3, :3] = Rc2w.T; w2c[:3, 3] = -Rc2w.T @ C
    fp = H / 2 / np.tan(np.radians(fov / 2)); K = np.array([[fp, 0, W / 2], [0, fp, H / 2], [0, 0, 1.0]])
    ex = torch.tensor(w2c, dtype=torch.float32, device=g.means.device)[None, None].repeat(1, 2, 1, 1)   # renderer wants ≥ 2 views
    ix = torch.tensor(K, dtype=torch.float32, device=g.means.device)[None, None].repeat(1, 2, 1, 1)
    torch.cuda.synchronize(); t0 = time.time()
    color, depth = run_renderer_in_chunk_w_trj_mode(gaussians=g, extrinsics=ex, intrinsics=ix, image_shape=(H, W),
                                                    chunk_size=1, trj_mode="original", use_sh=True, color_mode="RGB+D",
                                                    enable_tqdm=False)
    torch.cuda.synchronize(); ms = (time.time() - t0) * 1000
    img = (color[0, 0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img).save(f"{out}/{name}.png"); print(f"{name}: {W}x{H} rendered in {ms:.0f} ms")

for name, (W, H, fov) in J["views"].items():
    render(J["chase"]["R_c2w"], J["chase"]["eye"], W, H, fov, name)
# sanity: re-render one input view (front camera) from its own predicted pose
e = E[0]; c2w = e[:, :3].T; C0 = -c2w @ e[:, 3]
Hd = pred.depth.shape[1]
render(R @ c2w, s * R @ C0 + tt, 1024, 768, 2 * np.degrees(np.arctan(Hd / 2 / pred.intrinsics[0][1, 1])), "input0_front")
print("gaussians:", g.means.shape)

"""T5 (GPU side): Depth Anything 3 (nested giant+metric: poses + depth in metres) on the photos.
Writes the same .npz layout as run_vggt.py so analyze.py / ground_fit.py work unchanged.

    python run_da3.py <photo_dir> <out.npz> name1.jpg ...
"""
import sys, time
import numpy as np
import torch
from depth_anything_3.api import DepthAnything3

import os
photo_dir, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
RES = int(os.environ.get("DA3_RES", "504"))
t0 = time.time()
model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
print(f"model loaded in {time.time() - t0:.1f}s")
paths = [f"{photo_dir}/{n}" for n in names]
model.inference(paths, process_res=RES)             # warm-up
torch.cuda.synchronize(); t = time.time()
pred = model.inference(paths, process_res=RES)
torch.cuda.synchronize()
print(f"inference {len(names)} images: {(time.time() - t) * 1000:.0f} ms, peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
depth, K, E = pred.depth, pred.intrinsics, pred.extrinsics          # metres, (N,3,3), (N,3,4) w2c
N, H, W = depth.shape
jj, ii = np.mgrid[0:H, 0:W]
pts = np.empty((N, H, W, 3), np.float32)
for k in range(N):
    pc = np.stack([(ii - K[k, 0, 2]) / K[k, 0, 0] * depth[k], (jj - K[k, 1, 2]) / K[k, 1, 1] * depth[k], depth[k]], -1)
    R, tt = E[k, :, :3], E[k, :, 3]
    pts[k] = (pc - tt) @ R                            # camera → world: R^T (pc - t)
np.savez_compressed(out, names=np.array(names), extrinsic=E, intrinsic=K, depth=depth,
                    depth_conf=pred.conf, points=pts, colors=pred.processed_images)
print("saved", out, "depth range m:", float(np.percentile(depth, 5)), float(np.percentile(depth, 95)))

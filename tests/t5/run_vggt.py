"""T5 (GPU side): VGGT on the phone photos → camera poses, depth, point maps.

    python run_vggt.py <photo_dir> <out.npz> name1.jpg name2.jpg ...
"""
import sys, time
import numpy as np
import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

photo_dir, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
dev = "cuda"
t0 = time.time()
model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
print(f"model loaded in {time.time() - t0:.1f}s")
images = load_and_preprocess_images([f"{photo_dir}/{n}" for n in names], mode="pad").to(dev)
print("input", tuple(images.shape))
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    model(images[None])                                  # warm-up
    torch.cuda.synchronize(); t = time.time()
    pred = model(images[None])
    torch.cuda.synchronize()
print(f"inference {len(names)} images: {(time.time() - t) * 1000:.0f} ms, peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
depth = pred["depth"][0].float().cpu().numpy()             # (S,H,W,1)
extr, intr = extr[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
pts = unproject_depth_map_to_point_map(depth, extr, intr)  # from depth (usually cleaner than the point head)
np.savez_compressed(out, names=np.array(names), extrinsic=extr, intrinsic=intr, depth=depth[..., 0],
                    depth_conf=pred["depth_conf"][0].float().cpu().numpy(), points=pts,
                    colors=(images.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8))
print("saved", out)

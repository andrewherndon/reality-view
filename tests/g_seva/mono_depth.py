"""(GPU) DA3 monocular depth of a filled view, for tests/e1/lift.py.   python mono_depth.py fill-X.png → mono-X.npy"""
import sys, numpy as np, torch
from PIL import Image
from depth_anything_3.api import DepthAnything3
p = sys.argv[1]; W0, H0 = Image.open(p).size
m = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
pred = m.inference([p], process_res=756)
d = torch.tensor(pred.depth[0])[None, None].float()
d = torch.nn.functional.interpolate(d, size=(H0, W0), mode="bilinear", align_corners=False)[0, 0].numpy()
np.save(p.replace("fill-", "mono-").replace(".png", ".npy"), d.astype(np.float32)); print("mono depth median", float(np.median(d)))

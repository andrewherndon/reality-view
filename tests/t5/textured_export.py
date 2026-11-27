"""T5e: data for occlusion-aware multi-view texturing of the DA3 depth meshes.

Per car camera, in the car frame: world→camera rotation, centre, intrinsics mapped to the full-res
upright photo (DA3 stretches its input to its grid; portrait shots were padded to 4:3 first), the region of
the photo DA3 actually saw, and its depth map in metres (for visibility tests in the shader).

    .venv/bin/python tests/t5/textured_export.py tests/t5/out/da3_12.npz → tests/t4/viewer/da3tex.{json,bin}
"""
import json, pathlib, sys
import numpy as np
from PIL import Image, ImageOps

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t4"))
from rig import CAMERAS  # noqa: E402

PHOTOS = HERE.parents[1] / "photos"
d = np.load(sys.argv[1])
names = [str(n) for n in d["names"]]
E, K, depth = d["extrinsic"], d["intrinsic"], d["depth"]
R, t = E[:, :, :3], E[:, :, 3]
centers = np.einsum("nji,nj->ni", R, -t)
by_file = {v[0]: (k, v) for k, v in CAMERAS.items()}
idx = [i for i, n in enumerate(names) if n in by_file]
src = centers[idx]; dst = np.array([by_file[names[i]][1][1:4] for i in idx])
ma, mb = src.mean(0), dst.mean(0); A, B = src - ma, dst - mb
U, S, Vt = np.linalg.svd(B.T @ A / len(A)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
Rm = U @ D @ Vt; s = (S * np.diag(D)).sum() / (A ** 2).sum() * len(A); tm = mb - s * Rm @ ma

cams, blobs = [], []
for i in idx:
    key = by_file[names[i]][0]
    W, H = ImageOps.exif_transpose(Image.open(PHOTOS / names[i])).size
    Hp, Wp = depth.shape[1:]
    # DA3 input = photo (portrait: centre-padded with black to 4:3) STRETCHED to Wp x Hp — not cropped
    Wn = W if W >= H else round(H * 4 / 3); ox = (Wn - W) // 2
    k = K[i]
    cams.append({
        "key": key, "img": f"img/{key}.jpg",
        "R": (R[i] @ Rm.T).tolist(),                        # car → camera
        "C": (s * Rm @ centers[i] + tm).tolist(),
        "f": [k[0, 0] * Wn / (Wp * W), k[1, 1] / Hp],       # normalised to the full photo
        "c": [(k[0, 2] * Wn / Wp - ox) / W, k[1, 2] / Hp],
        "crop": [-ox / W, 0.0, (Wn - ox) / W, 1.0],         # the depth map's extent in photo coords
    })
    blobs.append((depth[i] * s).astype(np.float32))         # camera z in metres
out = HERE.parents[0] / "t4/viewer/da3tex"
np.stack(blobs).tofile(f"{out}.bin")
json.dump({"w": int(Wp), "h": int(Hp), "cams": cams}, open(f"{out}.json", "w"), indent=1, default=float)
for c in cams:
    print(f"{c['key']:11} centre {np.round(c['C'], 2)}  DA3 saw u {c['crop'][0]:.2f}–{c['crop'][2]:.2f} of the photo")

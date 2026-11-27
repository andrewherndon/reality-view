"""T10a: stitch the 6 cube faces into an equirectangular panorama + hole mask (car frame, eye at E).

Pano convention: column 0 = facing -x (behind), centre = +x (forward), left half = +y (driver side);
row 0 = straight up. Each face was rendered with three.js lookAt (camera looks at target, up vector given).
    .venv/bin/python tests/t10/stitch.py tests/t10/out   → pano.png, mask.png (white = hole)
"""
import sys, numpy as np
from PIL import Image
D = sys.argv[1]; W, H = 4096, 2048; FOV = 95
FACES = {"px": ([1, 0, 0], [0, 0, 1]), "py": ([0, 1, 0], [0, 0, 1]), "nx": ([-1, 0, 0], [0, 0, 1]),
         "ny": ([0, -1, 0], [0, 0, 1]), "pz": ([0, 0, 1], [1, 0, 0]), "nz": ([0, 0, -1], [1, 0, 0])}
lon = (0.5 - (np.arange(W) + 0.5) / W) * 2 * np.pi              # +y (left) on the left of the image
lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
lon, lat = np.meshgrid(lon, lat)
d = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
best = np.full((H, W), -1.0); out = np.zeros((H, W, 3), np.uint8); t = np.tan(np.radians(FOV / 2))
for k, (f, up) in FACES.items():
    f, up = np.array(f, float), np.array(up, float)
    r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
    im = np.asarray(Image.open(f"{D}/face-{k}.png").convert("RGB")); h, w = im.shape[:2]
    z = d @ f; x = (d @ r) / np.maximum(z, 1e-6) / t; y = (d @ u) / np.maximum(z, 1e-6) / t
    ok = (z > 0) & (np.abs(x) < 1) & (np.abs(y) < 1) & (z > best)
    px = np.clip(((x + 1) / 2 * w).astype(int), 0, w - 1); py = np.clip(((1 - y) / 2 * h).astype(int), 0, h - 1)
    out[ok] = im[py[ok], px[ok]]; best[ok] = z[ok]
c = out.astype(int)
hole = (c[..., 0] > 200) & (c[..., 2] > 200) & (c[..., 1] < 90)   # magenta (+ antialiased edges)
Image.fromarray(out).save(f"{D}/pano.png")
Image.fromarray((hole * 255).astype(np.uint8)).save(f"{D}/mask.png")
print(f"pano {W}x{H}, holes {hole.mean() * 100:.1f} %")

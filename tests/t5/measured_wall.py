"""T5c: adaptive bowl — wall distance per azimuth from measured depth (ground-fit cloud).

For each 10° sector: nearest above-ground structure (0.4–2.5 m tall points) outside the car,
10th percentile distance, smoothed; empty sectors interpolate. Writes WALL_MEASURED into the viewer config.

    .venv/bin/python tests/t5/measured_wall.py tests/t5/out/fit9-cloud.bin
"""
import json, pathlib, sys
import numpy as np

path = pathlib.Path(sys.argv[1])
n = json.load(open(path.with_suffix(".json")))["n"]
raw = np.fromfile(path, np.uint8)
P = raw[: n * 12].view(np.float32).reshape(n, 3)
r = np.hypot(P[:, 0], P[:, 1]); az = np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360
tall = (P[:, 2] > 0.4) & (P[:, 2] < 2.5) & (r > 2.6) & (r < 30)
bins = np.arange(0, 360, 10)
dist = np.full(len(bins), np.nan)
for k, a in enumerate(bins):
    sel = tall & (az >= a) & (az < a + 10)
    if sel.sum() > 30:
        dist[k] = np.percentile(r[sel], 10)
good = ~np.isnan(dist)
ext = np.concatenate([bins[good] - 360, bins[good], bins[good] + 360])
dist = np.interp(bins, ext, np.tile(dist[good], 3))
dist = np.clip(np.convolve(np.r_[dist[-1], dist, dist[0]], [0.25, 0.5, 0.25], "valid"), 3.0, 25.0)
wall = [[float(a + 5), round(float(d), 2)] for a, d in zip(bins, dist)]
wall = [[0.0, wall[-1][1]]] + wall + [[360.0, wall[0][1]]]
print("sector distances (m):", " ".join(f"{a:.0f}°:{d}" for a, d in wall[1:-1:3]))
cfgp = pathlib.Path(__file__).resolve().parents[1] / "t4/viewer/rig.json"
cfg = json.load(open(cfgp)); cfg["wall_measured"] = wall; json.dump(cfg, open(cfgp, "w"), indent=1)
print("wrote wall_measured to", cfgp)

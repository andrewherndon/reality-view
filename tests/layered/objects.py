"""Pipeline L, object layer: everything that is not ground, sky or our own car becomes a depth "card"
per camera, textured with that camera's own photo (no cross-camera blending → stays sharp).

Differences from the T5 depth mesh:
- triangles are cut at semantic boundaries too (car | lawn, tree | sky), not only at depth jumps, so a
  car's wheel never gets stretched down onto the grass and tree crowns get a real silhouette;
- ground and sky pixels are not part of any card (they have their own layers);
- each connected object is re-scaled so its bottom edge sits on the ground heightfield (where it touches
  ground in the image, the ray-ground intersection gives its true distance; monocular depth only has to
  get the shape right). This is what will let a small live depth model work on the real rig.

    .venv/bin/python tests/layered/objects.py   → tests/t4/viewer/layered/objects.{bin,json}
"""
import json
import numpy as np
from scipy import ndimage

from common import CAR, OUT, VIEWER, load, points, rays, sample


def sample_nearest(img, uv):
    return sample(img, uv, 0)

JUMP = 1.07          # max depth ratio inside a triangle
import os
STIXEL = os.environ.get("STIXEL", "1") == "1"
RESCALE = os.environ.get("RESCALE", "1") == "1"
LEVEL = os.environ.get("LEVEL", "1") == "1"
DUMP = os.environ.get("DUMP")            # analysis: save per-camera object points
NAME = "objects" if STIXEL else "objects-pixel"
MAX_R = 40.0
o = VIEWER / "layered"; o.mkdir(parents=True, exist_ok=True)
meta_g = json.load(open(OUT / "ground/meta.json"))
Hf = np.load(OUT / "ground/height.npy"); EXT, cell = meta_g["ext"], meta_g["cell"]


def height_at(x, y):
    return ndimage.map_coordinates(Hf, [(x + EXT) / cell - 0.5, (y + EXT) / cell - 0.5], order=1, mode="nearest")


def ground_hit(C, d):
    """distance along unnormalised rays d from C to the heightfield (fixed-point on z)."""
    t = np.full(d.shape[:-1], np.nan)
    down = d[..., 2] < -1e-4
    t[down] = -C[2] / d[down, 2]
    for _ in range(4):
        P = C + d * t[..., None]
        h = height_at(P[..., 0], P[..., 1])
        t = np.where(down, (h - C[2]) / np.where(down, d[..., 2], -1), np.nan)
    return t


cams = load(level=LEVEL)
dump = {}
gains = meta_g["gains"]
pos, uvs, tri, parts = [], [], [], []
base = 0
report = {}
for c in cams:
    P, lab, v = points(c)
    Hp, Wp = c.depth.shape
    wd, _ = rays(c, Hp, Wp)
    u = (np.arange(Wp) + 0.5) / Wp
    UV = np.stack(np.broadcast_arrays(u[None, :], v[:, :1] * np.ones((1, Wp))), -1)
    # ego car: vehicle pixels inside our footprint, and the dash camera's hood/dashboard
    inside_car = (np.abs(P[..., 1]) < CAR["width"] / 2 + 0.25) & (P[..., 0] > CAR["rear"] - 0.3) & \
                 (P[..., 0] < CAR["front"] + 0.3) & (P[..., 2] < 1.5)
    ego = ((lab == 4) & (c.depth < 3.0) & inside_car) | ((lab != 1) & (lab != 2) & (c.depth < 1.2))
    if c.key == "dash":
        ego |= v > 0.6
    obj = (lab != 1) & (lab != 2) & ~ego
    # ---- ground-contact rescale, per connected object (label- and depth-continuous)
    # components: split wherever the ADE class changes or depth jumps, so each car / tree / wall is its own
    sid = sample_nearest(c.seg, UV)
    brk = np.zeros_like(obj)
    for dy, dx in ((0, 1), (1, 0)):
        A_, B_ = (slice(None, Hp - dy), slice(None, Wp - dx)), (slice(dy, None), slice(dx, None))
        j = (sid[A_] != sid[B_]) | (np.maximum(c.depth[A_], c.depth[B_]) / np.minimum(c.depth[A_], c.depth[B_]) > JUMP)
        brk[A_] |= j; brk[B_] |= j
    comp, n = ndimage.label(obj & ~brk)
    near = ndimage.distance_transform_edt(comp == 0, return_distances=False, return_indices=True)
    comp = np.where(obj, comp[tuple(near)], 0)
    below_ground = np.zeros_like(obj); below_ground[:-1] = (lab[1:] == 1)
    contact = obj & below_ground
    tg = ground_hit(c.C, wd)                                    # camera-z per unit ray = t (rays have z_cam = 1)
    scale = np.ones(n + 1)
    fixed = 0
    for k in range(1, n + 1):
        m = (comp == k) & contact & np.isfinite(tg)
        if m.sum() >= 15:
            r = np.median(tg[m] / c.depth[m])
            if RESCALE and 0.6 < r < 1.6:
                scale[k] = r; fixed += 1
    Z = c.depth * scale[comp]
    if STIXEL:
        # stixels: every non-vehicle object becomes a vertical surface — one horizontal distance per image
        # column per object (median of its pixels, then median-smoothed along the columns). Foliage and
        # walls have noisy per-pixel depth that the chase view turns into long smears; vertical cards don't.
        rng_h = Z * np.hypot(wd[..., 0], wd[..., 1])                     # horizontal distance of each pixel
        col = np.broadcast_to(np.arange(Wp), (Hp, Wp))
        stx = obj & (lab != 4)
        key = np.where(stx, comp * Wp + col, -1)
        keys = np.unique(key[key >= 0])
        med = ndimage.median(rng_h, labels=key, index=keys)
        table = dict(zip(keys.tolist(), med))
        for k in np.unique(comp[stx]):                                   # smooth along columns, per object
            ks = [kk for kk in range(k * Wp, k * Wp + Wp) if kk in table]
            if len(ks) >= 5:
                v = ndimage.median_filter(np.array([table[kk] for kk in ks]), size=9, mode="nearest")
                table.update(zip(ks, v))
        r_new = np.vectorize(lambda kk: table.get(kk, np.nan), otypes=[float])(key)
        Z = np.where(stx & np.isfinite(r_new), r_new / np.maximum(np.hypot(wd[..., 0], wd[..., 1]), 1e-6), Z)
    Pw = c.C + wd * Z[..., None]
    ok = obj & (np.hypot(Pw[..., 0], Pw[..., 1]) < MAX_R) & (Pw[..., 2] > -0.3)
    if DUMP:
        dump[c.key] = Pw[ok & (c.depth < 15)][::3].astype(np.float32)
    g = np.arange(Hp * Wp).reshape(Hp, Wp)
    a, b, c_, e = g[:-1, :-1].ravel(), g[:-1, 1:].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel()
    z = Z.ravel(); okf = ok.ravel(); labf = comp.ravel()           # triangles never span two objects
    faces = []
    for f in (np.stack([a, c_, b], 1), np.stack([b, c_, e], 1)):
        zz = z[f]; ll = labf[f]
        keep = okf[f].all(1) & (zz.max(1) / np.maximum(zz.min(1), 1e-6) < JUMP) & (ll.min(1) == ll.max(1))
        faces.append(f[keep])
    f = np.concatenate(faces)
    used = np.unique(f); remap = -np.ones(Hp * Wp, np.int64); remap[used] = np.arange(len(used))
    parts.append({"key": c.key, "img": f"img/{c.key}.jpg", "first": int(sum(x.size for x in tri)),
                  "count": int(f.size), "gain": gains[c.key]})
    pos.append(Pw.reshape(-1, 3)[used].astype(np.float32)); uvs.append(UV.reshape(-1, 2)[used].astype(np.float32))
    tri.append((remap[f] + base).astype(np.uint32)); base += len(used)
    report[c.key] = {"objects": int(n), "rescaled_by_ground_contact": fixed,
                     "scale_median": float(np.median(scale[1:][scale[1:] != 1])) if fixed else 1.0}
    print(f"{c.key:10} {len(f):7,} triangles, {n:3} objects, {fixed:3} placed by ground contact "
          f"(median scale {report[c.key]['scale_median']:.2f})")

if DUMP:
    np.savez(DUMP, **dump); raise SystemExit
pos, uvs, tri = np.concatenate(pos), np.concatenate(uvs), np.concatenate(tri)
with open(o / f"{NAME}.bin", "wb") as fh:
    fh.write(pos.tobytes()); fh.write(uvs.tobytes()); fh.write(tri.tobytes())
json.dump({"nv": int(len(pos)), "ni": int(tri.size), "parts": parts, "report": report}, open(o / f"{NAME}.json", "w"), indent=1)
print(f"{len(pos):,} vertices, {tri.size // 3:,} triangles → {o / NAME}.bin")

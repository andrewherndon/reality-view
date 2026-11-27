"""T4: no-ML chase-view render. Project the car photos onto a bowl (flat ground, then a vertical
wall) and render a virtual camera; insert a simple box Mustang.

    .venv/bin/python tests/t4/bowl.py [--rig 4cam|all] [--wall fixed|azimuth] [--view chase|context|top]
"""
import argparse, math, pathlib
import numpy as np
from PIL import Image, ImageOps
from rig import CAMERAS, RIGS, WALL, CAR

ROOT = pathlib.Path(__file__).resolve().parents[2]
PHOTOS, OUT = ROOT / "photos", ROOT / "tests/t4/out"
SRC_W = 1200                      # source photos are downsampled to this width for speed


def axes(yaw, pitch):
    """Camera basis in world coords: right, down, forward (x right, y down, z forward in camera)."""
    y, p = math.radians(yaw), math.radians(pitch)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    right = np.array([math.sin(y), -math.cos(y), 0.0])
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd], 1)          # columns


class Source:
    def __init__(self, name):
        f, x, y, z, yaw, pitch = CAMERAS[name]
        im = ImageOps.exif_transpose(Image.open(PHOTOS / f)).convert("RGB")
        im = im.resize((SRC_W, round(SRC_W * im.height / im.width)), Image.LANCZOS)
        self.img = np.asarray(im).astype(np.float32) / 255
        self.h, self.w = self.img.shape[:2]
        self.f = 13 / 43.27 * math.hypot(self.w, self.h)
        self.C, self.R = np.array([x, y, z]), axes(yaw, pitch)
        # ego mask: the car's own red paint is not scene
        r, g, b = self.img[..., 0], self.img[..., 1], self.img[..., 2]
        self.valid = ~((r > 0.35) & (r > 1.6 * g) & (r > 1.6 * b))
        if name == "dash":                            # lower part is hood, wipers and dashboard
            self.valid[int(self.h * 0.62):] = False

    def sample(self, P):
        """Colour and weight for world points P (N,3)."""
        pc = (P - self.C) @ self.R                    # to camera coords
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.f * pc[:, 0] / z + self.w / 2
            v = self.f * pc[:, 1] / z + self.h / 2
        ok = (z > 0.05) & (u >= 0) & (u < self.w - 1) & (v >= 0) & (v < self.h - 1)
        ui, vi = np.clip(u, 0, self.w - 1).astype(int), np.clip(v, 0, self.h - 1).astype(int)
        ok &= self.valid[vi, ui]
        col = self.img[vi, ui]
        # prefer image centres (less stretch), fade out near edges
        rn = np.hypot((u - self.w / 2) / (self.w / 2), (v - self.h / 2) / (self.h / 2))
        w = np.where(ok, np.clip(1.2 - rn, 0.02, None) ** 3, 0)
        return col, w


def wall_radius(az_deg, mode):
    if mode == "fixed":
        return np.full_like(az_deg, 8.0)
    a = np.array([p[0] for p in WALL], float); r = np.array([p[1] for p in WALL], float)
    return np.interp(np.mod(az_deg, 360), a, r)


def bowl_points(o, d, mode, wall_h=6.0):
    """Intersect rays (origin o, dirs d (N,3)) with ground-then-wall bowl. Returns points, hit mask, t."""
    n = len(d)
    t = np.full(n, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(d[:, 2] < -1e-6, -o[2] / d[:, 2], np.inf)
    pg = o + tg[:, None] * d
    rg = np.hypot(pg[:, 0], pg[:, 1])
    on_ground = np.isfinite(tg) & (rg <= wall_radius(np.degrees(np.arctan2(pg[:, 1], pg[:, 0])), mode))
    t[on_ground] = tg[on_ground]
    # wall: solve |o_xy + t d_xy| = R(az), iterate az from the current hit estimate
    rest = ~on_ground
    oxy, dxy = o[:2], d[rest, :2]
    a = (dxy ** 2).sum(1); b = 2 * (dxy @ oxy); c0 = (oxy ** 2).sum()
    az = np.degrees(np.arctan2(dxy[:, 1], dxy[:, 0]))
    tw = np.full(rest.sum(), np.inf)
    for _ in range(4):
        R = wall_radius(az, mode)
        disc = b * b - 4 * a * (c0 - R * R)
        with np.errstate(invalid="ignore", divide="ignore"):
            tw = (-b + np.sqrt(np.maximum(disc, 0))) / (2 * a)
        p = oxy + tw[:, None] * dxy
        az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    pz = o[2] + tw * d[rest, 2]
    good = (tw > 0) & (pz >= 0) & (pz <= wall_h)
    # missed the wall: downward rays land on the ground beyond it, upward rays are sky (far away)
    tg_rest = tg[rest]
    tt = np.where(good, tw, np.where(np.isfinite(tg_rest), tg_rest, 1e4))
    t[rest] = tt
    return o + t[:, None] * d, t


def car_hit(o, d):
    """Ray vs a box Mustang (body) + a windshield slab; returns t and a shade (0..1)."""
    boxes = [((CAR["rear"], -CAR["width"] / 2, 0.17), (CAR["front"], CAR["width"] / 2, 0.95)),   # body
             ((0.10, -0.72, 0.95), (0.45, 0.72, 1.30))]                                          # windshield frame
    best = np.full(len(d), np.inf); shade = np.zeros(len(d))
    for lo, hi in boxes:
        lo, hi = np.array(lo), np.array(hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tmin = np.nanmax(np.minimum(t1, t2), 1); tmax = np.nanmin(np.maximum(t1, t2), 1)
        hit = (tmax >= tmin) & (tmax > 0) & (tmin < best)
        axis = np.argmax(np.minimum(t1, t2), 1)       # face hit -> crude lighting
        best = np.where(hit, tmin, best)
        shade = np.where(hit, np.choose(axis, [0.75, 0.6, 1.0]), shade)
    return best, shade


def render(rig, mode, view, W=1280):
    srcs = [Source(n) for n in RIGS[rig]]
    if view == "chase":      # Tesla-style: ~9 m behind, 4.5 m up
        H, C, R, f = 720, np.array([-9.1, 0, 4.5]), axes(0, -24), W / 2 / math.tan(math.radians(35))
    elif view == "context":  # matches photos/15-ft-back-context.jpg (handheld, portrait)
        W, H = 900, 1200
        # Mustang ~250 px wide in the 3000 px photo -> ~10.9 m away; car slightly left of centre; level
        C, R, f = np.array([CAR["rear"] - 10.9, -0.8, 1.6]), axes(0, -1), 13 / 43.27 * math.hypot(W, H)
    else:                    # top-down diagnostic
        H, C, R, f = 1280, np.array([0, 0, 18.0]), axes(0, -90), W / 2 / math.tan(math.radians(40))
        W = 1280
    jj, ii = np.mgrid[0:H, 0:W]
    rays = np.stack([(ii - W / 2) / f, (jj - H / 2) / f, np.ones_like(ii, float)], -1).reshape(-1, 3) @ R.T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    P, t = bowl_points(C, rays, mode)
    acc = np.zeros((len(rays), 3)); wsum = np.zeros(len(rays))
    for s in srcs:
        col, w = s.sample(P)
        acc += col * w[:, None] ** 2; wsum += w ** 2      # squared weights: sharper, fewer ghosts
    img = np.where(wsum[:, None] > 1e-6, acc / np.maximum(wsum, 1e-9)[:, None], np.array([0.12, 0.12, 0.14]))
    tc, shade = car_hit(C, rays)
    car = tc < t
    img[car] = np.array([0.78, 0.08, 0.07]) * shade[car, None]
    out = (np.clip(img, 0, 1) * 255).astype(np.uint8).reshape(H, W, 3)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{view}-{rig}-{mode}.jpg"
    Image.fromarray(out).save(path, quality=90)
    cover = (wsum > 1e-6).reshape(H, W) | car.reshape(H, W)
    print(f"{path.name}: {cover.mean() * 100:.0f}% of pixels covered")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", default="4cam"); ap.add_argument("--wall", default="azimuth")
    ap.add_argument("--view", default="chase")
    a = ap.parse_args()
    render(a.rig, a.wall, a.view)

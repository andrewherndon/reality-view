"""Aesthetic track: embrace the gaps. Each style turns holes / smears / uncertainty into a deliberate look instead of
hiding them. Applied per video frame on the chase view; temporal styles keep state across frames.

Inputs per clip (any subset): render = A render (camera pixels, holes exactly black), model = fill+fix output (run 5),
gt = ground truth (CARLA only, for reference). The hole mask comes from the render; an "uncertainty" map marks holes
plus smears (pixels whose texture is stretched: low local detail along strong single-direction gradients near holes).

    .venv/bin/python tests/styles/styles.py <clip_name> <render_dir> [model_dir] [gt_dir] [--frames N]
→ tests/t4/viewer/styles/<clip>/<style>/NNNN.jpg + styles.json
"""
import glob, json, math, os, sys
import numpy as np, cv2

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../t4/viewer/styles")
clip, rdir = sys.argv[1], sys.argv[2]
mdir = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else None
gdir = sys.argv[4] if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else None
NF = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 999
W_OUT = 960

def load(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
def files(d, pat="*.png"):
    return sorted(f for f in glob.glob(f"{d}/{pat}") if "_hole" not in f and "_gt" not in f and "_depth" not in f) if d else []

R = files(rdir, "*_in.png")[:NF]; M = files(mdir)[:NF] if mdir else []; G = (sorted(glob.glob(f"{gdir}/*_gt.png")) or sorted(glob.glob(f"{gdir}/*.jpg")))[:NF] if gdir else []
rng = np.random.default_rng(7)

# ------------------------------------------------------------------ helpers
def hole_of(img): return img.astype(np.int32).sum(-1) <= 3
def uncertainty(img, hole):
    """1 in holes, high on smears (stretched texture), falling off with distance from holes"""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    Jxx, Jyy, Jxy = (cv2.GaussianBlur(a, (0, 0), 4) for a in (gx * gx, gy * gy, gx * gy))
    tr = Jxx + Jyy + 1e-3; det = Jxx * Jyy - Jxy ** 2
    coher = np.sqrt(np.clip(1 - 4 * det / tr ** 2, 0, 1))          # 1 = single-direction streaks
    near = np.exp(-cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 3) / 40.0)
    u = np.clip(np.maximum(hole.astype(np.float32), coher * near * 1.4), 0, 1)
    return cv2.GaussianBlur(u, (0, 0), 3)
def pseudo_depth(H, W):
    """chase view: rows near the bottom are close; above the horizon (≈ 0.25 H) is far"""
    y = (np.arange(H) + 0.5)[:, None] / H
    d = np.where(y > 0.28, 1.0 / np.maximum(y - 0.18, 0.02), 60.0)
    return np.broadcast_to(np.clip(d, 1, 60), (H, W)).astype(np.float32)
def value_noise(H, W, scale, t, seed=0, octaves=3):
    """smooth animated noise (drifts over time), in [0, 1]"""
    out = np.zeros((H, W), np.float32); amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = scale / 2 ** o; gh, gw = int(H / s) + 3, int(W / s) + 3
        r = np.random.default_rng(seed + o * 101)
        a, b = r.random((gh, gw)).astype(np.float32), r.random((gh, gw)).astype(np.float32)
        ph = (t * (0.6 + 0.3 * o)) % 1.0
        g = a * (1 - ph) + b * ph
        out += amp * cv2.resize(g, (W + int(s) * 2, H + int(s) * 2), interpolation=cv2.INTER_CUBIC)[int(s * 0.5):int(s * 0.5) + H, int(t * 6 * (o + 1)) % int(s):int(t * 6 * (o + 1)) % int(s) + W]
        tot += amp; amp *= 0.5
    return np.clip(out / tot, 0, 1)
def to_u8(x): return np.clip(x, 0, 255).astype(np.uint8)
def melt(img, hole, fade=0.0035):
    """fill each hole pixel with the nearest seen pixel ABOVE it in its column (paint running down), darkening with
    distance; columns with nothing above take the nearest seen pixel below"""
    H, W = hole.shape; rows = np.arange(H)[:, None].repeat(W, 1)
    last = np.where(~hole, rows, -1); last = np.maximum.accumulate(last, axis=0)
    nxt = np.where(~hole, rows, H); nxt = np.minimum.accumulate(nxt[::-1], axis=0)[::-1]
    src = np.where(last >= 0, last, np.where(nxt < H, nxt, 0)); cols = np.arange(W)[None, :].repeat(H, 0)
    out = img[src, cols].astype(np.float32)
    dist = np.abs(rows - src).astype(np.float32)
    out = np.where(hole[..., None], out * np.clip(1 - dist * fade, 0.35, 1)[..., None], img.astype(np.float32))
    return out
def lum(x): return (x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114)

# ------------------------------------------------------------------ styles (each: name → fn(ctx) → image)
STY = {}
def style(name, stage, desc):
    def deco(fn): STY[name] = {"fn": fn, "stage": stage, "desc": desc}; return fn
    return deco

@style("fog_of_war", "geometry (A render)", "Volumetric fog: what no camera saw becomes drifting mist; real pixels fade into it with distance and "
       "uncertainty, like a strategy game's fog of war. The world 'resolves' as the cameras see it.")
def fog(c):
    img, hole, u, d, t = c["render"].astype(np.float32), c["hole"], c["u"], c["depth"], c["t"]
    H, W = hole.shape; n = value_noise(H, W, 180, t * 0.15, 3)
    fogc = np.array([196, 204, 214], np.float32) * (0.85 + 0.25 * n[..., None])
    dist = np.clip((d - 8) / 45, 0, 1)
    a = np.clip(np.maximum(u * (0.75 + 0.35 * n), dist * 0.65), 0, 1)[..., None]
    a = cv2.GaussianBlur(a[..., 0], (0, 0), 6)[..., None]
    base = cv2.GaussianBlur(img, (0, 0), 1.2) * 0.25 + img * 0.75
    return to_u8(base * (1 - a) + fogc * a)

@style("dark_fog", "geometry (A render)", "Darkening fog: what no camera saw sinks into slow, drifting charcoal smoke; real "
       "pixels dim and cool as uncertainty and distance grow, so the world fades out into night rather than into white mist.")
def dark_fog(c):
    img, hole, u, d, t = c["render"].astype(np.float32), c["hole"], c["u"], c["depth"], c["t"]
    H, W = hole.shape; n = value_noise(H, W, 160, t * 0.12, 5); n2 = value_noise(H, W, 60, t * 0.3, 8)
    smoke = np.array([16, 18, 24], np.float32) * (0.6 + 0.9 * n[..., None]) + np.array([10, 12, 18], np.float32) * n2[..., None]
    dist = np.clip((d - 6) / 40, 0, 1)
    a = np.clip(np.maximum(u * (0.8 + 0.4 * n), dist * 0.75), 0, 1)
    a = cv2.GaussianBlur(a, (0, 0), 7)[..., None]
    cool = img * np.array([0.92, 0.97, 1.05], np.float32)                     # cool the seen pixels slightly
    vign = 1 - 0.35 * cv2.GaussianBlur(np.clip(u, 0, 1), (0, 0), 25)[..., None]
    return to_u8(cool * vign * (1 - a) + smoke * a)

@style("abyss", "geometry (A render)", "Abyss: gaps become a deep void; the edges of what the cameras saw catch a faint cold glow, as if "
       "the scene were lit by the car itself. Minimal, moody, and completely honest about what's missing.")
def abyss(c):
    img, hole, u, d = c["render"].astype(np.float32), c["hole"], c["u"], c["depth"]
    H, W = hole.shape
    dist = np.clip((d - 4) / 30, 0, 1)
    light = np.clip(1 - np.maximum(u * 1.1, dist * 0.8), 0, 1)                 # "headlight" falloff
    light = cv2.GaussianBlur(light, (0, 0), 5)[..., None]
    rim = cv2.GaussianBlur(cv2.dilate(hole.astype(np.uint8), np.ones((5, 5))).astype(np.float32) - hole, (0, 0), 3)
    out = img * light ** 1.4 + np.array([40, 90, 140], np.float32) * rim[..., None] * 0.9
    out[hole] *= 0.05
    return to_u8(out)

@style("hologram", "geometry (A render)", "Holographic scan: known surfaces become a cyan wire-glow projection; unknown space is an empty "
       "blueprint grid with a sweeping scan line. Honest by design: you see exactly what the cameras measured.")
def holo(c):
    img, hole, t = c["render"], c["hole"], c["t"]; H, W = hole.shape
    g = lum(img.astype(np.float32))
    e = cv2.Canny(img, 60, 140).astype(np.float32); e = cv2.GaussianBlur(cv2.dilate(e, np.ones((2, 2))), (0, 0), 1.2)
    out = np.zeros((H, W, 3), np.float32); out[:] = (6, 12, 24)
    yy, xx = np.mgrid[0:H, 0:W]
    grid = ((xx % 32 == 0) | (yy % 32 == 0)).astype(np.float32) * 0.35
    out[hole] += np.array([20, 70, 110], np.float32) * grid[hole][:, None]
    surf = (~hole).astype(np.float32)[..., None]
    tint = np.stack([g * 0.15, g * 0.65, g * 0.85], -1)
    out = out * (1 - surf) + (out + tint * 0.8) * surf
    out += np.stack([e * 0.25, e * 0.9, e * 1.0], -1) * surf
    scan = (H * ((t * 0.35) % 1.0)); band = np.exp(-((yy - scan) / 18.0) ** 2)[..., None]
    out += band * np.array([30, 140, 170], np.float32) * (0.4 + surf)
    out *= (0.92 + 0.08 * (yy % 3 != 0))[..., None]                          # scanlines
    return to_u8(out)

@style("pixel_drip", "geometry (A render)", "Melting pixels: the image above each gap slowly drips down into it, streaking like wet paint, "
       "with chromatic fringing at the tear. Gaps read as the picture 'running' rather than missing.", )
def drip(c):
    img, hole, i = c["render"], c["hole"], c["i"]; H, W = hole.shape
    out = melt(img, hole)
    # per-column wobble: streaks slide down at different speeds over time
    sp = c["state"].setdefault("speed", np.random.default_rng(3).random(W).astype(np.float32))
    shift = ((i * (2 + 10 * sp)) % 40).astype(int)
    rows = (np.arange(H)[:, None] - shift[None, :]) % H
    wob = out[rows, np.arange(W)[None, :]]
    out = np.where(hole[..., None], out * 0.6 + wob * 0.4, out)
    streak = np.where(hole, 0.85 + 0.15 * np.sin(np.arange(W)[None, :] * 0.9 + sp[None, :] * 20), 1.0)[..., None]
    out *= streak
    edge = cv2.dilate(hole.astype(np.uint8), np.ones((11, 11))).astype(bool) & ~hole
    r = np.roll(out[..., 0], 5, axis=1); b = np.roll(out[..., 2], -5, axis=1)
    out[..., 0] = np.where(edge, r, out[..., 0]); out[..., 2] = np.where(edge, b, out[..., 2])
    return to_u8(out)

@style("datamosh", "geometry (A render), temporal", "Datamosh: gaps never refresh — they keep whatever passed through them, smearing "
       "into motion trails like a corrupted video codec. Real camera pixels stay sharp and current.")
def mosh(c):
    img, hole, st, u = c["render"].astype(np.float32), c["hole"], c["state"], c["u"]
    H, W = hole.shape
    prev = st.get("mosh")
    if prev is None: prev = melt(c["render"], hole)
    # drift the old canvas slightly (codec-style block motion), keep it in holes and uncertain areas
    bs = 16; dy = 2 + (c["i"] % 3)
    moved = np.roll(prev, dy, axis=0)
    blocks = np.random.default_rng(c["i"]).random((H // bs + 1, W // bs + 1)) < 0.08
    bm = np.kron(blocks, np.ones((bs, bs)))[:H, :W].astype(bool)
    moved[bm] = np.roll(moved, -bs // 2, axis=1)[bm]
    keep = np.clip(np.maximum(hole.astype(np.float32), u * 0.7), 0, 1)[..., None]
    moved = np.where((moved.sum(-1) < 6)[..., None], melt(c["render"], hole), moved)   # never show black
    out = img * (1 - keep) + moved * keep
    st["mosh"] = out
    q = np.round(out / 32) * 32                                               # posterised colour in the moshed areas
    out = out * (1 - keep * 0.35) + q * keep * 0.35
    return to_u8(out)

@style("voxel_world", "geometry (A render)", "Video-game voxel world: the scene is rebuilt from blocks whose size grows with uncertainty "
       "(sharp where cameras saw, chunky where they guessed); unseen space shows the 'unloaded chunk' void pattern.")
def voxel(c):
    img, hole, u = c["render"], c["hole"], c["u"]; H, W = hole.shape
    out = img.astype(np.float32).copy(); res = np.zeros_like(out)
    for bs, lo in ((32, 0.66), (16, 0.33), (8, 0.0)):
        small = cv2.resize(img, (W // bs, H // bs), interpolation=cv2.INTER_AREA)
        sm_h = cv2.resize(hole.astype(np.float32), (W // bs, H // bs), interpolation=cv2.INTER_AREA)
        blk = cv2.resize(small, (W // bs * bs, H // bs * bs), interpolation=cv2.INTER_NEAREST)
        blk = cv2.copyMakeBorder(blk, 0, H - blk.shape[0], 0, W - blk.shape[1], cv2.BORDER_REPLICATE).astype(np.float32)
        hv = cv2.resize(sm_h, (W // bs * bs, H // bs * bs), interpolation=cv2.INTER_NEAREST)
        hv = cv2.copyMakeBorder(hv, 0, H - hv.shape[0], 0, W - hv.shape[1], cv2.BORDER_REPLICATE)
        m = (u >= lo) & (hv < 0.5)
        res[m] = blk[m]; out[m] = blk[m]
    q = np.round(out / 24) * 24                                                # limited palette
    yy, xx = np.mgrid[0:H, 0:W]
    void = (((xx // 24 + yy // 24) % 2) * 18 + 22).astype(np.float32)
    q[hole] = np.stack([void * 0.9, void * 0.7, void * 1.4], -1)[hole]
    e = cv2.Canny(to_u8(q), 40, 100) > 0; q[e] *= 0.55                         # block outlines
    return to_u8(q)

@style("lidar_points", "geometry (A render)", "Point cloud: the world as glowing samples, dense and colour-true where the cameras saw it, "
       "sparse and drifting where they didn't. Gaps are simply where there are no points — no pretending.")
def points(c):
    img, hole, u, t, d = c["render"], c["hole"], c["u"], c["t"], c["depth"]; H, W = hole.shape
    out = np.zeros((H, W, 3), np.float32); out[:] = (8, 9, 14)
    r = np.random.default_rng(int(t * 10) % 3)
    n = 90000; ys = r.integers(0, H, n); xs = r.integers(0, W, n)
    keep = ~hole[ys, xs] & (r.random(n) > u[ys, xs] * 0.85)
    ys, xs = ys[keep], xs[keep]; col = img[ys, xs].astype(np.float32)
    size = np.clip(4.5 / np.sqrt(d[ys, xs]), 1, 3).astype(int)
    for s in (1, 2, 3):
        m = size == s
        for dy in range(s):
            for dx in range(s):
                yy, xx = np.clip(ys[m] + dy, 0, H - 1), np.clip(xs[m] + dx, 0, W - 1); out[yy, xx] = col[m] * 1.15
    glow = cv2.GaussianBlur(out, (0, 0), 3)
    return to_u8(out + glow * 0.6)

@style("ink_honest", "geometry + trained model", "Honest ink: real camera pixels in full colour; everything the model invented is drawn as "
       "a pencil-and-ink sketch, so you always know what is seen and what is imagined.")
def ink(c):
    if c["model"] is None: return None
    m, u = c["model"], c["u"]
    g = lum(m.astype(np.float32))
    inv = 255 - g; bl = cv2.GaussianBlur(inv, (0, 0), 6)
    sketch = np.clip(g * 255 / np.maximum(255 - bl, 1), 0, 255)                # colour-dodge pencil
    e = cv2.Canny(m, 50, 130).astype(np.float32); sketch = np.minimum(sketch, 255 - cv2.GaussianBlur(e, (0, 0), 0.8) * 0.8)
    paper = np.stack([sketch * 0.98, sketch * 0.95, sketch * 0.88], -1)
    a = np.clip(u * 1.2, 0, 1)[..., None]
    return to_u8(m.astype(np.float32) * (1 - a) + paper * a)

@style("dream_watercolor", "geometry + trained model", "Memory / watercolour: the model's fill is painted as soft desaturated washes that "
       "bleed into the paper edge, like a half-remembered place; seen surfaces stay crisp and saturated.")
def water(c):
    if c["model"] is None: return None
    m, u, t = c["model"].astype(np.float32), c["u"], c["t"]; H, W = u.shape
    wc = cv2.edgePreservingFilter(c["model"], flags=1, sigma_s=50, sigma_r=0.4).astype(np.float32)
    grey = lum(wc)[..., None]; wc = wc * 0.6 + grey * 0.4                         # desaturate
    paper = np.array([242, 236, 224], np.float32)
    wash = wc * 0.78 + paper * 0.22
    n = value_noise(H, W, 40, t * 0.05, 9)
    a = np.clip(u * 1.15, 0, 1); a = cv2.GaussianBlur(a, (0, 0), 6)
    bleed = np.clip((a - 0.15) * 4, 0, 1) * (1 - np.clip((a - 0.45) * 4, 0, 1)) * (0.5 + n)   # pigment pooling at the edge
    out = m * (1 - a[..., None]) + wash * a[..., None]
    out = out * (1 - 0.18 * bleed[..., None])
    grain = (value_noise(H, W, 8, 0, 4, octaves=1) - 0.5) * 12
    return to_u8(out + grain[..., None] * a[..., None])

@style("night_vision", "geometry (A render)", "Night-vision / thermal-scope look: phosphor green with noise and vignette; gaps become "
       "static, so missing data reads like sensor dropout rather than broken rendering.")
def nightvis(c):
    img, hole, i = c["render"], c["hole"], c["i"]; H, W = hole.shape
    g = lum(img.astype(np.float32)); g = cv2.equalizeHist(to_u8(g)).astype(np.float32)
    nz = np.random.default_rng(i).normal(0, 1, (H // 2, W // 2)).astype(np.float32); nz = cv2.resize(nz, (W, H))
    static = np.clip(128 + 60 * nz, 0, 255)
    v = np.where(hole, static * 0.5, g * 0.9 + nz * 10)
    yy, xx = np.mgrid[0:H, 0:W]; vign = 1 - 0.55 * (((xx - W / 2) / (W / 1.6)) ** 2 + ((yy - H / 2) / (H / 1.4)) ** 2)
    v = v * np.clip(vign, 0.2, 1)
    return to_u8(np.stack([v * 0.25, v * 1.0, v * 0.35], -1))

# ------------------------------------------------------------------ run
ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
if ONLY: STY = {k: v for k, v in STY.items() if k in ONLY}
state = {k: {} for k in STY}; n = len(R)
os.makedirs(f"{OUT}/{clip}", exist_ok=True)
H0, W0 = load(R[0]).shape[:2]; DEP = pseudo_depth(H0, W0)
for i, rp in enumerate(R):
    img = load(rp); hole = hole_of(img); u = uncertainty(img, hole)
    model = load(M[i]) if i < len(M) else None
    if model is not None and model.shape != img.shape: model = cv2.resize(model, (W0, H0))
    ctx = {"render": img, "hole": hole, "u": u, "depth": DEP, "t": i / 10.0, "i": i, "model": model}
    for name, sdef in STY.items():
        ctx["state"] = state[name]; o = sdef["fn"](ctx)
        if o is None: continue
        d = f"{OUT}/{clip}/{name}"; os.makedirs(d, exist_ok=True)
        cv2.imwrite(f"{d}/{i:04d}.jpg", cv2.cvtColor(cv2.resize(o, (W_OUT, round(W_OUT * H0 / W0)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    for nm, src in (("_render", img), ("_model", model), ("_gt", load(G[i]) if i < len(G) else None)):
        if src is None: continue
        d = f"{OUT}/{clip}/{nm}"; os.makedirs(d, exist_ok=True)
        cv2.imwrite(f"{d}/{i:04d}.jpg", cv2.cvtColor(cv2.resize(src, (W_OUT, round(W_OUT * H0 / W0)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if i % 20 == 0: print(clip, i, "/", n, flush=True)
prev = json.load(open(f"{OUT}/{clip}/styles.json")) if os.path.exists(f"{OUT}/{clip}/styles.json") else {"styles": []}
merged = {s_["id"]: s_ for s_ in prev["styles"]}
for k, v in STY.items():
    if os.path.isdir(f"{OUT}/{clip}/{k}"): merged[k] = {"id": k, "stage": v["stage"], "desc": v["desc"]}
order = ["dark_fog", "abyss", "fog_of_war", "hologram", "pixel_drip", "datamosh", "voxel_world", "lidar_points", "night_vision", "ink_honest", "dream_watercolor"]
json.dump({"clip": clip, "n": n, "styles": sorted(merged.values(), key=lambda x: order.index(x["id"]) if x["id"] in order else 99),
           "refs": [r for r in ("_render", "_model", "_gt") if os.path.isdir(f"{OUT}/{clip}/{r}")]}, open(f"{OUT}/{clip}/styles.json", "w"), indent=1)
print("done", clip)

"""Flow-aligned training targets (review §3, arm B): warp each real target photo into the A render's geometry on
covered pixels, so the model learns clean-up without re-painting camera pixels; holes keep the raw target (real content).

Per pair: DIS optical flow (MEDIUM, histogram-equalised grey) input → target and target → input; a covered pixel is
trusted where forward-backward error < FB_PX. Aligned target = target sampled at x + flow(x) on trusted covered pixels,
raw target elsewhere, blended over a feathered trust mask (no hard seam). Writes <name>_gta.png and align_scores.json
(per pair: trusted fraction of covered pixels, median |flow| before, median residual after on a second flow pass).

    python align_targets.py <pairs_dir> [n_procs] [--verify N]
"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np, cv2

FB_PX = float(os.environ.get("FB_PX", "8.0"))
PRESET = os.environ.get("PRESET", "fine")
d = sys.argv[1]; NP = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8
VERIFY = int(sys.argv[sys.argv.index("--verify") + 1]) if "--verify" in sys.argv else 0

def grey(im):
    return cv2.equalizeHist(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))

def flow(a, b):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    if PRESET == "fine":                     # full-res finest scale, more iterations and variational refinement
        dis.setFinestScale(0); dis.setGradientDescentIterations(25); dis.setVariationalRefinementIterations(10)
        dis.setPatchStride(3)
    return dis.calc(a, b, None)

def textured_median(f, mask, g):
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F)) > 20
    m = mask & lap
    return float(np.median(np.linalg.norm(f[m], axis=-1))) if m.sum() > 200 else float("nan")

def one(name):
    rd = lambda s, flag=cv2.IMREAD_COLOR: cv2.imread(f"{name}_{s}.png", flag)
    inp = cv2.cvtColor(rd("in"), cv2.COLOR_BGR2RGB); gt = cv2.cvtColor(rd("gt"), cv2.COLOR_BGR2RGB)
    hole = rd("hole", cv2.IMREAD_GRAYSCALE) > 127; valid = rd("valid", cv2.IMREAD_GRAYSCALE) > 127
    H, W = hole.shape
    covered = ~cv2.dilate(hole.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    gi, gg = grey(inp), grey(gt)
    f = flow(gi, gg); b = flow(gg, gi)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    mx, my = xs + f[..., 0], ys + f[..., 1]
    bb = cv2.remap(b, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e4)
    fb = np.linalg.norm(f + bb, axis=-1)
    inside = (mx >= 0) & (mx < W - 1) & (my >= 0) & (my < H - 1)
    trust = covered & (fb < FB_PX) & inside
    trust = cv2.morphologyEx(trust.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    warped = cv2.remap(gt, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w = cv2.GaussianBlur(trust.astype(np.float32), (0, 0), 3)[..., None]
    gta = np.round(w * warped + (1 - w) * gt).astype(np.uint8)
    cv2.imwrite(f"{name}_gta.png", cv2.cvtColor(gta, cv2.COLOR_RGB2BGR))
    cv2.imwrite(f"{name}_trust.png", (trust * 255).astype(np.uint8))   # covered pixels with a verified aligned target
    cov_valid = covered & valid
    r = {"name": os.path.basename(name), "trusted_frac": float(trust[cov_valid].mean()) if cov_valid.any() else 0.0,
         "flow_before_px": textured_median(f, cov_valid, gi)}
    if VERIFY:
        fa = flow(gi, grey(gta))
        r["residual_after_px"] = textured_median(fa, trust & valid, gi)
        r["residual_all_covered_px"] = textured_median(fa, cov_valid, gi)
    return r

if __name__ == "__main__":
    names = sorted(p[:-7] for p in glob.glob(f"{d}/*_in.png") if os.path.exists(p[:-7] + "_valid.png"))
    if VERIFY:
        rng = np.random.default_rng(0); names = list(rng.choice(names, VERIFY, replace=False))
    with Pool(NP) as pool:
        res = pool.map(one, names, chunksize=8)
    out = "align_verify.json" if VERIFY else "align_scores.json"
    json.dump(res, open(f"{d}/{out}", "w"))
    tf = np.array([r["trusted_frac"] for r in res]); fb_ = np.array([r["flow_before_px"] for r in res])
    print(f"{len(res)} pairs: trusted fraction of covered pixels median {np.nanmedian(tf):.2f}; "
          f"flow before median {np.nanmedian(fb_):.1f} px", flush=True)
    if VERIFY:
        ra = np.array([r["residual_after_px"] for r in res]); rc = np.array([r["residual_all_covered_px"] for r in res])
        print(f"residual on trusted px median {np.nanmedian(ra):.2f} (p90 {np.nanpercentile(ra, 90):.2f}); on ALL covered px median {np.nanmedian(rc):.1f} (p90 {np.nanpercentile(rc, 90):.1f})")

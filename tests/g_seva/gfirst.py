"""G-first composite for the chase view: G (SEVA) everywhere, A's real pixels only where A's best camera saw the
surface at >= screen resolution (viewer ?qualpass). G is colour-matched to A on the trusted region (Lab mean/std),
the trust map is smoothed into large regions, and our own car's footprint in G (a red blob) is replaced by the surrounding ground.

    .venv/bin/python tests/g_seva/gfirst.py   (inputs in tests/g_seva/out/afill/chase85, from the A+G steps)
→ tests/g_seva/out/gfirst/chase85/{fill-gfull.png, mask.png, depth.png, mono-gfull.npy} for tests/e1/lift.py, + preview
"""
import pathlib, shutil, sys
import cv2, numpy as np
from PIL import Image
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "t4"))
from rig import CAR  # noqa: E402

R = pathlib.Path(__file__).resolve().parent / "out"
I, O = R / "afill/chase85", R / "gfirst/chase85"; O.mkdir(parents=True, exist_ok=True)
a = np.asarray(Image.open(I / "color.png").convert("RGB")).astype(np.float32)
g = np.asarray(Image.open(I / "fill-gfull.png").convert("RGB")).astype(np.float32)
hole = np.asarray(Image.open(I / "mask.png")) > 127
H, W = hole.shape
r = np.asarray(Image.open(I / "qual.png").convert("RGB"))[..., 0] / 255 * 4; r[hole] = 0

# 1. trust map: smooth the log-ratio over ~1/40 of the frame, so A/G switch in regions, not speckles
lr = cv2.GaussianBlur(np.log(np.clip(r, 0.05, 8)).astype(np.float32), (0, 0), W / 40)
wA = np.clip((lr - np.log(0.9)) / (np.log(1.8) - np.log(0.9)), 0, 1) * (~hole)
wA = cv2.GaussianBlur(wA.astype(np.float32), (0, 0), 3)

# 2. colour-match G to A on the trusted region (Lab mean/std)
la = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
lg = cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
m = wA > 0.8
lg = (lg - lg[m].mean(0)) / (lg[m].std(0) + 1e-6) * la[m].std(0) + la[m].mean(0)
g = cv2.cvtColor(np.clip(lg, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

# 3. our car's footprint in the chase camera (box corners projected, hull, dilated): never from G
eye, tgt = np.array([-9.1, 0, 4.5]), np.array([0.5, 0, 0.4])
f = tgt - eye; f /= np.linalg.norm(f); rr = np.cross(f, [0, 0, 1.0]); rr /= np.linalg.norm(rr); up = np.cross(rr, f)
fp = H / 2 / np.tan(np.radians(85 / 2))
corners = np.array([[x, y, z] for x in (CAR["rear"], CAR["front"]) for y in (-CAR["width"] / 2, CAR["width"] / 2) for z in (0.0, 1.35)])
d = corners - eye
uv = np.stack([W / 2 + fp * (d @ rr) / (d @ f), H / 2 - fp * (d @ up) / (d @ f)], 1)
ego = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(ego, cv2.convexHull(uv.astype(np.int32)), 1)
ego = cv2.dilate(ego, np.ones((15, 15), np.uint8)) > 0                  # footprint + margin: not from G, not pulled
body = np.array([[x, y, z] for x in (CAR["rear"], CAR["front"]) for y in (-CAR["width"] / 2, CAR["width"] / 2) for z in (0.17, 0.95)]) - eye
ub = np.stack([W / 2 + fp * (body @ rr) / (body @ f), H / 2 - fp * (body @ up) / (body @ f)], 1)
box = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(box, cv2.convexHull(ub.astype(np.int32)), 1)
box = cv2.erode(box, np.ones((5, 5), np.uint8)) > 0                     # the car model itself covers these: lift nothing

# under/around our car: G draws its own red blob there → replace with the surrounding ground (OpenCV inpaint)
g = cv2.inpaint(g.astype(np.uint8), ego.astype(np.uint8), 25, cv2.INPAINT_TELEA).astype(np.float32)
comp = a * wA[..., None] + g * (1 - wA[..., None])
Image.fromarray(comp.astype(np.uint8)).save(O / "preview-2d.png")
Image.fromarray(g.astype(np.uint8)).save(O / "fill-gfull.png")
Image.fromarray(((wA < 0.5) & ~box).astype(np.uint8) * 255).save(O / "mask.png")
Image.fromarray(ego.astype(np.uint8) * 255).save(O / "nopull.png")
# same treatment for stage 4 (G fills A's holes only): no red blob under our car
f4 = np.asarray(Image.open(I / "fill-g.png").convert("RGB"))
Image.fromarray(cv2.inpaint(f4, (ego & hole).astype(np.uint8), 25, cv2.INPAINT_TELEA)).save(I / "fill-g.png")
m4 = np.asarray(Image.open(I / "mask.png")) > 127
Image.fromarray((m4 & ~box).astype(np.uint8) * 255).save(I / "mask-nobox.png")
shutil.copy(I / "depth.png", O / "depth.png"); shutil.copy(I / "mono-gfull.npy", O / "mono-gfull.npy")
print(f"A kept on {(wA >= 0.5).mean():.0%} of the frame, G on {(wA < 0.5).mean():.0%}; "
      f"colour shift G→A (Lab mean) {np.round(la[m].mean(0) - cv2.cvtColor(np.asarray(Image.open(I / 'fill-gfull.png').convert('RGB')), cv2.COLOR_RGB2LAB).astype(np.float32)[m].mean(0), 1)}")

"""Pipeline L (layered scene): shared loading of the 9 car cameras in the car frame.

Each camera: full-res upright photo, ADE20K segmentation (segment.py), DA3 depth (metres, camera z) and
pose aligned to the rig (same similarity fit as tests/t5/textured_export.py), intrinsics normalised to the
full photo: u = c + f * (x/z, y/z) in [0,1] photo coordinates.
"""
import pathlib, sys
import numpy as np
from PIL import Image, ImageOps

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/t4"))
from rig import CAMERAS, CAR  # noqa: E402

OUT = ROOT / "tests/layered/out"
VIEWER = ROOT / "tests/t4/viewer"
DA3 = ROOT / "tests/t5/out/da3_12_hi.npz"

# ADE20K class ids (0-based, as HF post-processing returns them) → layers
GROUND = [3, 6, 9, 11, 13, 29, 46, 52, 91, 94]    # floor road grass sidewalk earth field sand path dirt-track land
SKY = [2]
VEGETATION = [4, 17, 72]                          # tree plant palm
VEHICLE = [20, 80, 83, 102, 116, 127]             # car bus truck van motorbike bicycle


class Cam:
    pass


def load(photo_w=1600, level=True):
    d = np.load(DA3)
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
    global ALIGN
    ALIGN = {"R": Rm, "s": s, "t": tm, "npz": d, "names": names}   # DA3 frame → car frame (similarity)
    cams = []
    for i in idx:
        c = Cam()
        c.key, c.file = by_file[names[i]][0], names[i]
        im = ImageOps.exif_transpose(Image.open(ROOT / "photos" / names[i])).convert("RGB")
        c.W0, c.H0 = im.size
        c.img = np.asarray(im.resize((photo_w, round(photo_w * im.height / im.width)), Image.LANCZOS))
        c.seg = np.asarray(Image.open(OUT / "seg" / names[i].replace(".jpg", ".png")).resize(
            (c.img.shape[1], c.img.shape[0]), Image.NEAREST))
        Hp, Wp = depth.shape[1:]
        k = K[i]
        c.R = R[i] @ Rm.T                                   # car → camera
        c.C = s * Rm @ centers[i] + tm
        c.f = np.array([k[0, 0] / Wp, k[1, 1] / Hp])        # landscape car photos: DA3 grid = whole photo
        c.c = np.array([k[0, 2] / Wp, k[1, 2] / Hp])
        c.depth = (depth[i] * s).astype(np.float32)          # Hp x Wp, metres
        c.layer = labels_to_layer(c.seg)
        cams.append(c)
    if level:
        for c in cams:
            level_to_ground(c)
    return cams


def points(c):
    """DA3 depth → car-frame points (Hp, Wp, 3) and the layer label at each depth pixel."""
    Hp, Wp = c.depth.shape
    wd, _ = rays(c, Hp, Wp)
    v, u = (np.mgrid[0:Hp, 0:Wp] + 0.5) / np.array([Hp, Wp])[:, None, None]
    return c.C + wd * c.depth[..., None], sample(c.layer, np.stack([u, v], -1), 0), v


def level_to_ground(c, radius=10.0):
    """Per-camera ground self-calibration: fit a plane to this camera's ground pixels (robust IRLS) and
    rotate/shift the camera so that plane becomes z = 0. Makes all cameras agree on the ground (no
    seams in the ground mosaic) even when the joint DA3 poses disagree by 10-20 cm in height."""
    P, lab, v = points(c)
    g = (lab == 1) & (np.hypot(P[..., 0] - c.C[0], P[..., 1] - c.C[1]) < radius)
    if c.key == "dash":
        g &= v < 0.6
    if g.sum() < 2000:
        c.ground_fit = None
        return
    Q = P[g]; A = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]; w = np.ones(len(Q))
    for _ in range(12):
        sol = np.linalg.lstsq(A * w[:, None], Q[:, 2] * w, rcond=None)[0]
        r = Q[:, 2] - A @ sol; w = 1 / np.maximum(np.abs(r), 0.02)
    n = np.array([-sol[0], -sol[1], 1.0]); n /= np.linalg.norm(n)
    foot = np.array([c.C[0], c.C[1], sol[0] * c.C[0] + sol[1] * c.C[1] + sol[2]])
    # rotation taking n → +z (Rodrigues)
    ax = np.cross(n, [0, 0, 1.0]); sn = np.linalg.norm(ax); cs = n[2]
    if sn < 1e-9:
        Rc = np.eye(3)
    else:
        ax /= sn; Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Rc = np.eye(3) + sn * Kx + (1 - cs) * Kx @ Kx
    newC = Rc @ (c.C - foot) + np.array([foot[0], foot[1], 0.0])
    c.ground_fit = {"tilt_deg": float(np.degrees(np.arccos(cs))), "dz": float(-foot[2]),
                    "height": float(newC[2]), "mad_m": float(np.median(np.abs(r)))}
    c.C = newC
    c.R = c.R @ Rc.T


def project(c, P):
    """car-frame points (...,3) → photo uv in [0,1] (...,2), camera z (...)."""
    pc = (P - c.C) @ c.R.T
    z = pc[..., 2]
    uv = c.c + c.f * pc[..., :2] / np.maximum(z, 1e-6)[..., None]
    return uv, z


def rays(c, H, W):
    """unit ray directions in the car frame for an H x W grid over the photo, plus camera-z per unit ray."""
    v, u = (np.mgrid[0:H, 0:W] + 0.5) / np.array([H, W])[:, None, None]
    dc = np.stack([(u - c.c[0]) / c.f[0], (v - c.c[1]) / c.f[1], np.ones_like(u)], -1)
    return dc @ c.R, dc  # world dir (unnormalised, camera z = 1), camera-frame dir


def sample(img, uv, order=1):
    """bilinear sample an HxWxC (or HxW) array at uv in [0,1]."""
    import cv2
    H, W = img.shape[:2]
    mx = (uv[..., 0] * W - 0.5).astype(np.float32); my = (uv[..., 1] * H - 0.5).astype(np.float32)
    interp = cv2.INTER_LINEAR if order else cv2.INTER_NEAREST
    return cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)


def labels_to_layer(seg):
    """0 other/object, 1 ground, 2 sky, 3 vegetation, 4 vehicle"""
    L = np.zeros(seg.shape, np.uint8)
    L[np.isin(seg, GROUND)] = 1; L[np.isin(seg, SKY)] = 2
    L[np.isin(seg, VEGETATION)] = 3; L[np.isin(seg, VEHICLE)] = 4
    return L

"""DA3 frame → car frame, shared by every script: similarity to the rig (camera centres) + ONE global levelling.

With only the 9 car cameras (all at ~0.6–1.2 m height) the similarity fit barely constrains 'up': the DA3-9 world
came out tilted 2.6°/1.4° (0.45 m at 10 m). Levelling fits one plane to the ground pixels of all cameras together
(segmentation from tests/layered/out/seg) and rotates the whole scene so it is z = 0 — every camera gets the same
rotation, so cross-camera agreement is unchanged (unlike per-camera levelling, see RESULTS 'L').

    from align import car_transform; s, R, t = car_transform(npz)    # P_car = s * R @ P + t
    .venv/bin/python tests/t5/align.py tests/t5/out/da3_9_hi.npz      # → <npz stem>-car-cloud.{bin,json} (measured_wall input)
"""
import json, pathlib, sys
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t4"))
from rig import CAMERAS  # noqa: E402

SEG = HERE.parents[0] / "layered/out/seg"
GROUND = [3, 6, 9, 11, 13, 29, 46, 52, 91, 94]


def _umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (A ** 2).sum() * len(a)
    return s, R, mb - s * R @ ma


def car_transform(d, level=True, verbose=False):
    names = [str(n) for n in d["names"]]
    E = d["extrinsic"]; Rw, tw = E[:, :, :3], E[:, :, 3]
    centers = np.einsum("nji,nj->ni", Rw, -tw)
    by_file = {v[0]: v for v in CAMERAS.values()}
    idx = [i for i, n in enumerate(names) if n in by_file]
    s, R, t = _umeyama(centers[idx], np.array([by_file[names[i]][1:4] for i in idx]))
    if not level:
        return s, R, t
    Q = []
    for i in idx:
        P = d["points"][i]; Hp, Wp = P.shape[:2]
        seg = np.asarray(Image.open(SEG / names[i].replace(".jpg", ".png")).resize((Wp, Hp), Image.NEAREST))
        Pc = (s * (R @ P.reshape(-1, 3).T)).T + t
        C = s * R @ centers[i] + t
        g = np.isin(seg, GROUND).ravel() & (np.linalg.norm(Pc - C, axis=1) < 10)
        if names[i] == "dash-wide.jpg":
            g &= (np.arange(Hp * Wp) // Wp) < 0.6 * Hp
        Q.append(Pc[g][::5])
    Q = np.concatenate(Q); A = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]; w = np.ones(len(Q))
    for _ in range(12):
        sol = np.linalg.lstsq(A * w[:, None], Q[:, 2] * w, rcond=None)[0]
        w = 1 / np.maximum(np.abs(Q[:, 2] - A @ sol), 0.03)
    n = np.array([-sol[0], -sol[1], 1.0]); n /= np.linalg.norm(n)
    ax = np.cross(n, [0, 0, 1.0]); sn = np.linalg.norm(ax)
    if sn < 1e-9:
        Rl = np.eye(3)
    else:
        ax /= sn; K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Rl = np.eye(3) + sn * K + (1 - n[2]) * K @ K
    tl = np.array([0, 0, -(Rl @ np.array([0, 0, sol[2]]))[2]])
    if verbose:
        print(f"levelling: {np.degrees(np.arccos(n[2])):.2f}° tilt removed, ground at car {sol[2]:+.2f} m → 0")
    return s, Rl @ R, Rl @ t + tl


if __name__ == "__main__":
    p = pathlib.Path(sys.argv[1]); d = np.load(p)
    s, R, t = car_transform(d, verbose=True)
    names = [str(n) for n in d["names"]]
    by_file = {v[0] for v in CAMERAS.values()}
    P = np.concatenate([d["points"][i].reshape(-1, 3) for i, n in enumerate(names) if n in by_file])
    C = np.concatenate([d["colors"][i].reshape(-1, 3) for i, n in enumerate(names) if n in by_file])
    P = (s * (R @ P.T)).T + t
    keep = np.hypot(P[:, 0], P[:, 1]) < 30
    out = p.with_name(p.stem + "-car-cloud")
    np.concatenate([P[keep].astype(np.float32).ravel().view(np.uint8), C[keep].astype(np.uint8).ravel()]).tofile(f"{out}.bin")
    json.dump({"n": int(keep.sum())}, open(f"{out}.json", "w"))
    print(f"{keep.sum():,} points → {out}.bin")

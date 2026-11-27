"""T6b/T7b: difix_ref with a size-matched reference, hole pre-fill + Difix, and fp16 timings.

    cd Difix3D/src && PYTHONPATH=. python ../../run_difix2.py <in_dir> <out_dir>
"""
import glob, os, sys, time
import cv2
import numpy as np
import torch
from PIL import Image
from diffusers.utils import load_image
from pipeline_difix import DifixPipeline

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
renders = sorted(glob.glob(f"{src}/*.png"))
kw = dict(num_inference_steps=1, timesteps=[199], guidance_scale=0.0)
HOLE = np.array([28, 31, 36])                       # the viewer's "no camera" colour


def fit(img, size):
    """Centre-crop to the target aspect, then resize."""
    w, h = img.size; tw, th = size
    s = max(tw / w, th / h); img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    l, t = (img.width - tw) // 2, (img.height - th) // 2
    return img.crop((l, t, l + tw, t + th))


def prefill(img):
    """Cheap inpaint of the black holes (OpenCV Telea) so Difix has something to refine."""
    a = np.asarray(img.convert("RGB"))
    mask = (np.abs(a.astype(int) - HOLE).sum(-1) < 12).astype(np.uint8) * 255
    small = cv2.resize(a, None, fx=0.25, fy=0.25); msmall = cv2.resize(mask, None, fx=0.25, fy=0.25)
    fill = cv2.resize(cv2.inpaint(small, msmall, 9, cv2.INPAINT_TELEA), (a.shape[1], a.shape[0]))
    out = np.where(mask[..., None] > 0, fill, a)
    return Image.fromarray(out), mask.mean() / 255


for variant in ["difix", "difix_ref"]:
    pipe = DifixPipeline.from_pretrained(f"nvidia/{variant}", trust_remote_code=True, torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for path in renders:
        img = load_image(path)
        ref = fit(load_image(f"{src}/ref-context-photo.jpg" if "context" in path else f"{src}/ref-dash.jpg"), img.size)
        extra = {"ref_image": ref} if variant == "difix_ref" else {}
        base = os.path.basename(path)[:-4]
        if variant == "difix_ref":
            pipe("remove degradation", image=img, **extra, **kw).images[0].resize(img.size).save(f"{dst}/{base}-difix_ref.png")
        filled, frac = prefill(img)
        filled.save(f"{dst}/{base}-prefill.png")
        pipe("remove degradation", image=filled, **extra, **kw).images[0].resize(img.size).save(f"{dst}/{base}-prefill-{variant}.png")
        print(f"{base}: holes {frac:.0%} → done ({variant})")
    for w, h in [(512, 288), (768, 432), (1024, 576)]:
        img = load_image(renders[0]).resize((w, h))
        extra = {"ref_image": img} if variant == "difix_ref" else {}
        for _ in range(3):
            pipe("remove degradation", image=img, height=h, width=w, **extra, **kw)
        torch.cuda.synchronize(); t = time.time(); n = 10
        for _ in range(n):
            pipe("remove degradation", image=img, height=h, width=w, **extra, **kw)
        torch.cuda.synchronize()
        print(f"T7 {variant} fp16 {w}x{h}: {(time.time() - t) / n * 1000:.0f} ms/frame")
    del pipe; torch.cuda.empty_cache()

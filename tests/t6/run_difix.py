"""T6 + T7 (GPU side): Difix on the T4/T5 bowl renders, zero-shot; then a speed matrix.

    cd Difix3D/src && python ../../run_difix.py <in_dir> <out_dir>
"""
import glob, os, sys, time
import torch
from diffusers.utils import load_image
from pipeline_difix import DifixPipeline

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
renders = sorted(p for p in glob.glob(f"{src}/*.png"))
ref_photo = f"{src}/ref-context-photo.jpg"
kw = dict(num_inference_steps=1, timesteps=[199], guidance_scale=0.0)

for variant in ["difix", "difix_ref"]:
    pipe = DifixPipeline.from_pretrained(f"nvidia/{variant}", trust_remote_code=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for path in renders:
        img = load_image(path)
        extra = {}
        if variant == "difix_ref":
            # reference = nearest real photo: the context shot for the context view, else the dash (forward) photo
            extra["ref_image"] = load_image(ref_photo if "context" in path else f"{src}/ref-dash.jpg")
        out = pipe("remove degradation", image=img, **extra, **kw).images[0]
        name = os.path.basename(path).replace(".png", f"-{variant}.png")
        out.resize(img.size).save(f"{dst}/{name}")
        print("wrote", name)

    # ---- T7: speed matrix (this variant), fp16 weights as loaded, after warm-up ----
    for w, h in [(512, 288), (768, 432), (1024, 576)]:
        img = load_image(renders[0]).resize((w, h))
        extra = {"ref_image": load_image(ref_photo).resize((w, h))} if variant == "difix_ref" else {}
        for _ in range(3):
            pipe("remove degradation", image=img, height=h, width=w, **extra, **kw)
        torch.cuda.synchronize(); t = time.time(); n = 10
        for _ in range(n):
            pipe("remove degradation", image=img, height=h, width=w, **extra, **kw)
        torch.cuda.synchronize()
        print(f"T7 {variant} {w}x{h}: {(time.time() - t) / n * 1000:.0f} ms/frame "
              f"(dtype {pipe.unet.dtype if hasattr(pipe, 'unet') else '?'}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)")
    del pipe; torch.cuda.empty_cache()

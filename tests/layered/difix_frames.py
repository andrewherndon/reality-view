"""Pipeline L, optional per-frame polish (GPU): zero-shot Difix on the layered render, warm ms/frame.
    cd Difix3D/src && PYTHONPATH=. ~/difixenv/bin/python difix_frames.py <in_dir> <out_dir>"""
import os, sys, time, glob, torch
from PIL import Image
from pipeline_difix import DifixPipeline
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
p = DifixPipeline.from_pretrained("nvidia/difix", trust_remote_code=True, torch_dtype=torch.float16).to("cuda")
p.set_progress_bar_config(disable=True)
run = lambda im, w, h: p("remove degradation", image=im.resize((w, h), Image.LANCZOS), height=h, width=w,
                         num_inference_steps=1, timesteps=[199], guidance_scale=0.0).images[0]
for f in sorted(glob.glob(f"{src}/*.png")):
    im = Image.open(f).convert("RGB")
    for w, h in [(1024, 576)]:
        run(im, w, h); torch.cuda.synchronize(); t = time.time(); r = run(im, w, h); torch.cuda.synchronize()
        r.save(f"{out}/{os.path.basename(f)}"); print(f"{os.path.basename(f)} {w}x{h}: {(time.time() - t) * 1000:.0f} ms", flush=True)

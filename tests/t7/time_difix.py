"""T7: Difix ms/frame vs resolution on whatever GPU this runs on (fp16, after warm-up).

    cd Difix3D/src && PYTHONPATH=. python ../../time_difix.py <render.png>
"""
import sys, time
import torch
from diffusers.utils import load_image
from pipeline_difix import DifixPipeline

kw = dict(num_inference_steps=1, timesteps=[199], guidance_scale=0.0)
print(torch.cuda.get_device_name(0))
for variant in ["difix", "difix_ref"]:
    pipe = DifixPipeline.from_pretrained(f"nvidia/{variant}", trust_remote_code=True, torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for w, h in [(512, 288), (768, 432), (1024, 576)]:
        img = load_image(sys.argv[1]).resize((w, h))
        extra = {"ref_image": img} if variant == "difix_ref" else {}
        for _ in range(3):
            pipe("remove degradation", image=img, height=h, width=w, **extra, **kw)
        torch.cuda.synchronize(); t = time.time(); n = 10
        for _ in range(n):
            pipe("remove degradation", image=img, height=h, width=w, **extra, **kw)
        torch.cuda.synchronize()
        print(f"T7 {variant} fp16 {w}x{h}: {(time.time() - t) / n * 1000:.0f} ms/frame")
    del pipe; torch.cuda.empty_cache()

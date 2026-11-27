"""E2 (GPU): whole-frame cleanup of the final chase render — quality and warm ms/frame on this GPU.

    cd Difix3D/src && PYTHONPATH=. python ~/rv/e2/clean_frame.py chase.png out_dir
Methods: difix (1 step), sdxl-turbo img2img (2 steps), sdxl img2img (25 steps, upper bound), Real-ESRGAN x4 (from a small render).
"""
import os, sys, time, torch
from PIL import Image
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
base = Image.open(src).convert("RGB")
PROMPT = ("photo of a suburban driveway and front yard in autumn, brick house, parked white SUV, trees, "
          "blue sky, fallen leaves, natural daylight, sharp, photorealistic")
NEG = "blurry, smeared, distorted, cartoon, painting, text, watermark"
SIZES = [(512, 288), (1024, 576)]
log = open(f"{out}/timings-{os.environ.get('PART', 'all')}.txt", "w")
def rec(name, w, h, fn, n=5):
    img = base.resize((w, h), Image.LANCZOS)
    r = fn(img); r = fn(img)                              # warm-up
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): r = fn(img)
    torch.cuda.synchronize(); ms = (time.time() - t) / n * 1000
    r.resize((w, h)).save(f"{out}/{name}-{w}.png"); line = f"{name:12} {w}x{h}: {ms:6.0f} ms/frame"
    print(line, flush=True); log.write(line + "\n"); log.flush()
g = lambda: torch.Generator("cuda").manual_seed(0)
PART = os.environ.get("PART", "all")                     # difix needs old diffusers (separate venv): PART=difix | rest
print(torch.cuda.get_device_name(0)); log.write(torch.cuda.get_device_name(0) + "\n")

# 1) Difix (zero-shot, one step)
if PART in ("all", "difix"):
  from pipeline_difix import DifixPipeline
  p = DifixPipeline.from_pretrained("nvidia/difix", trust_remote_code=True, torch_dtype=torch.float16).to("cuda")
  p.set_progress_bar_config(disable=True)
  for w, h in SIZES:
    rec("difix", w, h, lambda im: p("remove degradation", image=im, height=h, width=w, num_inference_steps=1,
                                    timesteps=[199], guidance_scale=0.0).images[0])
  del p; torch.cuda.empty_cache()
if PART == "difix": sys.exit()

# 2) SDXL-Turbo img2img (strength 0.5 x 2 steps = 1 effective step)
from diffusers import AutoPipelineForImage2Image
p = AutoPipelineForImage2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16").to("cuda")
p.set_progress_bar_config(disable=True)
for w, h in SIZES:
    for st in (0.35, 0.5):
        rec(f"turbo-s{int(st * 100)}", w, h, lambda im: p(PROMPT, image=im, strength=st, num_inference_steps=4,
                                                          guidance_scale=0.0, generator=g()).images[0])
del p; torch.cuda.empty_cache()

# 3) SDXL base img2img, 25 steps (slow upper bound)
p = AutoPipelineForImage2Image.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16,
                                               variant="fp16").to("cuda")
p.set_progress_bar_config(disable=True)
for st in (0.3, 0.45):
    rec(f"sdxl-s{int(st * 100)}", 1024, 576, lambda im: p(PROMPT, negative_prompt=NEG, image=im, strength=st,
                                                          num_inference_steps=25, guidance_scale=6.0, generator=g()).images[0], n=2)
del p; torch.cuda.empty_cache()

# 4) Real-ESRGAN x4 on a 256x144 / 512x288 render → upscale (sharpness only)
import numpy as np
from spandrel import ModelLoader
m = ModelLoader().load_from_file(os.path.expanduser("~/rv/e2/RealESRGAN_x4plus.pth")).cuda().half().eval()
def esr(im):
    x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].cuda().half() / 255
    with torch.no_grad(): y = m(x)
    return Image.fromarray((y[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8))
for w, h in [(256, 144), (512, 288)]:
    rec("esrgan-x4", w, h, esr)
print("done")

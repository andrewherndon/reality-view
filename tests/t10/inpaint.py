"""T10b (GPU): fill the panorama's holes with a diffusion inpainting model; keep every real pixel.

    python inpaint.py pano.png mask.png out_dir [model]     model: sdxl (default) | flux
Writes fill-<model>-<seed>.png (full res, real pixels composited back over the generated ones).
"""
import sys, time, numpy as np, torch
from PIL import Image, ImageFilter
pano_p, mask_p, out = sys.argv[1:4]; MODEL = sys.argv[4] if len(sys.argv) > 4 else "sdxl"
PROMPT = ("360 degree equirectangular panorama photo, suburban front yard and driveway in late autumn, "
          "brick house, wooden fence, tall bare and leafy trees, overcast blue sky with soft clouds, "
          "grass with fallen leaves, natural daylight, photorealistic, sharp")
NEG = "text, watermark, people, cartoon, painting, blurry, distorted, duplicate house"
pano = Image.open(pano_p).convert("RGB"); W0, H0 = pano.size
mask = Image.open(mask_p).convert("L").filter(ImageFilter.MaxFilter(9))          # cover magenta fringes
# fill magenta with a neutral grey so it can't leak colour into the model
a = np.asarray(pano).copy(); a[np.asarray(mask) > 127] = 128; pano = Image.fromarray(a)
W, H = (2048, 1024)
src, msk = pano.resize((W, H), Image.LANCZOS), mask.resize((W, H), Image.NEAREST)
t = time.time()
if MODEL == "sdxl":
    from diffusers import AutoPipelineForInpainting
    pipe = AutoPipelineForInpainting.from_pretrained("diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                                                     torch_dtype=torch.float16, variant="fp16").to("cuda")
    kw = dict(prompt=PROMPT, negative_prompt=NEG, guidance_scale=7.0, strength=0.99, num_inference_steps=40)
else:
    from diffusers import FluxFillPipeline
    pipe = FluxFillPipeline.from_pretrained("black-forest-labs/FLUX.1-Fill-dev", torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    kw = dict(prompt=PROMPT, guidance_scale=30, num_inference_steps=40, max_sequence_length=512)
print(f"loaded {MODEL} in {time.time() - t:.0f}s", flush=True)
for seed in (0, 1):
    t = time.time()
    img = pipe(image=src, mask_image=msk, width=W, height=H, generator=torch.Generator("cuda").manual_seed(seed), **kw).images[0]
    print(f"seed {seed}: {time.time() - t:.0f}s", flush=True)
    big = img.resize((W0, H0), Image.LANCZOS)
    soft = mask.filter(ImageFilter.GaussianBlur(4))                                 # feathered seam
    Image.composite(big, Image.open(pano_p).convert("RGB"), soft).save(f"{out}/fill-{MODEL}-{seed}.png")

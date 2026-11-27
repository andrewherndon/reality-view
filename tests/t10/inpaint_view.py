"""T10d (GPU): inpaint a perspective view's holes, then monocular depth (DA3) on the filled image.

    python inpaint_view.py color.png mask.png out_dir [sdxl|flux] [seeds]  → fill-<seed>.png, mono-<seed>.npy
"""
import sys, time, numpy as np, torch
from PIL import Image, ImageFilter
col_p, mask_p, out = sys.argv[1:4]
MODEL = sys.argv[4] if len(sys.argv) > 4 else "sdxl"
SEEDS = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0").split(",")]
PROMPT = ("photo of a suburban front yard and driveway in late autumn, brick house with a dark shingle roof, "
          "white siding, wooden fence, tall autumn trees, clear blue sky with a few clouds, fallen leaves on grass, "
          "natural daylight, photorealistic, sharp, wide angle")
NEG = "text, watermark, people, cartoon, painting, blurry, hazy, fog, grey, washed out, distorted, duplicate, magenta"
img = Image.open(col_p).convert("RGB"); W0, H0 = img.size
mask = Image.open(mask_p).convert("L")
import cv2                                                  # pre-fill holes with surrounding colours, not grey
a = cv2.inpaint(np.asarray(img), (np.asarray(mask) > 127).astype(np.uint8), 15, cv2.INPAINT_TELEA)
img = Image.fromarray(cv2.GaussianBlur(a, (0, 0), 6) * (np.asarray(mask)[..., None] > 127) + np.asarray(img) * (np.asarray(mask)[..., None] <= 127))
W, H = 1344, 768                                            # ~1 MP, multiples of 64
src, msk = img.resize((W, H), Image.LANCZOS), mask.resize((W, H), Image.NEAREST)
t = time.time()
if MODEL == "sdxl":
    from diffusers import AutoPipelineForInpainting
    pipe = AutoPipelineForInpainting.from_pretrained("diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                                                     torch_dtype=torch.float16, variant="fp16").to("cuda")
    kw = dict(prompt=PROMPT, negative_prompt=NEG, guidance_scale=7.0, strength=0.999, num_inference_steps=40)
else:
    from diffusers import FluxFillPipeline
    pipe = FluxFillPipeline.from_pretrained("black-forest-labs/FLUX.1-Fill-dev", torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    kw = dict(prompt=PROMPT, guidance_scale=30, num_inference_steps=40, max_sequence_length=512)
fills = []
for seed in SEEDS:
    t = time.time()
    gen = pipe(image=src, mask_image=msk, width=W, height=H, generator=torch.Generator("cuda").manual_seed(seed), **kw).images[0]
    print(f"inpaint {MODEL} seed {seed}: {time.time() - t:.0f}s", flush=True)
    big = gen.resize((W0, H0), Image.LANCZOS)
    fill = Image.composite(big, Image.open(col_p).convert("RGB"), mask.filter(ImageFilter.GaussianBlur(2)))
    fill.save(f"{out}/fill-{seed}.png"); fills.append(seed)
del pipe; torch.cuda.empty_cache()
from depth_anything_3.api import DepthAnything3
m = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
for seed in fills:
    pred = m.inference([f"{out}/fill-{seed}.png"], process_res=756)
    d = torch.tensor(pred.depth[0])[None, None].float()
    d = torch.nn.functional.interpolate(d, size=(H0, W0), mode="bilinear", align_corners=False)[0, 0].numpy()
    np.save(f"{out}/mono-{seed}.npy", d.astype(np.float32)); print("mono depth", seed, float(np.median(d)))

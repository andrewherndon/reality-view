"""Pipeline S (GPU): screen-space cleanup of A's chase frame. Every step is conditioned on the frame itself, so
nothing can land in a different place than A's pixels (see RESULTS 'Why fills land in the wrong place').

  pass 1  holes (no camera saw it): SDXL inpainting, pre-filled with surrounding colour, conditioned on
          - the frame's own pixels around each hole (inpainting),
          - the real car photos through IP-Adapter (appearance from the cameras, not from a text description),
          - an automatic prompt = segmentation classes of the car photos (prompt.txt).
  pass 2  streaks (seen, but below 0.7x screen resolution — A's stretched ground/bushes): the same pipeline at
          strength 0.45 inside that mask only; layout/colour stay, texture is redone.
Camera pixels at >= screen resolution are never touched. Then Fixer runs on the result (separate env).

    python screen_fill.py <in_dir> <photo_dir> <out_dir> [seed]
"""
import os, sys, time
import numpy as np, cv2, torch
from PIL import Image
from diffusers import AutoPipelineForInpainting

src, photos, out = sys.argv[1:4]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
os.makedirs(out, exist_ok=True)
img = np.asarray(Image.open(f"{src}/color.png").convert("RGB"))
H0, W0 = img.shape[:2]
hole = np.asarray(Image.open(f"{src}/hole.png")) > 127
ratio = np.load(f"{src}/ratio.npy")
prompt = open(f"{src}/prompt.txt").read().strip()
NEG = "text, watermark, people, cartoon, painting, blurry, distorted, duplicate, magenta, black"
refs = [Image.open(f"{photos}/{n}").convert("RGB").resize((768, 576)) for n in
        ["dash-wide.jpg", "driver-standard.jpg", "front-grill.jpg", "passenger-forward-shift.jpg", "back.jpg"]]

pipe = AutoPipelineForInpainting.from_pretrained("diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                                                 torch_dtype=torch.float16, variant="fp16").to("cuda")
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl.bin")
pipe.set_ip_adapter_scale(0.6)
pipe.set_progress_bar_config(disable=True)
W, H = 1344, 768

def run(image, mask, strength, steps=30):
    src_im = Image.fromarray(image).resize((W, H), Image.LANCZOS)
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    g = torch.Generator("cuda").manual_seed(seed)
    r = pipe(prompt=prompt, negative_prompt=NEG, image=src_im, mask_image=m, ip_adapter_image=[refs],
             strength=strength, num_inference_steps=steps, guidance_scale=6.0, width=W, height=H, generator=g).images[0]
    return np.asarray(r.resize((W0, H0), Image.LANCZOS)).astype(np.float32)

# pass 1: holes, pre-filled with surrounding colour (Telea) so the model starts from the right average
pre = cv2.inpaint(img, hole.astype(np.uint8), 15, cv2.INPAINT_TELEA)
pre = np.where(hole[..., None], cv2.GaussianBlur(pre, (0, 0), 6), img)
run(pre, hole, 0.999, steps=4)                                         # warm-up
torch.cuda.synchronize(); t = time.time()
f1 = run(pre, hole, 0.999)
torch.cuda.synchronize(); t1 = time.time() - t
a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2)[..., None]
s1 = (f1 * a + img * (1 - a)).astype(np.uint8)
Image.fromarray(s1).save(f"{out}/s1_holes.png")

# pass 2: streaky camera pixels (below 0.7x screen resolution, smoothed into regions), strength 0.45
streak = cv2.GaussianBlur(((ratio < 0.7) & ~hole).astype(np.float32), (0, 0), 8)
streak = np.clip(streak * 1.6, 0, 1)
t = time.time()
f2 = run(s1, streak > 0.3, 0.45)
torch.cuda.synchronize(); t2 = time.time() - t
s2 = (f2 * streak[..., None] + s1 * (1 - streak[..., None])).astype(np.uint8)
Image.fromarray(s2).save(f"{out}/s2_streaks.png")
msg = (f"{torch.cuda.get_device_name(0)} seed {seed}: holes {hole.mean():.0%} → {t1:.1f} s; streaks "
       f"{(streak > 0.3).mean():.0%} → {t2:.1f} s (1344x768, 30 steps, IP-Adapter 0.6); prompt: {prompt}")
print(msg); open(f"{out}/timing.txt", "w").write(msg + "\n")

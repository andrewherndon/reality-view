"""Pipeline L, ground refinement (GPU): differential diffusion on the top-down ground texture.

Each texel gets its own generation strength from how much real detail the cameras captured there:
  s = 0     where the best camera saw >= 50 px/m (true 2 cm detail)   → kept exactly
  s ~ 0.6   where it was only seen stretched (~10 px/m)               → layout/colour kept, texture redone
  s = 0.95  where no camera saw the ground (behind objects, gaps)     → filled from the surroundings
Implemented on SDXL img2img: at every denoising step, texels whose strength is below the current noise
level are reset to the (noised) original — they only start changing once the noise level drops to their
strength (Levin & Fried, "Differential Diffusion", 2023). Generation happens only on the ground, in world
space: computed once per patch of ground and cached, so it can't flicker and it can't invent a house.

    python refine_ground.py <ground_dir> "<prompt>" [seed]   → <ground_dir>/bev-filled.png (+ timing)
"""
import sys, time
import numpy as np, torch, cv2
from PIL import Image
from diffusers import StableDiffusionXLImg2ImgPipeline

gdir, prompt = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
S = 1024                                                         # whole ±20 m BEV in one pass (~3.9 cm/texel)
bev = np.asarray(Image.open(f"{gdir}/bev.png").convert("RGB")).astype(np.float32)
cover = np.asarray(Image.open(f"{gdir}/cover.png")) > 0
q = np.load(f"{gdir}/quality.npy")
N = bev.shape[0]

# strength map from observed detail (px/m of the best source), 1 cm-ish → 0, stretched → up to 0.65
s = np.clip((np.log(50.0) - np.log(np.maximum(q, 1.0))) / (np.log(50.0) - np.log(8.0)), 0, 1) * 0.65
s[~cover] = 0.95
# soften the transition and let a thin band around holes adapt so seams blend
s = np.maximum(s, cv2.GaussianBlur((~cover).astype(np.float32), (0, 0), 6) * 0.8)
s = cv2.GaussianBlur(s.astype(np.float32), (0, 0), 2)

# pre-fill holes with pull-push colour so even fully regenerated texels start from the right average
def pull_push(img, known):
    lv = [(img * known[..., None], known.astype(np.float32))]
    while lv[-1][1].shape[0] > 4:
        a, k = lv[-1]; lv.append((cv2.pyrDown(a), cv2.pyrDown(k)))
    f = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
    for a, k in reversed(lv[:-1]):
        up = cv2.resize(f, (a.shape[1], a.shape[0]))
        al = np.clip(k * 4, 0, 1)[..., None]
        f = a / np.maximum(k, 1e-6)[..., None] * al + up * (1 - al)
    return f
pre = np.where(cover[..., None], bev, pull_push(bev, cover))
init = cv2.resize(pre, (S, S), interpolation=cv2.INTER_AREA)
s_lat = torch.from_numpy(cv2.resize(s, (S // 8, S // 8), interpolation=cv2.INTER_AREA)).cuda()

pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, variant="fp16").to("cuda")
pipe.set_progress_bar_config(disable=True)
import copy
vae = copy.deepcopy(pipe.vae).to(torch.float32)          # own fp32 VAE for encode/decode (SDXL VAE overflows in fp16)

def run(steps=30):
    x = torch.from_numpy(init / 127.5 - 1).permute(2, 0, 1)[None].cuda().float()
    with torch.no_grad():
        z0 = vae.encode(x).latent_dist.mean * vae.config.scaling_factor
    g = torch.Generator("cuda").manual_seed(seed)
    noise = torch.randn(z0.shape, generator=g, device="cuda", dtype=torch.float32)
    ts = None

    def cb(p, i, t, kw):
        nonlocal ts
        ts = p.scheduler.timesteps
        lat = kw["latents"]
        if i + 1 < len(ts):
            tn = ts[i + 1]
            keep = (s_lat < float(tn) / 1000.0)[None, None]
            ref = p.scheduler.add_noise(z0, noise, tn.reshape(1)).to(lat.dtype)
            lat = torch.where(keep, ref, lat)
        return {"latents": lat}

    out = pipe(prompt=prompt, negative_prompt="objects, cars, people, buildings, text, shadows of people, blurry, smeared, motion blur",
               image=z0.half(), strength=1.0, num_inference_steps=steps, guidance_scale=6.0,
               generator=torch.Generator("cuda").manual_seed(seed), output_type="latent",
               callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["latents"]).images
    with torch.no_grad():
        img = vae.decode(out.float() / vae.config.scaling_factor).sample
    return ((img[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).cpu().numpy()

run(4)                                                  # warm-up
torch.cuda.synchronize(); t0 = time.time()
gen = run()
torch.cuda.synchronize(); dt = time.time() - t0
genN = cv2.resize(gen, (N, N), interpolation=cv2.INTER_CUBIC)
a = np.clip(s / 0.25, 0, 1)[..., None]                  # full-res originals back wherever strength was ~0
final = np.where(cover[..., None], bev * (1 - a) + genN * a, genN)
Image.fromarray(np.clip(final, 0, 255).astype(np.uint8)).save(f"{gdir}/bev-filled.png")
Image.fromarray((s * 255).astype(np.uint8)).save(f"{gdir}/strength.png")
# faithfulness: low-frequency colour change on texels the cameras did see
lo = lambda im: cv2.GaussianBlur(im.astype(np.float32), (0, 0), 12)
d = np.abs(lo(final) - lo(bev))[cover].mean()
msg = f"{torch.cuda.get_device_name(0)}: {S}x{S} BEV, 30 steps: {dt:.1f} s; low-freq colour change on seen ground {d:.1f}/255"
print(msg); open(f"{gdir}/refine-timing.txt", "w").write(msg + "\nprompt: " + prompt + "\n")

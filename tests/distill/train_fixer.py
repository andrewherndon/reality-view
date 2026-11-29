"""Fine-tune NVIDIA Fixer on (A-style render, real photo) pairs from Argoverse 2, so it learns to FILL holes and fix
smears, not just clean up. Masked L2 + LPIPS (own-car pixels of the target excluded), full transformer trained,
VAE frozen, bf16 autocast, random 512x512 crops. Writes checkpoints in Fixer's format (state_dict_unet/vae) so
inference_pretrained_model.py can load them.

    cd ~/Fixer/src && python ~/rv/train_fixer.py --pairs ~/rv/pairs --out ~/rv/ft1 --minutes 50
"""
import argparse, glob, os, random, sys, time, json
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
import lpips
sys.path.insert(0, os.path.expanduser("~/Fixer/src"))
import transformer_engine  # noqa: F401  (Fixer imports it before the model)
from pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import Pix2Pix_Turbo

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--minutes", type=float, default=50); ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--crop", type=int, default=512)
ap.add_argument("--timestep", type=int, default=250); ap.add_argument("--hole_weight", type=float, default=2.0)
ap.add_argument("--val_logs", required=True, help="comma list of 8-char log prefixes held out for validation")
ap.add_argument("--lambda_l2", type=float, default=1.0); ap.add_argument("--lambda_lpips", type=float, default=5.0)
ap.add_argument("--lambda_gram", type=float, default=1.0); ap.add_argument("--gram_warmup", type=int, default=300)
ap.add_argument("--lambda_gan", type=float, default=0.5); ap.add_argument("--lr_disc", type=float, default=1e-5)
ap.add_argument("--snap", default="", help="comma list of input pngs visualised every 500 steps")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

names = sorted(p[:-7] for p in glob.glob(f"{a.pairs}/*_in.png")
               if all(os.path.exists(p[:-7] + s) and os.path.getsize(p[:-7] + s) > 0 for s in ("_gt.png", "_valid.png", "_hole.png")))
val = [n for n in names if os.path.basename(n)[:8] in a.val_logs.split(",")]
train = [n for n in names if n not in set(val)]
print(f"{len(train)} train pairs, {len(val)} val pairs", flush=True)
assert val, f"no validation pairs for --val_logs {a.val_logs}"

def load(n, crop=None):
    x = np.asarray(Image.open(n + "_in.png").convert("RGB")); y = np.asarray(Image.open(n + "_gt.png").convert("RGB"))
    v = np.asarray(Image.open(n + "_valid.png")) > 127; h = np.asarray(Image.open(n + "_hole.png")) > 127
    if crop:
        H, W = x.shape[:2]; t, l = random.randint(0, H - crop), random.randint(0, W - crop)
        x, y, v, h = (z[t:t + crop, l:l + crop] for z in (x, y, v, h))
        if random.random() < 0.5: x, y, v, h = (z[:, ::-1] for z in (x, y, v, h))
    T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32).permute(2, 0, 1) / 127.5 - 1
    return T(x), T(y), torch.tensor(np.ascontiguousarray(v), dtype=torch.float32)[None], \
        torch.tensor(np.ascontiguousarray(h), dtype=torch.float32)[None]

def batch(ns, crop):
    xs = [load(n, crop) for n in ns]
    return [torch.stack(z).cuda() for z in zip(*xs)]

net = Pix2Pix_Turbo(pretrained_path="/work/models/pretrained/pretrained_fixer.pkl", timestep=a.timestep, batch_size=a.bs)
net.vae.requires_grad_(False); net.vae.eval()
params = [p for p in net.unet.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)
lp = lpips.LPIPS(net="vgg").cuda().eval().requires_grad_(False)
import torchvision, vision_aided_loss
from utils.style_loss import style_loss
net_vgg = torchvision.models.vgg16(weights="DEFAULT").features.cuda().eval().requires_grad_(False)
vgg_norm = torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
disc = None
if a.lambda_gan > 0:
    disc = vision_aided_loss.Discriminator(cv_type="clip", loss_type="multilevel_sigmoid_s", device="cuda").cuda()
    disc.requires_grad_(True); disc.cv_ensemble.requires_grad_(False)
    opt_d = torch.optim.AdamW([p for p in disc.parameters() if p.requires_grad], lr=a.lr_disc, weight_decay=1e-2)

def loss_fn(pred, y, v, h):
    w = v * (1 + (a.hole_weight - 1) * h)                       # own car excluded, holes weighted up
    l2 = ((pred - y) ** 2 * w).sum() / (w.sum() * 3 + 1e-6)
    pm = pred * v + y * (1 - v)                                 # LPIPS only sees valid pixels
    return l2, lp(pm.float(), y.float()).mean()

@torch.no_grad()
def evaluate(k=24):
    net.unet.eval(); r = []
    for n in val[:k]:
        x, y, v, h = batch([n], None)
        H, W = x.shape[-2:]; Hc, Wc = H // 16 * 16, W // 16 * 16
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(x[..., :Hc, :Wc].repeat(a.bs, 1, 1, 1))[:1]          # model's condition is built for batch a.bs
        l2, lpv = loss_fn(p.float().clamp(-1, 1), y[..., :Hc, :Wc], v[..., :Hc, :Wc], h[..., :Hc, :Wc])
        hm = h[..., :Hc, :Wc] * v[..., :Hc, :Wc]
        l2h = (((p.float().clamp(-1, 1) - y[..., :Hc, :Wc]) ** 2) * hm).sum() / (hm.sum() * 3 + 1e-6)
        r.append((l2.item(), lpv.item(), l2h.item()))
    net.unet.train(); return np.mean(r, 0)

@torch.no_grad()
def snapshot(step):
    net.unet.eval(); tiles = []
    for pth in a.snap.split(","):
        x = torch.tensor(np.asarray(Image.open(pth).convert("RGB")), dtype=torch.float32).permute(2, 0, 1)[None].cuda() / 127.5 - 1
        H, W = x.shape[-2:]; x = x[..., : H // 16 * 16, : W // 16 * 16]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(x.repeat(a.bs, 1, 1, 1))[:1].float().clamp(-1, 1)
        t = ((torch.cat([x, p], -1)[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).astype(np.uint8)
        im = Image.fromarray(t); im.thumbnail((1600, 600)); tiles.append(im)
    Wt = max(t.width for t in tiles); S = Image.new("RGB", (Wt, sum(t.height for t in tiles)))
    y0 = 0
    for t in tiles: S.paste(t, (0, y0)); y0 += t.height
    S.save(f"{a.out}/snap_{step:05d}.jpg", quality=85); net.unet.train()

log = open(f"{a.out}/log.txt", "a")
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()
net.timesteps = torch.tensor([a.timestep] * a.bs, device="cuda")
e0 = evaluate(); say(f"step 0 (zero-shot Fixer): val L2 {e0[0]:.4f}  LPIPS {e0[1]:.4f}  L2-in-holes {e0[2]:.4f}")
t0 = time.time(); step = 0
while time.time() - t0 < a.minutes * 60:
    net.timesteps = torch.tensor([a.timestep] * a.bs, device="cuda")
    x, y, v, h = batch(random.sample(train, a.bs), a.crop)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p = net(x)
    l2, lpv = loss_fn(p.float(), y, v, h); loss = a.lambda_l2 * l2 + a.lambda_lpips * lpv
    if a.lambda_gram > 0 and step > a.gram_warmup:
        pm = p.float() * v + y * (1 - v)
        loss = loss + a.lambda_gram * style_loss(vgg_norm(pm * 0.5 + 0.5), vgg_norm(y * 0.5 + 0.5), net_vgg)
    if disc is not None:
        # discriminator never sees pixels excluded from the loss (own car, moving objects) — blank them in fake and real
        lossG = disc(p.float() * v, for_G=True).mean() * a.lambda_gan; loss = loss + lossG
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    if disc is not None:
        lossD = (disc(p.detach().float() * v, for_real=False).mean() + disc(y * v, for_real=True).mean()) * a.lambda_gan
        opt_d.zero_grad(set_to_none=True); lossD.backward(); opt_d.step()
    step += 1
    if step % 500 == 0 and a.snap:
        snapshot(step)
    if step % 50 == 0:
        say(f"step {step} ({(time.time() - t0) / 60:.1f} min, {(time.time() - t0) / step:.2f} s/step): L2 {l2.item():.4f} LPIPS {lpv.item():.4f}")
    if step % 500 == 0:
        e = evaluate()
        say(f"  val @ {step}: L2 {e[0]:.4f}  LPIPS {e[1]:.4f}  L2-in-holes {e[2]:.4f}")
e = evaluate()
say(f"final @ {step}: val L2 {e[0]:.4f}  LPIPS {e[1]:.4f}  L2-in-holes {e[2]:.4f}  (zero-shot: {e0[0]:.4f} / {e0[1]:.4f} / {e0[2]:.4f})")
torch.save({"state_dict_unet": net.unet.state_dict(), "state_dict_vae": net.vae.state_dict()}, f"{a.out}/fixer_ft.pkl")
say("saved")

"""Fine-tune NVIDIA Fixer as a one-step fill+fix model for the chase view (v4, after the training-plan review).
(The run-1..3 trainer is kept as train_fixer_v3.py.)

Changes vs runs 1–3 (research/TRAINING_PLAN_REVIEW.md):
- Fixer's documented recipe as the base: LR 2e-5 with linear warmup, L2 1.0 + LPIPS (default 1.0), no Gram, GAN off
  or small and late; full frames (no 512² crops) with gradient accumulation; optional trainable VAE decoder.
- Targets: --target _gt (real photo) or _gta (flow-aligned to the render on covered pixels, align_targets.py); with
  --use_trust, covered pixels whose alignment couldn't be verified get weight --untrusted_w.
- Exposure: the target is gain-matched (per channel, clamped 0.7–1.4) to the input on covered valid pixels.
- Evaluation: fixed seeded 300 val pairs across ALL val drives + 200 train pairs; covered and hole metrics separately;
  identity baseline; CARLA ground-truth score (the real task) incl. a GT-gated temporal metric; snapshots.
- Checkpoints every --ckpt_every optimizer steps (kept). Stop rules: abort if CARLA covered PSNR is >1 dB below
  identity at two consecutive evals; halve LR when val hole-LPIPS hasn't improved ≥1 % in 3 evals; stop after 2 halvings.
- Running-mean logging; all args + --tag (git hash) in log.txt; summary.txt at the end.

    cd ~/Fixer/src && python ~/rv/train_fixer.py --pairs ~/rv/data3/pairs --out ~/rv/armB --target _gta --use_trust \\
        --val_logs a,b --carla_bench ~/rv/carla/bench1 --carla_run ~/rv/carla/run1 --steps 8000 --full_frame --accum 4 --train_decoder
"""
import argparse, glob, json, math, os, random, sys, time
import numpy as np, torch, cv2
from PIL import Image
import lpips
sys.path.insert(0, os.path.expanduser("~/Fixer/src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transformer_engine  # noqa: F401
from pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import Pix2Pix_Turbo
import evalkit

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", default="")
ap.add_argument("--init", default="/work/models/pretrained/pretrained_fixer.pkl")
ap.add_argument("--steps", type=int, default=8000, help="optimizer steps"); ap.add_argument("--max_hours", type=float, default=99)
ap.add_argument("--full_frame", action="store_true"); ap.add_argument("--crop", type=int, default=512)
ap.add_argument("--accum", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--warmup", type=int, default=250); ap.add_argument("--train_decoder", action="store_true")
ap.add_argument("--target", default="_gt", choices=["_gt", "_gta"]); ap.add_argument("--use_trust", action="store_true")
ap.add_argument("--untrusted_w", type=float, default=0.25); ap.add_argument("--hole_weight", type=float, default=2.0)
ap.add_argument("--prefill", default="black", choices=["black", "blur"])
ap.add_argument("--lambda_l2", type=float, default=1.0); ap.add_argument("--lambda_lpips", type=float, default=1.0)
ap.add_argument("--lambda_gram", type=float, default=0.0); ap.add_argument("--lambda_gan", type=float, default=0.1)
ap.add_argument("--gan_start", type=int, default=1000); ap.add_argument("--lr_disc", type=float, default=1e-5)
ap.add_argument("--timestep", type=int, default=250)
ap.add_argument("--val_logs", required=True, help="comma list of 8-char drive prefixes held out")
ap.add_argument("--n_val", type=int, default=300); ap.add_argument("--n_train_eval", type=int, default=200)
ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--ckpt_every", type=int, default=1000)
ap.add_argument("--carla_bench", default=""); ap.add_argument("--carla_run", default=""); ap.add_argument("--carla_every", type=int, default=2)
ap.add_argument("--snap", default="", help="comma list of extra input pngs shown in snapshots (e.g. the yard frame)")
ap.add_argument("--no_stop_rules", action="store_true"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--extra", default="", help="extra training sources 'dir:weight,...' (AV2 v3 pairs, CARLA chase pairs); --pairs gets weight --pairs_w")
ap.add_argument("--pairs_w", type=float, default=1.0); ap.add_argument("--p_temporal", type=float, default=0.0,
                help="share of samples (that have a _prev) whose holes are pre-filled with the degraded warped previous true frame")
ap.add_argument("--carla_exam", default=""); ap.add_argument("--carla_exam_rec", default="")
ap.add_argument("--freeze_decoder_after", type=int, default=0)
ap.add_argument("--freeze_io", action="store_true", help="freeze the DiT patch embedding (x_embedder) and final (unpatchify) layer")
ap.add_argument("--workers", type=int, default=6); ap.add_argument("--smoke", type=int, default=0, help="run N steps, report memory, exit")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
log = open(f"{a.out}/log.txt", "a")
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()
say(f"== start {time.strftime('%Y-%m-%d %H:%M:%S')} tag={a.tag}\nargs: {json.dumps(vars(a))}")

# ---------------------------------------------------------------- data
names = sorted(p[:-10] for p in glob.glob(f"{a.pairs}/*_valid.png")
               if all(os.path.exists(p[:-10] + s) for s in ("_in.png", "_gt.png", "_hole.png", a.target + ".png")))
vl = set(a.val_logs.split(","))
val_all = [n for n in names if os.path.basename(n)[:8] in vl]; train = [n for n in names if os.path.basename(n)[:8] not in vl]
assert val_all, f"no validation pairs for --val_logs {a.val_logs}"
rs = random.Random(1234); val = rs.sample(val_all, min(a.n_val, len(val_all))); tr_eval = rs.sample(train, min(a.n_train_eval, len(train)))
sources = [(train, a.pairs_w)]
for spec in [x for x in a.extra.split(",") if x]:
    d, w_ = spec.rsplit(":", 1)
    lst = sorted(p[:-10] for p in glob.glob(f"{d}/*_valid.png") if os.path.exists(p[:-10] + "_gt.png") and os.path.exists(p[:-10] + "_in.png"))
    lst = [n for n in lst if os.path.basename(n)[:8] not in vl]
    sources.append((lst, float(w_))); say(f"extra source {d}: {len(lst)} pairs, weight {w_}")
src_w = np.array([w_ for _, w_ in sources]) / sum(w_ for _, w_ in sources)
say(f"{len(train)} train pairs from {len({os.path.basename(n)[:8] for n in train})} drives; val {len(val)} of {len(val_all)} "
    f"(from {len({os.path.basename(n)[:8] for n in val})} drives / {len({os.path.basename(n)[:12] for n in val})} source frames)")

def rd(n, s, grey=False):
    im = cv2.imread(f"{n}{s}.png", 0 if grey else cv2.IMREAD_COLOR)
    return im if grey else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

def gain_match(x, y, cov):
    if cov.sum() > 1000:                                         # exposure: target gain-matched to the input (review Q5.2)
        g = np.clip(np.median(x[cov].astype(np.float32), 0) / np.maximum(np.median(y[cov].astype(np.float32), 0), 1), 0.7, 1.4)
        y = np.clip(y.astype(np.float32) * g, 0, 255).astype(np.uint8)
    return y

def load(n, target, crop=None, flip=False, temporal=False):
    if not os.path.exists(f"{n}{target}.png"): target = "_gt"
    x = rd(n, "_in"); y = rd(n, target); hole = rd(n, "_hole", True) > 127; v = rd(n, "_valid", True) > 127
    y = gain_match(x, y, ~hole & v)
    w = v.astype(np.float32) * np.where(hole, a.hole_weight, 1.0)
    if a.use_trust and target == "_gta" and os.path.exists(f"{n}_trust.png"):
        tr = rd(n, "_trust", True) > 127
        w = np.where(~hole & ~tr, w * a.untrusted_w, w)
    x = evalkit.prefill(x, hole, a.prefill)
    if temporal and os.path.exists(f"{n}_prev.png"):            # holes ← (imperfect) carried previous frame, as at inference
        pv = evalkit.degrade_prev(rd(n, "_prev"), np.random.default_rng()); ok = (rd(n, "_prevok", True) > 127) & hole
        x = x.copy(); x[ok] = pv[ok]
    if crop:
        H, W = x.shape[:2]; t, l = random.randint(0, H - crop), random.randint(0, W - crop)
        x, y, w, v, hole = (z[t:t + crop, l:l + crop] for z in (x, y, w, v, hole))
    if flip: x, y, w, v, hole = (z[:, ::-1] for z in (x, y, w, v, hole))
    T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32).permute(2, 0, 1) / 127.5 - 1
    M = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32)[None]
    return T(x), T(y), M(w), M(v.astype(np.float32)), M(hole.astype(np.float32))

class DS(torch.utils.data.Dataset):
    def __len__(self): return 10 ** 9
    def __getitem__(self, _):
        lst = sources[np.random.choice(len(sources), p=src_w)][0]; n = random.choice(lst)
        return load(n, a.target, None if a.full_frame else a.crop, random.random() < 0.5, random.random() < a.p_temporal)
def wi(k): random.seed(a.seed * 1000 + k + int(time.time())); np.random.seed((a.seed * 1000 + k + int(time.time())) % 2 ** 31)
dl = iter(torch.utils.data.DataLoader(DS(), batch_size=1, num_workers=a.workers, worker_init_fn=wi, prefetch_factor=4))

# ---------------------------------------------------------------- model
net = Pix2Pix_Turbo(pretrained_path=a.init, timestep=a.timestep, batch_size=1)
for p_ in net.vae.parameters(): p_.requires_grad_(False)          # TorchScript submodules: set per parameter
net.vae.eval()
if a.freeze_io:
    for n_, p_ in net.unet.named_parameters():
        if "x_embedder" in n_ or "final_layer" in n_: p_.requires_grad_(False)
groups = [{"params": [p for p in net.unet.parameters() if p.requires_grad], "lr": a.lr}]
if a.train_decoder:
    for p_ in net.vae.decoder.parameters(): p_.requires_grad_(True)
    net.vae.decoder.train()
    groups.append({"params": list(net.vae.decoder.parameters()), "lr": a.lr})
params = [p for g in groups for p in g["params"]]
opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-2)
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval().requires_grad_(False)
net_vgg = None
if a.lambda_gram > 0:
    import torchvision
    from utils.style_loss import style_loss
    net_vgg = torchvision.models.vgg16(weights="DEFAULT").features.cuda().eval().requires_grad_(False)
    vgg_norm = torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
disc = None
if a.lambda_gan > 0:
    import vision_aided_loss
    disc = vision_aided_loss.Discriminator(cv_type="clip", loss_type="multilevel_sigmoid_s", device="cuda").cuda()
    disc.requires_grad_(True); disc.cv_ensemble.requires_grad_(False)
    opt_d = torch.optim.AdamW([p for p in disc.parameters() if p.requires_grad], lr=a.lr_disc, weight_decay=1e-2)
say(f"trainable: DiT {sum(p.numel() for p in groups[0]['params']) / 1e6:.0f}M" +
    (f" + decoder {sum(p.numel() for p in groups[1]['params']) / 1e6:.0f}M" if a.train_decoder else "") + f"; GAN {'on' if disc else 'off'}")

def fwd(x):
    H, W = x.shape[-2:]; Hc, Wc = H // 16 * 16, W // 16 * 16
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p = net(x[..., :Hc, :Wc])
    if (Hc, Wc) != (H, W):
        p = torch.nn.functional.pad(p, (0, W - Wc, 0, H - Hc), mode="replicate")
    return p.float()

@torch.no_grad()
def infer_np(img):
    net.unet.eval(); net.vae.eval()
    o = fwd(evalkit.to_t(img)).clamp(-1, 1)
    net.unet.train()
    if a.train_decoder: net.vae.decoder.train()
    return ((o[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().astype(np.uint8)

def eval_pairs(lst, target):
    acc = {"cov_l2": [], "cov_lpips": [], "hole_l2": [], "hole_lpips": [], "idn_cov_l2": [], "idn_cov_lpips": [], "grid": []}
    for n in lst:
        x = rd(n, "_in"); y = rd(n, target); hole = rd(n, "_hole", True) > 127; v = rd(n, "_valid", True) > 127
        cov = ~hole & v; y = gain_match(x, y, cov)
        o = infer_np(evalkit.prefill(x, hole, a.prefill))
        st = evalkit.region_stats(o, y, {"cov": cov, "hole": hole & v}); idn = evalkit.region_stats(x, y, {"cov": cov})
        for k, (l2, lpv, _) in (("cov", st["cov"]), ("hole", st["hole"]), ("idn_cov", idn["cov"])):
            acc[f"{k}_l2"].append(l2); acc[f"{k}_lpips"].append(lpv)
        acc["grid"].append(evalkit.grid_score(o))
    return {k: float(np.nanmean(vv)) for k, vv in acc.items()}

carla = evalkit.Carla(a.carla_bench, a.carla_run) if a.carla_bench else None
exam = evalkit.CarlaExam(a.carla_exam, a.carla_exam_rec) if a.carla_exam else None
def snapshot(step):
    tiles = []
    srcs = [s for s in a.snap.split(",") if s] + [val[5] + "_in.png", val[min(150, len(val) - 1)] + "_in.png"]
    for pth in srcs:
        x = cv2.cvtColor(cv2.imread(pth), cv2.COLOR_BGR2RGB); hole = x.sum(-1) == 0
        tiles.append(np.hstack([x, infer_np(evalkit.prefill(x, hole, a.prefill))]))
    if exam:
        for nm in exam.names[15::40][:2]:
            x = cv2.cvtColor(cv2.imread(nm + "_in.png"), cv2.COLOR_BGR2RGB); hole = cv2.imread(nm + "_hole.png", 0) > 127
            tiles.append(np.hstack([x, infer_np(evalkit.prefill(x, hole, a.prefill)), cv2.cvtColor(cv2.imread(nm + "_gt.png"), cv2.COLOR_BGR2RGB)]))
    elif carla:
        for p in carla.files[10::60][:2]:
            i, x, hole, gt = carla.frame(p); tiles.append(np.hstack([x, infer_np(evalkit.prefill(x, hole, a.prefill)), gt]))
    ims = [Image.fromarray(t) for t in tiles]
    for im in ims: im.thumbnail((2400, 600))
    S = Image.new("RGB", (max(i.width for i in ims), sum(i.height for i in ims))); y0 = 0
    for im in ims: S.paste(im, (0, y0)); y0 += im.height
    S.save(f"{a.out}/snap_{step:05d}.jpg", quality=88)

def full_eval(step):
    t0 = time.time(); r = {"step": step}
    r.update({f"val_{k}": v for k, v in eval_pairs(val, a.target).items()})
    r.update({f"train_{k}": v for k, v in eval_pairs(tr_eval, a.target).items() if not k.startswith("idn")})
    if a.target == "_gta": r.update({f"valraw_{k}": v for k, v in eval_pairs(val[:100], "_gt").items() if not k.startswith("idn")})
    if carla:
        m, _ = carla.score(infer_np, every=a.carla_every, prefill_mode=a.prefill); r.update({f"carla_{k}": v for k, v in m.items()})
    if exam:
        r.update({f"exam_{k}": v for k, v in exam.score(infer_np, prefill_mode=a.prefill).items()})
    snapshot(step); r["eval_s"] = round(time.time() - t0)
    say("EVAL " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
    json.dump(r, open(f"{a.out}/eval_{step:05d}.json", "w")); return r

def save(step):
    sd = {"state_dict_unet": net.unet.state_dict(), "state_dict_vae": net.vae.state_dict()}
    torch.save(sd, f"{a.out}/ckpt_{step:05d}.pkl"); say(f"saved ckpt_{step:05d}.pkl")

def loss_fn(p, y, w, v):
    l2 = ((p - y) ** 2 * w).sum() / (w.sum() * 3 + 1e-6)
    pm = p * v + y * (1 - v); lpv = lp(pm, y).mean()
    return l2, lpv

# ---------------------------------------------------------------- train
hist = []
if not a.smoke: hist.append(full_eval(0))
best_hole, since_best, halvings, bad_carla = (hist[0]["val_hole_lpips"] if hist else 9), 0, 0, 0
lr_scale = 1.0; t0 = time.time(); run = {"l2": [], "lpips": [], "gan": []}
step = 0
while step < a.steps and (time.time() - t0) < a.max_hours * 3600:
    lr_now = a.lr * lr_scale * min(1.0, (step + 1) / a.warmup)
    for g in opt.param_groups: g["lr"] = lr_now
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        x, y, w, v, hole = (z.cuda(non_blocking=True) for z in next(dl))
        p = fwd(x)
        l2, lpv = loss_fn(p, y, w, v); loss = a.lambda_l2 * l2 + a.lambda_lpips * lpv
        if net_vgg is not None:
            loss = loss + a.lambda_gram * style_loss(vgg_norm((p * v + y * (1 - v)) * 0.5 + 0.5), vgg_norm(y * 0.5 + 0.5), net_vgg)
        gan_on = disc is not None and step >= a.gan_start
        if gan_on:
            lg = disc(p * v, for_G=True).mean() * a.lambda_gan; loss = loss + lg; run["gan"].append(lg.item())
        (loss / a.accum).backward()
        if gan_on:
            ld = (disc(p.detach() * v, for_real=False).mean() + disc(y * v, for_real=True).mean()) * a.lambda_gan
            opt_d.zero_grad(set_to_none=True); ld.backward(); opt_d.step()
        run["l2"].append(l2.item()); run["lpips"].append(lpv.item())
    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); step += 1
    if a.smoke and step >= a.smoke:
        say(f"SMOKE {step} steps: {(time.time() - t0) / step:.2f} s/opt-step, peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"); sys.exit()
    if step % 50 == 0:
        el = time.time() - t0
        say(f"step {step} ({el / 60:.1f} min, {el / step:.2f} s/step, lr {lr_now:.1e}): L2 {np.mean(run['l2']):.4f} "
            f"LPIPS {np.mean(run['lpips']):.4f}" + (f" GAN {np.mean(run['gan']):.4f}" if run["gan"] else ""))
        run = {"l2": [], "lpips": [], "gan": []}
    if step % a.ckpt_every == 0: save(step)
    if step % a.eval_every == 0:
        r = full_eval(step); hist.append(r)
        if not a.no_stop_rules:
            cp_, ci_ = (r.get("exam_ind_psnr_cov"), r.get("exam_ind_psnr_cov_identity")) if exam else (r.get("carla_psnr_cov"), r.get("carla_psnr_cov_identity"))
            if cp_ is not None and cp_ < ci_ - 1.0:
                bad_carla += 1
                if bad_carla >= 2: say("STOP RULE: CARLA covered PSNR >1 dB below identity twice — damaging camera pixels"); break
            else: bad_carla = 0
            if r["val_hole_lpips"] < best_hole * 0.99: best_hole, since_best = r["val_hole_lpips"], 0
            else:
                since_best += 1
                if since_best >= 3:
                    halvings += 1; lr_scale *= 0.5; since_best = 0; say(f"LR halved (no ≥1 % hole-LPIPS gain in 3 evals): scale {lr_scale}")
                    if halvings > 2: say("STOP RULE: plateau after 2 LR halvings"); break
if step % a.ckpt_every: save(step)
if not hist or hist[-1]["step"] != step: hist.append(full_eval(step))
best = min(hist, key=lambda r: r.get("exam_tem_lpips_hole", r.get("carla_lpips_hole", r["val_hole_lpips"])))
with open(f"{a.out}/summary.txt", "w") as f:
    keys = [k for k in hist[0] if k not in ("step", "eval_s")]
    f.write("step\t" + "\t".join(keys) + "\n")
    for r in hist: f.write(f"{r['step']}\t" + "\t".join(f"{r.get(k, float('nan')):.4f}" for k in keys) + "\n")
    f.write(f"\nbest (exam temporal hole LPIPS, else CARLA/val hole LPIPS): step {best['step']}\nDONE\n")
say(f"DONE at step {step}; best step {best['step']}")

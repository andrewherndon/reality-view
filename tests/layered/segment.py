"""L1 (GPU): semantic segmentation of each car photo (ADE20K classes) + timing of live-sized models.

    python segment.py <upright_photo_dir> <out_dir> name1.jpg ...
Writes <out_dir>/<stem>.png (uint8 ADE20K class id, at 1600 px wide) and timings.txt.
Quality model: Mask2Former Swin-L (offline). Live candidates timed at 512 px: SegFormer-B0 / B2.
"""
import os, sys, time
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation, SegformerForSemanticSegmentation

src, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True)
log = open(f"{out}/timings.txt", "w")
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()
say(torch.cuda.get_device_name(0))

def timed(fn, n=10):
    fn(); fn(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1000

# --- quality: Mask2Former Swin-L ADE20K semantic
mid = "facebook/mask2former-swin-large-ade-semantic"
proc = AutoImageProcessor.from_pretrained(mid)
m = Mask2FormerForUniversalSegmentation.from_pretrained(mid, torch_dtype=torch.float16).cuda().eval()
for n in names:
    im = Image.open(f"{src}/{n}").convert("RGB")
    W = 1600; H = round(W * im.height / im.width); im = im.resize((W, H), Image.LANCZOS)
    x = proc(images=im.resize((1024, round(1024 * H / W))), return_tensors="pt")
    x = {k: v.cuda().half() if v.dtype == torch.float32 else v.cuda() for k, v in x.items()}
    with torch.no_grad():
        o = m(**x)
    seg = proc.post_process_semantic_segmentation(o, target_sizes=[(H, W)])[0].cpu().numpy().astype(np.uint8)
    Image.fromarray(seg).save(f"{out}/{n.rsplit('.', 1)[0]}.png")
    say(f"{n}: classes {np.unique(seg).tolist()}")
with torch.no_grad():
    say(f"mask2former-swinL @1024: {timed(lambda: m(**x)):.1f} ms/img (fp16, L4)")
del m; torch.cuda.empty_cache()

# --- live candidates (speed only)
for mid in ["nvidia/segformer-b0-finetuned-ade-512-512", "nvidia/segformer-b2-finetuned-ade-512-512"]:
    s = SegformerForSemanticSegmentation.from_pretrained(mid, torch_dtype=torch.float16).cuda().eval()
    x = torch.randn(1, 3, 384, 512, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        say(f"{mid.split('/')[1]} @512x384: {timed(lambda: s(pixel_values=x)):.1f} ms/img; batch of 4 cams: "
            f"{timed(lambda: s(pixel_values=x.repeat(4, 1, 1, 1))):.1f} ms")

"""Run a Fixer checkpoint on frame sequences (each frame independent, blurred pre-fill as in training).
    cd ~/Fixer/src && python infer_frames.py <ckpt.pkl> <out_root> <seq_dir>...
seq_dir holds NNNN_in.png + NNNN_hole.png (AV2 clips: <clip>/frames; CARLA: bench1). Writes <out_root>/<name>/NNNN.png."""
import glob, os, sys, time
import numpy as np, cv2, torch
sys.path.insert(0, os.path.expanduser("~/Fixer/src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transformer_engine  # noqa
from pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import Pix2Pix_Turbo
import evalkit
ck, root, seqs = sys.argv[1], sys.argv[2], sys.argv[3:]
net = Pix2Pix_Turbo(pretrained_path=ck, timestep=250, batch_size=1); net.set_eval()
@torch.no_grad()
def run(im):
    H, W = im.shape[:2]; Hc, Wc = H // 16 * 16, W // 16 * 16
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = net(evalkit.to_t(im)[..., :Hc, :Wc]).float().clamp(-1, 1)
    out = im.copy(); out[:Hc, :Wc] = ((o[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().astype(np.uint8); return out
for sd in seqs:
    name = os.path.basename(os.path.dirname(sd.rstrip("/"))) if sd.rstrip("/").endswith("frames") else os.path.basename(sd.rstrip("/"))
    od = f"{root}/{name}"; os.makedirs(od, exist_ok=True); t = time.time(); fs = sorted(glob.glob(f"{sd}/*_in.png"))
    for f in fs:
        x = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); hole = cv2.imread(f.replace("_in.png", "_hole.png"), 0) > 127
        cv2.imwrite(f"{od}/{os.path.basename(f)[:-7].rsplit('_', 1)[-1]}.png", cv2.cvtColor(run(evalkit.prefill(x, hole, "blur")), cv2.COLOR_RGB2BGR))
    print(f"{name}: {len(fs)} frames, {(time.time() - t) / max(len(fs), 1) * 1000:.0f} ms/frame incl. I/O", flush=True)

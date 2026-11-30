"""Score a Fixer checkpoint (or the identity / zero-shot) on the CARLA ground-truth chase benchmark.
    cd ~/Fixer/src && python ~/rv/score_carla.py <ckpt.pkl|identity> [every] [prefill]"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/Fixer/src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit
ck = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 1; pf = sys.argv[3] if len(sys.argv) > 3 else "black"
C = evalkit.Carla(os.path.expanduser("~/rv/carla/bench1"), os.path.expanduser("~/rv/carla/run1"))
if ck == "identity":
    fn = lambda im: im
else:
    import transformer_engine  # noqa
    from pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import Pix2Pix_Turbo
    net = Pix2Pix_Turbo(pretrained_path=ck, timestep=250, batch_size=1); net.set_eval()
    @torch.no_grad()
    def fn(im):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(evalkit.to_t(im)).float().clamp(-1, 1)
        return ((o[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().astype(np.uint8)
m, rows = C.score(fn, every=every, prefill_mode=pf)
print(json.dumps({"ckpt": ck, "prefill": pf, **{k: round(v, 4) for k, v in m.items()}}))

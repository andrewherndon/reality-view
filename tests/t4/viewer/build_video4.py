"""Video tab for the overnight A/B: arm A at step 1,000 (pre-GAN, steadiest) vs step 5,000 (best CARLA hole LPIPS).

    .venv/bin/python tests/t4/viewer/build_video4.py <src>   (src = unpacked vid4.tar: vid4/a01000|a05000/<seq>/NNNN.png,
                                                            clips/v2clipK/frames, carla/bench1) [carla_fisheye_dir]
Numbers in the descriptions come from the runs' summary (CARLA GT eval)."""
import glob, json, os, sys
from PIL import Image

src = sys.argv[1]; fish = sys.argv[2] if len(sys.argv) > 2 else None
V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video")
os.makedirs(V, exist_ok=True)
def put(clip, stream, i, path, w=960):
    d = f"{V}/{clip}/{stream}"; os.makedirs(d, exist_ok=True)
    im = Image.open(path).convert("RGB"); im = im.resize((w, round(w * im.height / im.width)), Image.LANCZOS)
    im.save(f"{d}/{i:04d}.jpg", quality=95, subsampling=0)
S = {"a01000": "arm A · step 1,000 (before GAN)", "a05000": "arm A · step 5,000 (best CARLA hole score)",
     "r504000": "run 5 · step 4,000 (AV2 + CARLA chase pairs, temporal)"}
CARLA_NUM = {"a01000": "hole LPIPS 0.593 · camera-px PSNR 16.1 · hole flicker 12.1",
             "a05000": "hole LPIPS 0.587 · camera-px PSNR 15.5 · hole flicker 20.2",
             "r504000": "hole LPIPS 0.566 · camera-px PSNR 17.2"}
clips = []
for k in (1, 2, 3):
    fr = sorted(glob.glob(f"{src}/clips/v2clip{k}/frames/*_in.png"))
    if not fr: continue
    log = json.load(open(f"{src}/clips/v2clip{k}/poses.json"))["log"]; cid = f"av2_{k}"
    for i, p in enumerate(fr):
        put(cid, "in", i, p)
        for s in S:
            f = f"{src}/vid4/{s}/v2clip{k}/{os.path.basename(p)[:4]}.png"
            if os.path.exists(f): put(cid, s, i, f)
    json.dump({"n": len(fr), "hz": 10,
               "desc": f"Argoverse 2 drive {log[:8]}, chase view from the 7 ring cameras (corrected geometry). Overnight run, arm A "
                       "(Fixer's documented recipe: LR 2e-5, full frames, decoder trained, blurred hole pre-fill, small GAN from step "
                       "1,000), each frame independent. Step 1,000 is just before the GAN switched on; step 5,000 had the best CARLA "
                       "hole score. Compare the steadiness of the filled areas while playing.",
               "streams": [{"dir": "in", "title": "A render (camera pixels, holes black)"}] +
                          [{"dir": s, "title": t} for s, t in S.items() if os.path.isdir(f"{V}/{cid}/{s}")]}, open(f"{V}/{cid}/manifest.json", "w"))
    clips.append({"id": cid, "title": f"AV2 street {k}"})
cf = sorted(glob.glob(f"{src}/carla/bench1/*_in.png"))
if cf:
    for i, p in enumerate(cf):
        put("carla_ab", "in", i, p); put("carla_ab", "gt", i, p.replace("_in.png", "_gt.jpg"))
        for s in S:
            f = f"{src}/vid4/{s}/bench1/{os.path.basename(p)[:4]}.png"
            if os.path.exists(f): put("carla_ab", s, i, f)
    json.dump({"n": len(cf), "hz": 5,
               "desc": "CARLA, your 4-fisheye rig (scored drive, every 2nd frame = 5 Hz). Pipeline A from the fisheyes → model; "
                       "bottom-right is the GROUND-TRUTH chase camera (it shows our Mustang; the renders leave its footprint empty "
                       "and the car model would be drawn on top). Scores vs ground truth over the whole drive: "
                       + "; ".join(f"{S[s]}: {CARLA_NUM[s]}" for s in S) + ". Render alone: camera-px PSNR 14.7.",
               "streams": [{"dir": "in", "title": "A render from your fisheye rig"}] + [{"dir": s, "title": t} for s, t in S.items() if os.path.isdir(f"{V}/carla_ab/{s}")] +
                          [{"dir": "gt", "title": "GROUND TRUTH chase camera"}]}, open(f"{V}/carla_ab/manifest.json", "w"))
    clips.append({"id": "carla_ab", "title": "CARLA · A/B vs ground truth"})
ef = sorted(glob.glob(f"{src}/c5/exam_da3/*_in.png"))
if ef:
    ES = {"a01000": "arm A · step 1,000", "r504000": "run 5 · step 4,000"}
    for i, p in enumerate(ef):
        put("carla_exam", "in", i, p); put("carla_exam", "gt", i, p.replace("_in.png", "_gt.png"))
        for s in ES: put("carla_exam", s, i, f"{src}/vid4/{s}/exam_da3/{os.path.basename(p)[:-7].rsplit('_', 1)[1]}.png")
    json.dump({"n": len(ef), "hz": 5,
               "desc": "CARLA EXAM — Town10 with heavy traffic, never used in training (run 5 trained on Towns 01–05). Your 4-fisheye rig, "
                       "chase view, every 2nd frame. Watch the cars driving right beside our Mustang: the render smears them; compare how "
                       "each model handles them against the ground truth (bottom right). Exam scores (frames independent): arm A step 1,000 "
                       "hole LPIPS 0.610 · close-vehicle PSNR 13.5 · camera-px PSNR 16.9; run 5 step 4,000: 0.580 · 13.5 · 17.2.",
               "streams": [{"dir": "in", "title": "A render from your fisheye rig"}] + [{"dir": s, "title": t} for s, t in ES.items()] +
                          [{"dir": "gt", "title": "GROUND TRUTH chase camera"}]}, open(f"{V}/carla_exam/manifest.json", "w"))
    clips.insert(0, {"id": "carla_exam", "title": "CARLA EXAM · held-out town"})
if fish and os.path.isdir(f"{V}/carla_run1"):
    clips.append({"id": "carla_run1", "title": "CARLA · raw fisheyes"})
json.dump(clips, open(f"{V}/clips.json", "w"), indent=1); print(clips)

"""Pack frame sequences for the viewer's Video tab → tests/t4/viewer/video/<clip>/{stream}/NNNN.jpg + manifest.json.
Descriptions read their numbers from each run's score files (nothing hard-coded).

    .venv/bin/python tests/t4/viewer/build_video.py <src_dir>
      src_dir/v2clipK/{frames/*_in.png, independent/, temporal/, score_ind.txt, score_tmp.txt, poses.json}
      src_dir/carla_runN/{front,rear,left,right,chase}/
"""
import glob, json, os, re, sys
from PIL import Image

src = sys.argv[1]; V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video"); os.makedirs(V, exist_ok=True)
def put(clip, stream, i, im, w=960):
    d = f"{V}/{clip}/{stream}"; os.makedirs(d, exist_ok=True)
    im = im.convert("RGB"); im = im.resize((w, round(w * im.height / im.width)), Image.LANCZOS)
    im.save(f"{d}/{i:04d}.jpg", quality=95, subsampling=0)   # q95, no chroma subsampling: judge quality, not JPEG
def score(path):
    try:
        t = open(path).read(); m = re.search(r"([\d.]+)/255", t); ms = re.search(r"(\d+) ms/frame", t)
        return (m.group(1) if m else "?"), (ms.group(1) if ms else "?")
    except FileNotFoundError: return "?", "?"
clips = []
for c in sorted(glob.glob(f"{src}/v2clip*")):
    k = c[-1]; ins = sorted(glob.glob(f"{c}/frames/*_in.png")); log = json.load(open(f"{c}/poses.json"))["log"]
    for i, p in enumerate(ins):
        put(f"av2_{k}", "in", i, Image.open(p))
        for sub, st in (("independent", "ind"), ("temporal", "tmp")):
            o = f"{c}/{sub}/{i:04d}.png"
            if os.path.exists(o): put(f"av2_{k}", st, i, Image.open(o))
    fi, _ = score(f"{c}/score_ind.txt"); ft, _ = score(f"{c}/score_tmp.txt")
    json.dump({"n": len(ins), "hz": 10,
               "desc": f"Argoverse 2 drive {log[:8]}, chase view from the 7 ring cameras with corrected geometry (undistorted, uncropped, "
                       f"per-camera capture time, feathered blend, mipmapped full-res textures). Model: one-step fine-tuned Fixer (run 3, "
                       f"trained on the corrected renders, moving objects masked). Flicker in the filled regions, model output vs warped previous frame "
                       f"(before blending): independent {fi}/255 → temporal carry-forward {ft}/255.",
               "streams": [{"dir": "in", "title": "A render (corrected geometry, holes black)"},
                           {"dir": "ind", "title": f"model, frames independent (flicker {fi})"},
                           {"dir": "tmp", "title": f"model + carried-forward previous output (flicker {ft})"}]},
              open(f"{V}/av2_{k}/manifest.json", "w"))
    clips.append({"id": f"av2_{k}", "title": f"AV2 street {k}"})
for r in sorted(glob.glob(f"{src}/carla_run*")):
    rid = os.path.basename(r); n = len(glob.glob(f"{r}/chase/*.jpg"))
    for i in range(n):
        put(rid, "gt", i, Image.open(f"{r}/chase/{i:04d}.jpg"))
        tiles = [Image.open(f"{r}/{c}/{i:04d}.jpg").resize((480, 360)) for c in ("front", "rear", "left", "right")]
        m = Image.new("RGB", (960, 720)); [m.paste(t, ((j % 2) * 480, (j // 2) * 360)) for j, t in enumerate(tiles)]
        put(rid, "fish", i, m)
    json.dump({"n": n, "hz": 10, "desc": "CARLA Town10HD: the Mustang with YOUR 4-fisheye rig (190°, grille / trunk / under each mirror, "
                                          "placed on CARLA's Mustang body), autopilot in traffic, manual exposure identical on every camera. "
                                          "Left: ground-truth chase camera. Right: the 4 fisheyes (front, rear / left, right).",
               "streams": [{"dir": "gt", "title": "GROUND TRUTH chase camera"}, {"dir": "fish", "title": "4 fisheyes: front · rear / left · right"}]},
              open(f"{V}/{rid}/manifest.json", "w"))
    clips.append({"id": rid, "title": "CARLA · your rig"})
json.dump(clips, open(f"{V}/clips.json", "w"), indent=1); print(clips)

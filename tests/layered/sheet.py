"""Side-by-side sheet: rows = views, columns = capture dirs/prefixes.  sheet.py out.jpg dir:prefix:label ..."""
import sys
from PIL import Image, ImageDraw
out, cols = sys.argv[1], [a.split(":") for a in sys.argv[2:]]
views = ["chase", "orbit", "low", "context", "top"]
views = [v for v in views if all(__import__("os").path.exists(f"{d}/{p}-{v}.png") for d, p, _ in cols)]
w, h = 960, 540
S = Image.new("RGB", (w * len(cols), h * len(views)))
for r, v in enumerate(views):
    for k, (d, p, lab) in enumerate(cols):
        im = Image.open(f"{d}/{p}-{v}.png").convert("RGB").resize((w, h))
        dr = ImageDraw.Draw(im); dr.rectangle((0, 0, 330, 26), fill=(0, 0, 0)); dr.text((6, 6), f"{lab} · {v}", fill=(255, 255, 0))
        S.paste(im, (k * w, r * h))
S.save(out, quality=88)

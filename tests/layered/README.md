# Pipeline L — layered scene

A second chase-view pipeline next to A (depth mesh + E1). Viewer: **Pipeline → L · layered**
(`?pipe=L`; `&objs=pixel` per-pixel object depth, `&ground=raw` unrefined ground).

Idea: split every camera image by meaning (ground / objects / sky), and give each layer the treatment that
suits it. Generation is allowed only where invented detail can't mislead (ground texture, sky), and only in world
space, so it is computed once per patch of ground, cached, and can't flicker.

| Layer | How | Live cost (est.) |
|---|---|---|
| Segmentation | ADE20K per camera (Mask2Former-L offline; SegFormer-B0 live) | 6.7 ms for 4 cams batched (L4) |
| Ground | top-down texture at 1 cm on a smooth heightfield, painted **only from ground pixels**, each texel from the camera that sees it sharpest (projection Jacobian), mip-filtered, per-camera gain; cameras self-levelled to the ground | GPU projective lookup, ms; numpy here |
| Ground refine | **detail transfer**: low frequencies from what the cameras saw (blurred to the scale they resolved), high frequencies quilted from the car's own sharp near-field ground of the same material. No generator. | detail-texture shader + exemplar refresh |
| Objects | per-camera depth cards cut at semantic and depth edges; each object placed by where it touches the ground; non-vehicles as **stixels** (one distance per column → vertical) | ms |
| Sky / far field | panorama at infinity from sky + far pixels, smooth fill; below the horizon, the ground's colour by direction | ms |
| Polish (optional) | zero-shot Difix on the final frame | 147 ms @512×288 L4, 75 ms L40S |

Build (Mac, after `segment.py` on the GPU box):

    python tests/layered/ground.py         # BEV mosaic + heightfield + class map   (~2 min numpy)
    python tests/layered/detail.py         # detail transfer → bev-refined.png       (~15 s)
    python tests/layered/objects.py        # stixel cards (STIXEL=0 → per-pixel)     (~5 s)
    python tests/layered/sky.py            # env panorama
    python tests/layered/export_viewer.py  # → tests/t4/viewer/layered/
    sh tests/layered/capture.sh <dir>      # A vs L screenshots of the viewer presets

GPU-side: `segment.py` (segmentation + timings), `difix_frames.py` (polish),
`refine_ground.py` (the rejected SDXL differential-diffusion ground fill, kept for comparison).

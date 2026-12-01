# Results

| Test | Status | Decision |
|---|---|---|
| T0 Surface GPU compute | ✅ Pass | Phase B (on-device refiner) stays alive: FP16 CNNs on the GPU, ≥512×288 |
| T1 Cellular RTT | ⏸ Skipped | No router/SIMs yet |
| T2 Camera latency | ⏸ Skipped | No cameras yet |
| T3 Calibration | ⏸ Skipped (phone) | Phone photos use Samsung shape correction (on) + EXIF focal length (13 mm-equiv.) as an ideal pinhole. Real fisheyes: calibrate later with the checkerboard shown full-screen on the Mac (no printer needed). |
| T4 Bowl render | ✅ Done (baseline) | Bowl works near the car; tall nearby objects smear and far ground streaks → needs measured depth (T5). Fixed wall beats hand-tuned per-azimuth. Real fisheyes must be ≥170° (phone 106° leaves corner gaps). |
| T5 Learned depth | ✅ Done | DA3 (offline) gives usable poses + metric depth; a DA3-measured wall fixes nearby-object smear. Learned models are cloud/offline only; live rig uses fixed calibrated poses. **Always apply EXIF orientation.** Best render: textured per-camera depth meshes. Splats fit training views but streak from the chase view with car cameras only. |
| T6 Difix realism gap | ✅ Done | Zero-shot Difix is a mild cleanup; Difix+ref adds real realism but hallucinates (grass→pavers, holes→walls). Not demo-ready without fine-tuning (T9); fix coverage with cameras, not inpainting. |
| **L Layered pipeline (new)** | ✅ Built | Second pipeline in the viewer. Ground/objects/sky handled separately; ground refined by detail transfer from the car's own near field (no generator); stixel objects. Fewer smears than A in every view; zero-shot Difix works far better on L's output than on A's. |
| **G Pose-conditioned view synthesis (new)** | 🟡 First test | SEVA (Stable Virtual Camera 1.1), zero-shot, 9 posed photos → chase view. Coherent, photographic scene with the right layout (checked against 2 held-out real photos); no smears or holes. Cars become blobs; sky colour off. 15 steps ≈ 50; ~1 min for 3 views on the L4 — offline/teacher tier, not live. |
| E2 Frame cleanup (explore) | ✅ Done | Generic img2img drifts from reality; Difix stays faithful but mild → T9. Bake refinements into textures to dodge per-frame latency. |
| E1 Hole inpainting (explore) | 🟡 In progress | Panorama-on-bowl fill: wrong by construction. Chase-view inpaint lifted to 3D with anchored depth: works from the chase view and moderate orbits (generated roof sits on the house); needs more viewpoints and a better model. |
| T7 Refiner speed | ✅ Done | L40S: Difix 75 ms @512×288, 235 ms @1024×576 (fp16). L4: 147 ms @512×288 (E2). T4 (Wavelength-class): 324 ms → not live. Cloud live path needs L40S-class or a distilled model. |

## Grid artifact diagnosis + aesthetics track (2026-11-30)

**Grid:** FFT of the outputs (high-pass, peak / neighbourhood): renders and zero-shot Fixer ≈ 1.0 at every period; every
fine-tune shows a strong **16-px fundamental with 8- and 4-px harmonics** (arm A step 1,000: 5.1 / 4.8 / 5.9; step 5,000
3.3 / 3.0 / 4.6; run 5 4.5 / 4.2 / 5.3). 16 px = DiT patch (2×2 latents) × VAE stride 8 → it is the transformer's patch
grid, created by our fine-tuning, not the decoder. Prime suspect: the LPIPS weight (1–5× in all runs vs Fixer's 0.3).
Plan: 4 × 55-min ablations from the original Fixer (LPIPS 0.3 / 1.0 / 0 with decoder frozen; 0.3 + decoder trained),
scored with `evalkit.grid_score` + exam fill quality, before any further long run. (Blocked at the moment: SSH to the
boxes refused after the Mac's IP changed — security group needs updating.)

**Embrace the gaps** (`tests/styles/styles.py`, viewer `styles.html`, `tests/styles/figures/carla_exam_all_styles.jpg`):
nine looks that turn holes / smears / uncertainty into a deliberate aesthetic, on 3 AV2 streets + the CARLA exam.
An uncertainty map (holes + streaky stretched texture near holes, from the structure tensor) drives most of them.
Geometry-stage: fog of war, hologram scan, pixel drip/melt, datamosh (temporal), voxel world, point cloud, night vision.
Model-stage ("honest"): ink (seen = colour, invented = pencil sketch), dream watercolour (invented = soft washes).
All are cheap 2D post-processes (ms–tens of ms per frame on a GPU) — no training, live-capable.

## Research round 2: GEN3C, Fixer, DA3 Gaussians (2026-11-28)

Shortlist from a literature/model search (sources in the session notes): GEN3C (NVIDIA, 3D cache → camera-controlled
video diffusion), NVIDIA Fixer (Cosmos single-step successor of Difix), DA3's feed-forward Gaussian head,
multi-image editing (Qwen-Image-Edit). Skipped: Lyra (single image, H100), FreeVS (lane-shift driving, roof cams),
TrajectoryCrafter (monocular video input). Account: P-instance quota 0 (no A100/H100 without a quota increase);
G quota 32 vCPU → L40S g6e.2xlarge (g6e.4xlarge had no capacity in any AZ).

**D — DA3 Gaussian head** (`tests/da3gs/`, DA3-GIANT `infer_gs=True` on the 9 photos, 5 s; renders 30–60 ms on the L4;
`figures/da3gs-vs-A.jpg`). No holes anywhere, but fog: semi-transparent blur over everything, the SUV a ghost,
even re-rendering an input camera is soft. Trained for denser, inward views. Rejected.

**Why fills land in the wrong place (2026-11-28, after review).** In stages 4/5 the Civic and SUV appear twice,
offset. Overlay of A's camera pixels and SEVA's render at the identical chase camera
(`tests/g_seva/figures/why-the-civic-doubles.jpg`): SEVA's whole scene sits larger and lower, as if closer — its own
estimate of scene depth from 9 low photos differs from DA3's. Pasting its pixels into A's holes puts a second Civic
next to A's. The 3D lift is not the cause (it follows the chase rays, so from the chase view it reproduces the 2D
fill exactly). Stage 3 lines up because SDXL inpainting is conditioned on A's own chase frame: it continues A's
pixels by construction. **Rule: generators conditioned pixel-for-pixel on the rendered chase frame (inpainting, Fixer)
stay aligned; generators that synthesise their own view (SEVA, DA3-GS) must independently agree with A's geometry,
and from these cameras they don't.** With the chase view fixed, cleanup can live entirely in screen space (render A →
2D fill conditioned on the frame → Fixer); lifting to 3D is only a debugging aid. A's own cross-camera disagreement
(24 cm median) still leaves faint doubles that only better geometry fixes.

**C — GEN3C (`tests/gen3c/`, `figures/gen3c-chase-vs-S.jpg`; Compare stage 6, first 2D frame).** NVIDIA's 3D-cache +
Cosmos-7B video diffusion, zero-shot, on the L40S (g6e.2xlarge, full offload, 41 GB GPU / 35 GB RAM). Input: 2 key
frames — the dash photo above the hood (DA3 depth) and A's camera-pixels chase render (depth pass, hole mask) —
and a 121-frame path dash → chase, held at the chase pose; the last frame is the result. 17.3 min for 121 frames
(no prompt, guidance 1). Setup: conda env per INSTALL.md + 3 fixes (MoGe's install upgraded huggingface-hub/numpy →
pinned back; apex `list[int]` annotation → `List[int]`; weights via hf_transfer, no T5: `--disable_prompt_encoder`).
- Most photographic frame of any pipeline: whole cars with clean bodies, a complete house and porch side, sharp
  bushes, a believable lawn. Aligned to A: median 1 px between A's edges and GEN3C's (it is conditioned on A's own
  render — the frame-conditioned rule holds).
- Invents more than S: the SUV becomes a different, smaller white car; a shed/tent appears far left; the
  basketball hoop becomes a bare post. Ground keeps some of A's streak structure (it follows the cache).
- Upper bound / teacher, not a live path: minutes per clip; a live version is a distilled causal student.

**Distillation pilot (`tests/distill/`, `figures/finetune-pilot.jpg`).** Fixer fine-tuned 50 min (5,300 steps,
L40S) on 4,507 Argoverse 2 (render → real photo) pairs from 29 drives; 2 drives held out. Held-out metrics improved a lot
(L2 0.54 → 0.10, L2 in holes 0.97 → 0.09, LPIPS 0.61 → 0.49) but the images got worse: holes become a grey average,
real detail is blurred away, and a fine grid pattern covers everything; on the yard chase frame it destroyed the
image. Classic regression-to-the-mean from an L2-dominated loss with no adversarial term, at a learning rate that
also damaged the pretrained detail. Fixer's own recipe uses a GAN discriminator, CLIP and Gram losses for this
reason. Lessons for run 2: Fixer's full loss (GAN + LPIPS + Gram), lower LR / LoRA-style partial training, loss on
holes vs. rest balanced, more drives, and an image check every few hundred steps, not just L2.

**Distillation run 2 (`figures/run2-snapshot-step3500.jpg`).** Same data grown to 8,705 pairs / 59 drives; Fixer's own
loss recipe (LPIPS ×5, Gram/style after 300 steps, CLIP-based GAN discriminator) and LR 2e-6; 55 min, ~4,900 steps;
snapshots every 500 steps. Works: in one step it fills holes with sharp plausible street (whole trucks, legible shop
signs, sky, lawn + house on the yard frame) and cleans smears. Plateaued by step 500 (L2-in-holes 0.15 vs 0.97 zero-shot;
the GAN keeps it sharper rather than lower-L2). **70 ms/frame (14 fps) on the L40S** at 1024 px — the first
fill+fix model in live range. Faults: soft patches in large sky holes, occasional ghost objects in big holes; frames
are processed independently (flicker in video not yet addressed).

**Review fixes (2026-11-29).** An external code review found real bugs; two verified directly:
DA3 centre-crops a mixed portrait/landscape batch to the smallest shape (`_unify_batch_shapes`) — AV2's front camera
is portrait — and texture UVs ignored that crop (colours slid up to ~12 % of the width at image edges); AV2 ring
cameras have strong barrel distortion (k1 ≈ −0.28) that was ignored. Fixed in `tests/distill/av2_geom.py`
(undistort, pad to a common square, UVs from intrinsics, each camera at its own capture pose + motion-corrected lidar,
feathered 1/d² blend, full-res mipmapped textures, correct principal-point term in the projection). Black wedges
between cameras gone, houses/crosswalks continuous, chase holes ~32–41 % → ~22–25 %. Also: v2 training pairs mask
MOVING objects (AV2 cuboids at both times) and the GAN sees own-car/moving pixels blanked; `--val_logs` required.
Flicker metric was inflated (measured after a 0.6 blend = ×0.4 by construction): now measured on the model output
before blending, with rounding, feathered blend and a carry-age limit (15 frames). Honest numbers on the corrected
clips (old model): 13.1 → 10.0 and 16.0 → 11.2. CARLA: manual exposure identical on all cameras (no bloom/flare/
vignette/lens distortion); rig placed on CARLA's Mustang body (front camera was inside the bumper); fresh server per
recording. Viewer video: all frames preloaded/decoded, panes drawn on canvases in one animation frame; JPEG q95 4:4:4.

**Flicker fix without retraining (`tests/distill/temporal_infer.py`; Video tab, third stream).** Independent frames
re-imagine every hole each frame (cars and trees pop in and out). Now: the previous output is forward-warped into the
current chase view (A's depth, holes filled from the nearest camera depth, sky at 300 m; ego poses — the chase camera
is rigid to the car), pasted into A's holes before the model runs, and blended 0.6 with the model's output in the
holes. Camera pixels stay fresh every frame, so real moving cars are always current. Flicker score (mean |out[t] −
warp(out[t−1])| in hole pixels): clip 1 14.7 → 7.2 (carry-forward only) → **3.1** (+ blend); clip 2 11.8 → 2.3;
clip 3 17.5 → 3.4. Remaining: smeared trails where a warped fill drifts (no depth for filled pixels), and the ego
footprint (to be covered by the car model). Next: train with the warped previous frame as an input (needs video pairs).

**Video tab + new test footage.** Viewer → **Video**: frame sequences with play/step. AV2: 3 new streets (val drives,
80 frames @10 Hz each; `tests/distill/av2_clip.py`), A render vs run-2 model. CARLA (`tests/carla/carla_rig.py`,
CARLA 0.9.15, Town10HD): `vehicle.ford.mustang` on autopilot in traffic with the user's 4-camera rig as 190°
equidistant fisheyes (stitched from 6 cube faces; UE roll sign flipped) + a ground-truth chase camera at the viewer's
chase pose + chase depth; 300 frames. KITTI-360: public S3 zips read remotely (remotezip) — 300 frames of drive
0007 from both 180° side fisheyes + the front camera, without the 355 GB download.

**S — screen-space pipeline (Compare stage 6; `tests/screen/`, `figures/screen-space-pipeline.jpg`).** Everything on the
chase frame itself: A's camera pixels at the chase camera (37 % holes; 12 % of the frame below 0.7× screen resolution =
the streaks) → pass 1: SDXL inpainting of the holes, conditioned on the frame + the real car photos via IP-Adapter
(scale 0.6) + an automatic prompt built from the segmentation classes (no hand-written scene description) → pass 2:
streaky regions regenerated at strength 0.45 → Fixer (t 250). L4: 11.7 s + 6.0 s + ~0.2 s at 1344×768.
- Cars, garage, house stay exactly where A's pixels are — no doubled Civic/SUV (cf. stages 4/5).
- Holes become a coherent house, porch side and trees; the IP-Adapter carries the real colours (brick, autumn trees).
  Seeds differ in what they invent left of the house (seed 0: a beige neighbouring house; seed 1: house continued).
- Pass 2 is weak (strength 0.45 mostly keeps the streaks' structure); Fixer does more for the streaks than pass 2.
- Remaining: grey tree-leak blobs top-right (A's own pixels, high-resolution so untouched), a smear seam under our car.

**Fixer on A** (`tests/fixer/`, zero-shot, 1024 px, ~0.22 s/frame on the L4 from the warm-up rate;
`figures/fixer-on-A-stages.jpg`). Clear, faithful improvement on every stage: radial ground streaks become leaf
texture, SUV and garage sharpen, tree smears clean up; nothing invented, holes stay holes (it repairs, it doesn't
fill). Best: Fixer (t = 250) on stage 3 (A + SDXL fill). Much stronger than zero-shot Difix was on A (E2). A
per-frame refiner in the cloud at L4/L40S speed — the first candidate for a live quality pass.

## Car cameras only (2026-11-28)

Until now every pipeline's geometry came from DA3 run on 12 photos — the 9 car photos **plus the 3 context shots**.
Pixels were always car-camera-only, but poses and depth were not. Rebuilt everything on DA3 with the 9 car photos
(`tests/t5/out/da3_9_hi.npz`, 756 px, 4.8 s on the L4): pose residual vs the rig 0.26 / 0.42 m (12-photo run:
0.22 / 0.34 m). With only low cameras the rig fit leaves 'up' loose: the world came out tilted 3.1° (ground 0.45 m off
at 10 m; the measured wall collapsed to 4–6 m everywhere). Fixed by one global levelling of all cameras together
(`tests/t5/align.py`, used by A's mesh/texture export, the layered loader and G's scene) — measured wall back to
~10 m ahead / ~4 m to the SUV / ~20 m behind. Rebuilt on it: A (meshes, textures, measured wall), E1 for A (seed 0),
L's layers (L's E1 fill removed, not rebuilt), G (SEVA chase render), A + G. The context photos are no longer used
anywhere except as held-out ground truth in G's first test. E1's SDXL prompt is still hand-written for this yard.

**G-first (Compare stage 5).** The reverse of A + G: G's chase render everywhere, A's real pixels only where A's best
camera saw the surface at ≥ screen resolution. New viewer pass `?qualpass`: per fragment, (best camera's source px
per metre on the surface, with the depth-map visibility test) ÷ (screen px per metre in this view). In the chase view
A is at ≥ 1× on 41 % of the frame (house front, garage, fence, SUV side, mid-distance ground); the near ground and
the bushes are below (the streaks). `tests/g_seva/gfirst.py`: trust map smoothed into regions, G colour-matched to
A on the trusted part (G was warmer: Lab shift 9 / −3.5 / −8.5), our car's footprint in G (a red blob) replaced by
the surrounding ground, lifted with `lift.py` pulled 3 % toward the eye so it draws over the A pixels it replaces.
`tests/g_seva/figures/A-stage3-4-5-gfirst-9cam.jpg`:
- Stage 5 removes the streaks in the near ground and right-hand bushes, but G is softer (768×576 upscaled) so the
  sharp A patches next to the car read as islands with visible seams; G's roof on the left is off.
- Stage 4 (G only in A's holes) and stage 3 (SDXL in A's holes) stay closest to what the cameras saw.

## G — Pose-conditioned view synthesis (2026-11-28)

Instead of reprojecting pixels through hand-built geometry and patching the rest, give a model trained on large
multi-view datasets the 9 photos *with their poses* and ask for the image at the chase pose. Model: Stable Virtual
Camera (SEVA 1.1, ~1.3B, `stabilityai/stable-virtual-camera`), zero-shot, `img2img` task, 768×576, cfg 3
(`tests/g_seva/`: `make_scene.py` builds the scene folder from DA3's joint poses; `run_seva.sh` on the GPU box).
Setup notes: SEVA's VAE repo (`stabilityai/stable-diffusion-2-1-base`) is gone from HF → `sd2-community` mirror;
with 9 inputs SEVA switches to its semi-dense mode and crashes in `img2img` → `--num_input_semi_dense 100`.

**Faithfulness check:** the two real 15-ft-back context photos are held out and rendered at their DA3 poses
(`figures/seva-vs-real-and-A.jpg`, real | SEVA, plus A vs SEVA chase).
- Right: house, garage, fence, driveway, lawn, tree line all where they are in the real photo; a coherent full roof;
  photographic driveway and leaf-covered lawn; no smears, no holes, no black.
- Wrong: cars. The white SUV (seen only from the side, close) becomes a melted white blob; our own car (its paint is in
  every photo) a red blob. The sky is blue (from the dash photo) where the real one was overcast. A second house
  appears top-right in the chase view.

**Speed (L4, 3 targets, 21-frame window):** 4.3 s per step; 50 steps 3.5 min, 15 steps 64 s with ~the same result,
6 steps blurry (`figures/seva-steps-50-15-6.jpg`), + ~35 s model load. Far from live: a one/few-step distilled
student would be needed (multi-day training), or G used only where per-place latency is fine.

**A + G (stage 4 in the Compare tab; first built on the 12-photo geometry, since rebuilt car-cameras-only).** G renders the chase camera (85° vertical fov, 4:3, so the lifted layer covers a
16:10 window; 50 steps, 4.1 min on the L4); its pixels fill only A's holes (40 % of the frame: roof, sky, left of the
house, tree gaps, under our car), DA3 depth on the composite, lifted with E1's `lift.py` anchored to A's real depth
(band residual 17 %). `figures/A-stage1-3-4-and-G.jpg`:
- vs SDXL fill (stage 3): no duplicated SUV rear (E1 drew a second SUV back on the left; G's fill keeps the SUV compact),
  the house continues left coherently (porch, wall), tree gaps get tree texture instead of grey blobs.
- Still A underneath: the ground streaks and stretched SUV side are A's own pixels, which stage 4 never replaces;
  the roof edge shows a faint double where G's roof meets A's.
- G alone is still the most photo-like frame; A + G keeps more real detail (garage contents, fence, SUV side).

**Reading:** G is the first pipeline whose chase view looks like a photo of the right place. Its weakness (nearby
vehicles) is exactly where A's geometry is strongest, and A's weakness (everything unseen: roof, sky, grazing ground)
is where G is strongest.

## L — Layered pipeline (2026-11-28)

A second pipeline, built from the same 9 photos (`tests/layered/`, README there; viewer **Pipeline → L**).
Figures: `tests/layered/figures/` — `chase-A-vs-L-vs-polish.jpg`, `orbit-top-A-vs-L.jpg`, `ground-bev-stages.jpg`.

**Idea:** A treats every pixel the same (depth mesh + projective texture), so wheels, trunks and grazing
ground all stretch into radial smears. L splits each photo by meaning and gives each layer its own model:
- **Segmentation** (ADE20K, Mask2Former-L; L4 42 ms/img; live candidate SegFormer-B0 6.7 ms for 4 cams):
  clean on all 9 photos; the ego car comes out as "car" for free.
- **Ground = one surface, top-down texture.** Each camera levelled to its own ground fit (cameras disagreed by
  1–30 cm in height; after: ±1–2 cm near the car). 1 cm/texel over ±16 m on a 1 m heightfield (the yard rises
  ~0.3 m to the right). Only ground pixels paint it; each texel from the camera with the best worst-direction
  resolution (projection Jacobian), mip-filtered; per-camera gains 0.85–1.37 (phone auto-exposure). Coverage 39 %,
  28 % of that at true 1 cm detail — the rest is grazing.
- **Ground refinement — detail transfer, not generation.** Low frequencies = what the cameras saw, blurred to
  3× the geometric footprint (the phone's processing is softer than geometry says); high frequencies = patches
  quilted from ground of the same material seen sharply right next to the car (≥ 150 px/m), luminance-matched.
  Sharp texels are kept untouched. 15 s numpy; a detail-texture shader live. Every texture element is real
  ground from this place; nothing new can appear.
  - Rejected first: SDXL differential diffusion on the top-down map (per-texel strength from resolution,
    11.8 s on the L4). With most of the canvas free it composed a new yard — green lawn, borders, a roof.
    Same lesson as E2, now in top-down space.
- **Objects = depth cards** cut at semantic boundaries as well as depth jumps; each object re-scaled so its bottom
  sits on the ground where it touches it (corrections 0.97–1.14× of DA3) — what will let a small live depth
  model work. Non-vehicles as **stixels** (one horizontal distance per image column, median-smoothed): hedges,
  walls and trees stand up instead of smearing; vehicles keep per-pixel depth.
- **Sky / far field:** panorama at infinity from sky + far pixels (8 % of the upper hemisphere seen), smooth fill;
  below the horizon the ground ring's colour per direction.

| | A (depth mesh + E1) | L (layered) |
|---|---|---|
| Ground | radial streaks; holes beside objects | continuous, no streaks; all ±16 m filled with real-material texture; softer than A's sharpest spots |
| SUV / cars | stretched rear, wheels smeared onto lawn | solid, wheels on the ground; unseen sides still missing |
| Trees, hedges | blobs, sky holes | cut against the sky, vertical (stixels); crowns still ragged |
| Top / orbit views | spikes, black voids | clean plan view; no voids |
| Sky / horizon | inpainted (E1) | blue/overcast fill; flat tan "far ground" band where nothing stands at the horizon |
| Generator in the loop | SDXL inpaint (E1), per place | none |

**Per-frame polish:** zero-shot Difix on L's frames (`difix_frames.py`, 1024×576, L4 0.86 s) is a much bigger
improvement than on A's (E2): the ground becomes photographic leaf litter, the SUV sharpens, sky blobs vanish.
L's remaining damage is mostly softness, which a one-step fixer is trained for; A's smears weren't. It still
invents a little (a fence in the right-hand bushes, posts where a power-line streak was). Live only via the cloud
(L40S 75 ms @512×288) or a distilled student.

**Compare tab + E1 on L (2026-11-28).** Viewer opens on **Compare A ⇄ L**: one shared camera, a stage ladder
with the same ingredients in both (1 camera pixels only · 2 + fill without a generator · 3 + generated fill), flip with
<kbd>space</kbd> or split side by side (`?stage=2&cmp=L&split`). `stages-1-2-3-A-vs-L.jpg`:
- At stage 1 both pipelines cut the house off at the same place — nothing above the phones' field of view. A's
  full roof in the default view was E1's SDXL fill, not geometry.
- E1 on L (same prompt, model, seeds as A's E1; holes = everything L doesn't draw at stage 2: unseen sky, beyond
  the 16 m ground; `stage3-A-vs-L-with-e1.jpg`): seed 2 continues the real gable into a full roof; the fill also
  adds a neighbouring house top-right. 4 × 15 s inpaint + DA3 on the L4; lift band residual 16 % (A's: 7 %) — the hole
  edges in L run along stixel cards and the sky, not a continuous mesh.
- Both fills only hold near the chase view they were painted from: from low/context views L's lifted roof becomes
  floating shards, A's leaves black gaps. Multi-view fills (or a fill in world space) are needed either way.

**Cross-camera agreement (2026-11-28, after review of the chase view).** A looked more geometrically consistent
(SUV shape, distances, the hoop area). Measured: for camera pairs that see the same objects, median distance between
their 3D object points (`objects.py` with `DUMP=`, flags `LEVEL`/`RESCALE`/`STIXEL`):

| config | median disagreement |
|---|---|
| DA3 joint poses, per-pixel depth (what A uses) | 24 cm |
| + per-object ground-contact rescale | 24 cm |
| + stixels | 36 cm |
| per-camera levelling only | 30 cm |
| levelling + rescale | 47 cm |
| **L as built** (levelling + rescale + stixels) | **49 cm** |

L's per-camera steps each fix one camera in isolation and together double the disagreement between cameras, so the
same wall or SUV lands in two places → the shards and the misplaced hoop. A also blends cameras with a visibility test,
which hides its remaining 24 cm. → L's object layer should go back to A's (joint poses, per-pixel depth, multi-camera
blend); L's ground needs one global levelling transform instead of per-camera ones.

**Decisions / next:**
- L is the better live geometry pass: fewer artifacts with no generator, and every expensive step is per
  place (ground texture, exemplars), not per frame. The per-frame ML is segmentation (+ small depth).
- Moving car (not testable with stills): the ground map accumulates — ground under/behind the car was seen
  seconds earlier at full resolution, and the near-field exemplar refreshes continuously.
- Bake Difix outputs back into the ground texture (world space) instead of per frame, to get the polish
  without per-frame cost or flicker.
- Unseen sides of cars: amodal completion (image→3D for detected vehicles), the remaining big gap.
- Horizon: a far-field band from the far pixels the cameras did see, instead of flat ground colour.

## E2 — Whole-frame cleanup of the chase render (exploration, 2026-11-27)

Input: the final chase frame (textured mesh + E1 fill + box car). Each method run warm on the L4
(`tests/e2/clean_frame.py`, `timings-l4.txt`; `e2-frame-cleanup.jpg`).

| Method | 512×288 | 1024×576 | What it does to the frame |
|---|---|---|---|
| Difix, 1 step (zero-shot) | 147 ms | 703 ms | Faithful: sharper ground, cleaner tree blobs and edges; same house, same cars. Mild. |
| SDXL-Turbo img2img, strength 0.35 | 245 ms | 821 ms | Looks more like a photo but already a different house and SUV |
| SDXL-Turbo, strength 0.5 | 310 ms | 927 ms | A different street; the red box becomes a stop sign |
| SDXL 25 steps, 0.30 / 0.45 | — | 2.1 / 2.9 s | Prettier, and further from reality (new house, new trees) |
| Real-ESRGAN ×4 (sharpness only) | 77 ms from 256×144 | 513 ms from 512×288 | Upscaling, no repair |

- General image generators drift from reality as soon as they're strong enough to help; only the
  pixel-aligned refiner (Difix) keeps the scene true. Confirms the report's choice. Zero-shot Difix is too
  mild — it hasn't seen this kind of damage (smears, stretched textures, fill seams) → T9 fine-tune.
- T7 L4 number (was missing): Difix 147 ms at 512×288 (L40S: 75 ms).
- Latency: per-frame cleanup only fits the cloud path (~250–450 ms end to end) or a distilled student (T12).
  A way around per-frame cost: **bake** — refine slowly, project the result back onto the mesh textures
  (Difix3D+ "distill back"); the live render stays a cheap geometry pass at full fps.

## E1 — Hole filling by inpainting (exploration, not a report test) (2026-11-27)

Goal: fill what no camera saw with plausible content instead of black, without duplicates.
**Pipeline** (`tests/e1/`): render 6 cube faces of the textured DA3 mesh from the car (eye 1.3 m, holes in
magenta; viewer `?cam=…&holes`) → stitch an equirect panorama + hole mask (`stitch.py`; 67 % hole — sky above
the phones' FOV, under the car) → diffusion inpainting on the L4, real pixels composited back (`inpaint.py`)
→ the viewer re-textures the measured-wall bowl from the panorama by direction and draws it behind the mesh.
The backdrop now shows the same scene as the mesh (no second copy of the house), and nothing is black.

| Model | time (L4, 2048×1024) | result |
|---|---|---|
| SDXL inpainting 0.1 | 66 s load, ~32 s/image | seed 1 usable (autumn trees, sky); flat grey patches remain in thin gaps and at the poles; seed 0 put brick in the sky |
| FLUX.1 Fill [dev] | — | gated: needs the HF licence accepted |

`e1-pano-backdrop.jpg`: left measured-wall bowl photos, right inpainted panorama (chase / low).
Limits: equirect distortion near the poles confuses the model; content behind objects as seen from the chase
camera is still thin; each run invents different content (fine offline, would flicker if re-run live).

### E1 option 1 — inpaint the chase view, lift it into 3D

The panorama-on-bowl fill above was wrong by construction (2D fill on a one-distance oval wall). Instead:
capture the chase view with holes + a depth pass (`capture_view.sh`, viewer `?depthpass`) → SDXL inpaint
that normal perspective image, holes pre-filled with surrounding colour (`inpaint_view.py`, ~15 s/seed on
the L4) → DA3 depth on the filled image → scale it to the real depth around the holes and diffuse the
remaining log-ratio into them so filled surfaces meet real ones without a step (`lift.py`; band residual
7 %) → a vertex-coloured mesh layer in the viewer ("generated fill", `genfill.*`).

- `e1-chase-inpaint-seeds.jpg`: given the whole house, SDXL continues it — 2 of 4 seeds draw a proper
  shingle roof, blue sky, trees. Small holes inside tree canopies stay blurry.
- `e1-lifted-fill-views.jpg` (chase / low / orbit / far back): from the chase view it matches the fill; from
  an off-axis orbit the generated roof still sits on the house. Breaks: areas the chase view didn't see stay
  black (low, far views); invented objects (the SUV's rear) become flat cards; tree gaps streak.
- Next: fill a few more viewpoints in turn (each sees the earlier fills as real), FLUX Fill for quality,
  and keep fills of object parts (cars) out — let those fade instead.

## T6 — Difix realism gap (2026-11-27)

**Inputs:** clean 1024×576 renders from the T4 viewer with the DA3-measured wall (`tests/t6/inputs/`):
chase, chase with fixed wall, "your photo" context view, low side view. Models: `nvidia/difix` and
`nvidia/difix_ref` (NVIDIA non-commercial licence; fine for personal use). Reference image for difix_ref:
the real context photo for the context view (best case — it's the same viewpoint) and the dash photo
otherwise (realistic case — a live forward camera). Also tested: pre-filling the black holes with OpenCV
inpainting before Difix. Scripts: `tests/t6/run_difix*.py`; figures: `tests/t6/figures/`.

| Variant | Result |
|---|---|
| Difix, zero-shot | Sharper; grass streaks become grass-like texture. Holes, SUV stretch and box car unchanged. Mild. |
| Difix + reference photo | Clear jump: house/trees/SUV look photographic, colours pulled to the real overcast light. But the streaky ground turns into a **brick-paver pattern**. |
| Holes pre-filled + Difix(+ref) | Holes become plausible-looking but **invented** content (brick walls, siding). |

**Decisions:**
- Zero-shot Difix is not enough for a Phase A demo. Fine-tune on own (input render, real target) pairs
  (T9) so it learns this rig's artifacts (streaks = ground, not pavers).
- Don't inpaint coverage holes with a generator in a driving display — fix them with camera
  coverage (fisheye width, T4) and keep the validity mask; tint/fade low-validity regions.
- A live reference frame (front camera) is worth feeding the refiner: it fixes colour/lighting.

## T7 — Refiner speed (2026-11-27)

Difix one-step, fp16 after warm-up, single frame (`tests/t7/time_difix.py`, raw `tests/t6/timings-l40s.txt`):

| GPU | Difix 512×288 | 768×432 | 1024×576 | Difix+ref 512×288 | 1024×576 |
|---|---|---|---|---|---|
| L40S (g6e.xlarge, $1.86/h) | 75 ms | 127 ms | 235 ms | 109 ms | 440 ms |
| T4 (g4dn.xlarge, $0.53/h) | 324 ms | 693 ms | 1275 ms | 581 ms | 2570 ms |
| L4 (g6.xlarge) | no capacity in us-east-1 (all AZs, 2026-11-27) | | | | |
| M4 Mac (MPS) | not run | | | | |

**Decisions:**
- T4 (the only Wavelength GPU) is too slow for full Difix live → the edge path needs a distilled,
  smaller refiner; full Difix only fits L40S-class at ≤768×432 (~8 fps at 1024×576 even there).
- Phase A cloud refiner: L40S @512×288–768×432, or distill early. Expect L4 ≈ between T4 and L40S.
- g6/g5 capacity in us-east-1 is unreliable: use spot/other regions or plan for g6e.

## T5 — Learned geometry on the phone photos (2026-11-27)

**Setup:** AWS g6e.xlarge (L40S 48 GB; g6/g5 had no capacity in us-east-1), PyTorch DLAMI.
Models: VGGT-1B (`facebook/VGGT-1B`, non-commercial checkpoint) and Depth Anything 3
`DA3NESTED-GIANT-LARGE` (poses + metric depth). Inputs: 9 car photos, and 9 + the 3 context shots.
Scripts: `tests/t5/` (`run_vggt.py`, `run_da3.py` on the GPU; `analyze.py`, `ground_fit.py`,
`measured_wall.py` locally). Pose check: similarity-align recovered camera centres to the rig estimate.

**Gotcha:** 4 car photos are stored upside-down with EXIF "Rotate 180" (context shots "Rotate 90"); VGGT's
loader ignores EXIF. Raw input gave poses off by up to 2.6 m and a broken cloud. Fixed by baking orientation.

| Model / input | time (L40S) | pose error mean / max | notes |
|---|---|---|---|
| VGGT, 9 photos | 0.51 s | 0.50 / 1.94 m | rear camera lands mid-car (shares nothing) |
| VGGT, 12 photos | 0.74 s | 0.44 / 1.27 m | context shot placed at (−13.6, −0.9, 2.0) m vs hand estimate (−13.2, −0.8, 1.6) |
| DA3 nested, 9 | 2.35 s | 0.46 / 1.15 m | |
| DA3 nested, 12 | 1.40 s | **0.23 / 0.47 m** | yaw within ~15°, pitch within ~7° |

(Errors include my rig guesses being approximate — the side shots weren't all from one exact spot.)

**Ground-plane self-calibration** (per-camera depth, RANSAC ground plane → tilt, roll, height):
tilts agree with the horizon reading within ~3° on the standard shots; side photos had 4–10° roll
(handheld). Works when ≥40 % of the lower image is ground; the dash needs the hood masked.

**Adaptive bowl from measured depth** (`chase-fixed-vs-da3-wall.jpg`): per-10° nearest structure from the
DA3 cloud — ahead 12.6 m (house ≈ 13 m ✓), driver side 4.5–4.8 m (SUV ✓), rear ~9.5 m. The SUV now stands
up as a car side instead of smearing flat; far sectors stay reasonable. VGGT depth (518 px) gave 6–7 m
everywhere and pulled far things in.

**Depth mesh** (`tests/t5/depth_mesh.py`, viewer "DA3 mesh"; `da3-mesh-car-vs-context.jpg`): each photo's DA3
depth map as a textured grid mesh, cut where depth jumps >7 %. Best result so far: cars, garage, house and
trees stand up as solid photo-textured surfaces with no bowl ghosting. Holes remain where no photo saw
(under/behind the car, between views). Adding the hand-held context shots overlays their own surfaces
(the SUV from 2 m away) on top — fine for mapping, wrong for a live view.

**Textured mode** (`tests/t5/textured_export.py`, viewer "Textured (full-res)"; `vertex-vs-textured.jpg`):
the same meshes coloured per pixel from the full-res photos, blended across cameras by facing angle and
distance, with each camera's own DA3 depth map as an occlusion test (a camera can't paint a surface hidden
behind something nearer). Removes the grey/blurry look (earlier: vertex colours from DA3's 378 px copy, and
shown in the wrong colour space — fixed). Found: **DA3 centre-cropped every photo to 378×378** (it crops a
batch to a common size, and the portrait context shots forced a square). Fix: pad portrait shots to 4:3, run
at 756 px (L4, 6.8 s for 12 photos, 16.8 GB) → 98 % of each photo's width, 574×756 depth, pose error
0.22 / 0.34 m (was 0.23 / 0.47). Holes around the car mostly filled, the SUV becomes a solid car
(`cropped-vs-uncropped.jpg`). 1008 px ran out of memory on the L4 (24 GB).
Correction: at 756 px DA3 **stretches** each (padded) photo onto its 756×574 grid rather than cropping —
checked against its processed images (mean error 4.6/255 stretched vs 24 cropped). Re-mapped; edges and the
SUV's wheel line up better (`texture-crop-vs-stretch-mapping.jpg`, left old / right new).

**Holes → bowl backdrop** (`mesh-holes-bowl-backdrop.jpg`; columns: mesh only / + fixed-wall bowl / + measured-wall bowl):
the viewer draws the bowl first, clears depth, then the mesh, so the bowl only shows through the mesh's
holes (depth cuts, disocclusions, ground beside the car). With the DA3-measured wall it fills them without
smearing; the fixed 8 m wall smears the SUV. Still dark: only what no camera saw (sky/tree tops above the
phone's FOV, beyond the driveway). Now the default with a mesh on.

**Gaussian splats** (`tests/t5/train_splat.py`, gsplat 1.5.3 on the L4; init from DA3 points, DA3 depth as
a log-depth loss, L1 + SSIM, densification capped at 1.5M, SH degree 1; 7000 steps at 1512×1148 ≈ 8 min;
`splats-car-vs-all.jpg`: chase, low, a training view; top car cameras only, bottom + context shots).
- First three runs were broken by trainer bugs, not by splatting: a box-filter SSIM whose gradient pushed
  the fit *away* from the photo, one shared init size for every Gaussian (huge overlapping blobs), a clamp
  before the loss, and the crop-vs-stretch photo mapping. Symptom: rainbow speckle even on training views.
  A single-view L1-only fit (error 0.026) is the quick sanity check.
- Fixed: training views are photographic (mean L1 0.075 across views, right column).
- Novel views are not. From the chase camera (4.5 m up, 9 m back — far outside every photo position) the
  car-only splat is radial streaks plus a red smear (the car cameras' own paint, not masked); with the
  context shots the Mustang and house hold together but floaters remain. Sparse, inward-poor views can't
  constrain what the chase camera sees; the textured depth mesh degrades more gracefully there.

**Decisions:**
- **Render path = per-camera depth meshes, not a bowl.** Live: small metric depth model per camera on the
  Surface GPU → grid mesh → texture with the same frame (cheap: ~36k triangles/camera at 189²).
- Live rig: **fixed calibrated extrinsics** (measured once, refined by ground-plane fit) — don't solve poses
  per frame; low-overlap car cameras are exactly where learned pose estimation is weakest.
- Depth for the adaptive bowl: offline DA3 works; live needs a small per-camera metric depth model on the
  Surface (Depth-Anything-class small, ~25M) → a T12-style benchmark. One wall distance per direction is
  still a compromise (only the nearest object stands up).
- Data pipeline: always `exif_transpose` before any model.
- **Splats are not the chase-cam path from car cameras alone** — they fit what the cameras saw and streak
  everywhere else. Use for an offline route/garage memory built from more views (drive-by video), and
  refine their novel views with T9. Mask own-car paint before training.

## T4 — Bowl render from phone photos (2026-11-27)

**Inputs:** `photos/` — 13 Z Flip 7 shots, car on grass in the front yard (house/garage ahead, driveway
with SUV + Honda on the driver side, field behind). 0.5× lens, shape correction on → ideal pinhole,
f from EXIF 13 mm-equiv (≈106° horizontal). No tape measurements: positions from SN95 dimensions
(`tests/t4/rig.py`), tilts read off each photo's horizon (sides ~37–42° down, grille 27°, rear 37°).
Renderer: `tests/t4/bowl.py` (numpy ray-cast: flat ground → vertical wall, angle-weighted blend, red
paint masked as ego car, box placeholder car). Figures: `tests/t4/figures/`.

**Rigs compared:** `4cam` = grille, trunk, two mirror-standard shots (the planned layout);
`all` = + forward/back-angled mirror shots + dash (stands in for real fisheye width).

| View | 4cam coverage | all coverage |
|---|---|---|
| Chase (9.1 m back, 4.5 m up, 24° down) | 61 % | 89 % |
| Top-down | 65 % | 85 % |

**What works:** chase view is recognizable — house, fence, garage, driveway cars in the right places;
ground continuous across seams with all shots; ~1.5 s per 1280×720 frame in numpy (a GPU shader will be
milliseconds).

**What doesn't:**
- 106° phone lenses leave an X of blind gaps at the car's corners (`topdown-4cam-vs-all.jpg`). The real
  side cameras must be true fisheyes (≥170°) or two cameras per side.
- Tall objects inside the wall (the SUV ~3–4 m away) smear across ground and wall — inherent to a bowl.
- Hand-tuned per-azimuth wall distances made the SUV *worse* than a fixed 8 m wall
  (`chase-wall-fixed-vs-azimuth.jpg`): per-direction depth only helps when measured.
- From far behind (`context-real-vs-render.jpg`, matched to the real 15-ft photo, ~11 m back, 1.6 m up)
  the ground behind the car is seen only at grazing angles by the low rear camera → long streaks; the
  driver-side SUV becomes a huge mirrored smear. A chase view must stay close and high, or needs depth.
- Nothing above ~2 m is seen except via the dash camera (cameras all tilt down) → sky/upper wall empty.

**Decisions:**
- Live geometry pass: fixed wall (~8 m) by default; per-azimuth only from measured depth (T5).
- Chase camera framing: keep the area behind the car within ~6 m; a 25–35° down pitch hides the far
  ground streaks.
- Rear camera: mount higher (≥0.9 m) and less steep (~25°) to see more road behind; side cameras need
  fisheye width, which is the main coverage driver.
- Car: replace the box with a real SN95 mesh (or the Aero product shot as a sprite) — cosmetic.

## T0 — Surface GPU compute (2026-11-27)

**Setup:** Surface Pro 11, `qcom,x1p64100` → **Adreno X1-85** (not X1-45). Kernel 7.2.11-sp11, Mesa 26.3.1
Turnip (Vulkan 1.4.363, conformance 1.4.6.1). ncnn `e8a0089` built with Vulkan. On battery, room temp.
Scripts: `tests/t0/`, raw output: `tests/t0/raw/`.

**Vulkan features:** FP16 arithmetic + 8/16-bit storage ✅. Signed int8 dot product **not accelerated**
(unsigned/mixed are). No cooperative matrix. Subgroup 64–128.

**Small models (224², standard benchncnn, UI paused):** CPU (10 threads) wins most: e.g. ResNet-50
7.7 ms CPU vs 19.9 ms GPU, MobileNetV2 2.0 vs 4.1 ms. GPU has a ~3 ms floor per inference. GPU wins only on
heavier ones (MobileNetV2-YOLOv3 47.8 vs 10.1 ms, YOLOv4-tiny 43.6 vs 22.3 ms).
vision_transformer and FastestDet report impossible GPU times (0.25 / 0.02 ms) → those graphs don't run on
the GPU path; avoid transformer layers for now.

**Refiner-sized inputs (UI paused):**

| Model @ size | CPU 10 thr | GPU |
|---|---|---|
| ResNet-18 @ 512×288 | 6.8 ms | 17.0 ms |
| ResNet-50 @ 512×288 | 18.3 ms | 25.7 ms |
| MobileNetV2 @ 512×288 | 4.2 ms | 4.1 ms |
| EfficientNet-B0 @ 512×288 | 4.8 ms | 6.0 ms |
| YOLOv4-tiny @ 512×288 | 46.8 ms | **12.6 ms** |
| ResNet-50 @ 1024×576 | 84.3 ms | **29.8 ms** |

ResNet-50 GPU time barely grows from 512×288 to 1024×576 (+16% for 4× pixels): the GPU is
dispatch/latency-bound at small sizes and has real headroom; the CPU scales linearly.

**Sustained (ResNet-50 @ 1024×576 on GPU, 10 min, UI running):** 30.0 → 30.2 ms, no throttling.
GPU max 38.7 °C, CPU max 44.1 °C, battery 79 → 75 %.

**Verdict:** pass. The report's worry ("Adreno paths slower than CPU") is true only for small inputs.
- The refiner should be a **convolutional FP16 network on the GPU** at ≥512×288; skip int8 and transformers.
- The CPU is strong too (Oryon); it stays free for video decode and geometry.
- A ResNet-50-class network at 1024×576 runs at ~33 fps; a distilled 20–60M-parameter student at
  512×288 should fit 15–30 fps (to confirm in T12).

**Open:** test in a hot car (cabin heat, sun on the Surface).

# Independent review of the long-haul training plan (2026-11-29, evening)

Reviewer: Claude (independent pass over code, data and logs). Read-only. Nothing was started or stopped and no repo
file was changed apart from this report. All four boxes were reachable over SSH and idle at 00:18 UTC (19:18 local).
Small checks were run on the trainer (CPU only) and on <worker1-ip> (one DA3 forward pass, about 3 min of GPU).
The scripts used are reproduced in §7.

## TL;DR: the three things that matter tonight

1. **The training targets are not aligned with the inputs, and that is the main reason for the plateau and the
   softness.** On static, textured, non-hole pixels, the A render and the real target photo disagree by a median of
   **~25 px** (DIS optical flow; method checked: 0.3 px on a zero-shift control, 6.0 px on a known 6 px shift). A
   more conservative tile phase-correlation gives a **7 px median and 19 px at p90**. A controlled re-render of one
   source frame shows this is **not a pose bug**: rendering back into the source cameras gives 0.1–0.6 px. It is
   parallax times DA3 depth error. Misalignment grows with displacement: 2 m → 5–14 px, 4 m → 8–23 px,
   12 m → 10–95 px per camera. With 4–12 m pairs, no model can get covered pixels "right". L2/LPIPS then reward
   blurring and re-painting the camera pixels, which runs against the "stay faithful" requirement.
2. **We are not running Fixer's recipe.** Run 2/3's "Fixer's own loss" (LPIPS×5, Gram, CLIP-GAN, LR 2e-6) is the
   pix2pix-turbo **default argparse** in `Fixer/src/utils/training_utils.py`. Fixer's README "best practice" is
   different: **LR 2e-5, L2 1.0 + LPIPS 0.3, GAN 0, Gram 0, 576×1024 full frames, 8 GPUs × batch 1, 10k steps,
   timestep 250, full DiT and the VAE trained (no `--freeze_vae`)** (`~/Fixer/README.md` lines 116–129).
   Run 3's LR is 10× lower and its effective batch 4× smaller. It adds two losses the authors switched off and
   trains on 512² crops.
3. **The validation number cannot show progress.** `evaluate()` uses `val[:24]` of a sorted list
   (`train_fixer.py:74`), so all 24 pairs come from **one source frame (index 020) of one drive (00a6ffc1)**, out of
   308 val pairs. The "flat after step 500" curve is ±0.01 noise on one scene.

Recommended tonight: run an A/B on the two L40S boxes. Both arms use Fixer's real recipe (adapted) with a proper
evaluation. Arm A trains on the current targets; arm B trains on **flow-aligned targets**. Generate CARLA and more AV2
data on the L4s. Don't start run 5 (temporal) until a single-frame recipe is clearly improving on CARLA ground truth.

---

## 1. Verdicts on the ten questions

### Q1. Why every run plateaus by ~500 steps: **largely explained (confirmed causes, ranked)**

| Candidate | Verdict | Evidence |
|---|---|---|
| Val metric insensitive | **Confirmed** | 24 val pairs = 1 source frame × 4 target times × 7 cams (`ls 00a6ffc1*_in.png \| head -24` → `020_000`, `020_005`, `020_030`, `020_039`). Run 3's val L2 wanders 0.124–0.131 after step 500 with no trend, and train loss is logged on single batches (0.08–0.23). |
| Task / target noise (misalignment) | **Confirmed, main cause** | Median 25 px flow between input and target on static valid pixels (248 random pairs); 93 % of textured static pixels off by >4 px. Not a bug: zero-motion re-render matches to 0.1–0.6 px (§7.3). After the first ~500 steps the model has learned "black → plausible average". The rest of the loss is mostly an irreducible floor. |
| Exposure differences | **Confirmed, secondary** | Median gt/input brightness ratio on covered valid pixels is 1.00, but p5–p95 is 0.76–1.32, and **25 % of pairs differ by >15 %** (the textures come from other cameras with their own auto-exposure). The model is asked to guess a gain it can't observe. |
| LR too low | **Likely** | 2e-6 vs the authors' 2e-5. Run 1 used 1e-5 and moved fast but blurred, and its targets were just as misaligned. That blur is better explained by the targets than by the LR. |
| Batch 2 too small | Contributes | Authors use effective batch 8. Use gradient accumulation (§3). |
| GAN / Gram dominating | **Unclear, but drop them for the diagnosis** | The authors switched both off for Fixer. Gram on 512² crops with large hole areas is a plausible source of the periodic texture in big fills (see Q3). |
| Data too homogeneous | **Partly confirmed** | 59 drives × **6 source frames** = **354 distinct scenes**. Each source frame is reused for 28 pairs. 4,775 steps × batch 2 ≈ 1.1 epochs, so it isn't overfitting yet, but scene diversity is low. Generation cost is per source frame, so more sources per drive is cheap diversity. |
| Street-level targets vs chase view | Real, but not the plateau cause | It matters for transfer, which is why CARLA chase-pose evaluation matters (Q6). |

**Cheap ways to tell (≤1 h total, all on the trainer):**
1. *Floor check.* On 300 val pairs, compute the identity baseline (input vs target on covered valid pixels) and
   compare with run 3's covered-pixel error. If run 3 isn't better than identity on covered pixels, it isn't learning
   anything there; the remaining loss is misalignment plus exposure.
2. *Train vs val.* Evaluate ft3 on 300 train pairs and 300 val pairs. If both sit at the same level, the problem is a
   floor or the optimisation, not overfitting.
3. *Aligned-target probe.* Run 30 min on flow-aligned targets (§3, arm B). If loss keeps falling past step 500 where
   arm A stalls, misalignment was the floor. This is the A/B planned for tonight; it doubles as the experiment.

### Q2. Full-DiT vs LoRA: **refuted as a concern. Full DiT is what the Fixer authors do.**
- Fixer's wrapper only supports full training: `set_train()` raises `'!! train partial Unet not implemented'` when
  `train_full_unet` is False (`pix2pix_turbo_nocond_cosmos_base_faster_tokenizer.py`, `set_train`). The
  `lora_rank_*` args in `training_utils.py` are vestigial pix2pix-turbo leftovers that nothing reads.
- The official command uses `--train_full_unet` and does **not** freeze the VAE, so the whole VAE except `time_conv`
  is optimised.
- Difix3D+ (arXiv 2503.01774) is different: SD-Turbo, **frozen VAE encoder + LoRA-tuned decoder**, τ = 200,
  loss = L2 + LPIPS + 0.5·Gram, **no GAN**. Data: about 80k pairs / 112 DL3DV scenes plus about 100k automotive pairs
  / 40 scenes. The pairs come from sparse/cycle reconstruction, with cycle renders shifted **1–6 m**. (The section
  4.1 quotes were read directly; pair counts come from a summary of the rest of the paper, so verify them. LR, batch
  and steps are not in the readable text.)
- Takeaway: full-DiT fine-tuning is fine. What differs from the authors is LR, batch, resolution, losses and the
  frozen decoder, not LoRA vs full.

### Q3. Grid artifact: **partly verified (`vae_skip_connection` is not an option); cause unverified**
- `vae_skip_connection` **cannot just be switched on**. The pretrained checkpoint has **0 `skip_conv*` keys** in
  `state_dict_vae` (202 keys, none named skip), and the installed tokenizer defines no `skip_conv` layers. Enabling it
  means adding zero-initialised 1×1 convs and training them. That's a project, not a flag.
- In the run-3 snapshot (`ft3/snap_04500.jpg`) the grid is strongest **inside large former holes** (sky, walls).
  Camera pixels show little of it. That points at what the DiT does with large constant (black) latents at σ = 0.25,
  plus the texture-matching losses (Gram/GAN) pushing high-frequency texture into regions with no information. JPEG
  is ruled out: training targets are PNG. Measuring the period with an FFT on the JPEG snapshot was inconclusive,
  so the "DiT patch" hypothesis (patch_spatial = 2 × tokenizer stride) is **not verified**.
- The official training trains the VAE decoder. We freeze it, so the DiT can't correct decoder artifacts.
- Cheapest tests, in order:
  - (a) Gram = 0 and GAN = 0 (arms A/B below already do this).
  - (b) Train the VAE **decoder** (freeze the encoder, like Difix).
  - (c) An inference-only test on ft3 (10 min): inside holes, replace the latent of black pixels with σ-level
    Gaussian noise, or prefill holes with a blurred nearest-colour fill instead of black. That gives the DiT the input
    statistics it was built for. If the grid disappears, it's an input-statistics problem.

### Q4. Training/inference mismatch: **confirmed, moderate**
- Training uses 512² crops of 960×720 frames. Inference (`temporal_infer.py:run`) runs at **native 1280×720**, not
  1024 px as the briefing says. Fixer was trained at 576×1024. Positional encoding is RoPE-style
  (`dit.pos_embedder.*`), so 720×1280 works, but the 512² crops cut away the global context (horizon, sky extent) the
  model sees at inference.
- **Fix:** train on full frames (960×720 / 720×960 are both multiples of 16) at batch 1 with gradient accumulation.
  This is also what the authors do.
- Timestep 250 is the same in training and inference, so that part is fine.
- Portrait 720×960 frames don't occur at inference. Keep them for diversity, but weight them lower or rotate them.

### Q5. Is the AV2 pair recipe sound? **No, not in its current form (four concrete problems)**
Inspected: 5 random pairs plus the 4 worst by error (montages: input | target | masks | input edges on target), plus
statistics over 400 pairs.
1. **Misalignment.** See the TL;DR. Per-camera flow vs displacement on one drive (`16af3863`, source 100):

   | displacement | median flow per camera (px, 960 px wide), front_c / front_l / front_r / side_l / side_r / rear_l / rear_r |
   |---|---|
   | 0 m (same instant) | 0.4 0.2 0.1 0.1 0.1 7.5* 0.6 |
   | 2.2 m | 8.7 5.4 10.8 12.5 13.9 30.9 13.4 |
   | 3.8 m | 15.6 7.8 21.3 21.3 23.2 26.7 23.2 |
   | 8.2 m | 8.7 13.1 28.1 20.0 64.6 22.1 10.3 |
   | 12.0 m | 10.5 15.5 32.4 15.3 94.8 18.7 26.8 |

   \*rear_left at 0 m is the cross-camera blend: another camera's mesh wins the 5 % z-test and its texture is
   blended in. That matches the 24 cm cross-camera disagreement in RESULTS.md.

   DA3 depth error against lidar after per-camera scaling has a 1–3 % median and **10–22 % at p90**. For side cameras,
   which see near objects with motion across the view, a 3 % error at 5 m over a 2 m baseline is already about 10 px.
   **4–12 m is too far for pixel-aligned supervision.** Difix's cycle shifts are 1–6 m, and their renders come from
   per-scene optimised reconstructions with much better geometry than one-frame DA3.
2. **Exposure.** 25 % of pairs are off by >15 % in brightness (see Q1). Fix: in the loader, apply a per-channel gain
   to the **target** so its median on covered valid pixels matches the input's, clamped to [0.7, 1.4]. The model must
   never learn to re-expose camera pixels.
3. **Long time gaps.** Target times are chosen by distance only. When the car is stopped, the gap reaches 15 s
   (p90 5 s, 21 % of pairs > 3 s): `14bf638b_020_251` has a gap of 11.5 s. Shadows, unannotated movers and signals
   change. Cap the gap at about 2 s.
4. **Moving-object mask can under-cover near objects** (code-level, impact unmeasured). `poly_mask` drops cuboid
   corners with z < 0.5 and takes the hull of the remaining points (`av2_pairs.py:55–60`). A box that straddles the
   camera plane gets a hull that is too small; it should be clipped against the near plane. One suspicious pair,
   `06e5ac08_243_167_ring_rear_right`, has half the frame as an unmasked vehicle smear.
- **What is fine:**
  - Own-car mask (SegFormer intersection over 8 frames, dilated) covers the hood and trunk in every inspected pair.
  - Moving objects are masked at both positions.
  - Undistortion and padding are correct (the zero-motion re-render is sub-pixel).
  - Hole fraction: median 15 %, p90 36 % (the briefing's "29 % typical" overstates it). Invalid fraction: median
    12 %, p99 69 %.
- **Displacement range for a chase task:** the chase view is about 10 m from the cameras, so the large holes and
  smears it produces only come with large displacements. Keep large displacements **for holes**, but supervise
  **covered** pixels against an aligned target. See arm B: align the target to the input with dense flow, so the
  covered region teaches clean-up without re-painting, and the holes still get real-photo content.

### Q6. CARLA pairs: **geometry verified correct; mixing advice below**
- Sign conventions, checked by hand against CARLA's `Transform.get_matrix`:
  - Rig y and yaw are negated (y left → right, yaw left → right).
  - `rot()` columns are (fwd, right, up) in UE axes.
  - In `to_ypr`, roll = −atan2(up·right₀, up·up₀) and `ROLL_SIGN = −1`. Together they reproduce CARLA's roll exactly
    (up·right₀ = sin r, up·up₀ = cos r for CARLA's matrix).
  - The face lookup `d @ Rf` projects onto face axes correctly; pixel centres use −0.5.
  - The equidistant model r = f·θ, f = 640/(95°) = 386 px; vertical coverage at 960 px is ±71°.
  - `carla_bench.basis` (fwd, right = (sin y, −cos y, 0), down = f×r) and the virtual-view yaw rotation are consistent
    with the rig.
  - The chase camera's `fov` is horizontal (correctly converted from 70° vertical).
- Visual check: front and left fisheyes at frame 80 show **no stitching seams**. The A render vs the GT chase overlay
  agrees on road markings to within a few px near the car. Ground-plane scales 0.96–1.09.
- 14.7 dB on covered pixels is low because of smeared buildings and the smeared neighbouring car, not because of a
  frame error. 16 of 150 frames were skipped (DA3 exceptions), so only 134 were scored.
- **Same alignment problem as AV2:** the A render (DA3 depth) at the chase pose vs the GT chase frame is misaligned
  wherever depth is wrong. Use the same flow-aligned targets for covered pixels. **CARLA can do better:** add a
  `sensor.camera.depth` to each cube face. Then (a) an A render built with GT depth gives perfectly aligned, smear-free
  pairs (a clean "fill only" signal), and (b) DA3 depth error can be measured directly.
- **Game look:** a real risk if CARLA dominates. CARLA Town10 is fairly realistic, but uniform materials and lighting
  are learnable. Recommendation: **≤25 % CARLA by sample**, never as the sole fill signal. Measure transfer both ways:
  keep a CARLA town held out (e.g. Town10 as exam, Town01–05 for training) and keep the AV2 val drives as the realism
  check. If AV2 val hole-LPIPS gets worse when CARLA is added, cut the share.
- **Own car in CARLA GT:** the GT chase frame contains our own Mustang. `carla_bench.py` masks it with a projected-
  bbox hull; reuse that mask (dilated) as `valid = 0` for training.

### Q7. Temporal design: **pre-fill ("train as you infer") first; concat latents second; skip a reference branch**
- With a one-step pretrained DiT that maps image → image, **pre-filled input** needs zero architecture change and is
  exactly what inference already does. Train on pairs whose input holes are pre-filled with the *warped previous
  model output*, or, cheaper and nearly equivalent, the *warped previous GT* plus noise or blur to simulate model
  imperfection. Supervise against the current target. This teaches "keep carried content unless it's wrong".
- Concatenated latent channels change the patch-embed input width. That means re-initialising the first layer
  (zero-init the new channels). It works in principle but costs pretrained behaviour and needs far more data.
- A reference branch (Difix-style reference mixing) is the right tool for *multi-view* reference photos (the real
  camera images), not for temporal carry. Do that later.
- **Data:** AV2 sequences at 10 Hz from the same log are enough for pre-fill training (no new rendering beyond
  consecutive frames). CARLA drives give exact GT temporal behaviour.
- **Ordering:** don't start this until a single-frame model beats zero-shot on CARLA GT (§4). A temporal model on top
  of a soft single-frame model only stabilises the softness.

### Q8. Flicker metric: **confirmed flawed in two ways**
1. **Partly circular in temporal mode.** In `temporal_infer.py` the input holes *are* the warped previous output (the
   carried region `m`), and the score is |model output − that same warped image| over `hole & wval`. A model that
   copies its input scores ~0 even if the carried content is smeared or drifting. So 9–10 vs 12–14 partly measures
   "the model leaves its input alone". It excludes newly revealed pixels (where popping is worst) and all camera
   pixels.
2. **Warp error counts as flicker in independent mode.** Depth in holes is nearest-neighbour filled, with 300 m for
   sky, so warp error lands in the score. The two modes don't see the same error, which makes the comparison unfair.

**Better metric (use CARLA GT):** warp out[t−1] → t with **GT chase depth** and the exact poses. Score
|out_t − W(out_{t−1})| only on pixels where the GT itself is consistent under the same warp,
|gt_t − W(gt_{t−1})| < 10/255 (static, unoccluded). Report it separately for holes, newly revealed pixels and camera
pixels. Also report a temporal *fidelity* number: |(out_t − W out_{t−1}) − (gt_t − W gt_{t−1})|. For AV2 (no GT
chase), use RAFT flow with forward-backward occlusion masks on the output video as a secondary metric.

### Q9. Better uses of the GPU hours
- **Yes: fix the data and the recipe before scaling data.** 300 more drives of misaligned pairs would only make the
  floor more precise.
- **Depth distillation:** it is the live-latency blocker, but it doesn't make tonight's results better or worse.
  Leaving it for later is reasonable. *However*, better depth also shrinks misalignment, which helps training.
  Cheapest version: generate data with DA3 at a higher `process_res` (756 → 1008), or use lidar-densified depth for
  the **target-alignment flow prior** only.
- **Multi-GPU:** two L40S in different instances, with no NVLink and no shared filesystem. DDP across them isn't
  worth it. Use them as **two independent arms** (the A/B), which is more informative.
- **Gradient accumulation:** yes, to an effective batch of 4–8 (see §3).
- **Different base model:** not tonight. Fixer at 70 ms is the only fill model in live range. Recipe problems are the
  first suspect.

### Q10. Bugs found: see §2.

---

## 2. Bugs, ranked by impact

1. **Validation set is effectively one scene** (`train_fixer.py:74`, `val[:k]` on a sorted list). *High.* Every past
   "plateau" conclusion rests on it. Fix: pick a fixed random 300 across **all** val logs and source frames (seeded),
   and report hole and covered-pixel metrics separately.
2. **Supervision misaligned by ~7–25 px on covered pixels** (recipe, not code; §1 Q5). *High.* It trains the model
   to blur and re-paint camera pixels.
3. **Recipe isn't Fixer's** (LR 10× low, effective batch 4× small, extra Gram/GAN, 512² crops, decoder frozen). *High.*
4. **Front-camera lidar scale is biased by lidar points that project into the padded canvas** (`av2_geom.lidar_scale`
   doesn't mask with `fr[c]["valid"]`). Measured on `16af3863` source 100: ring_front_center had 3,843 of 15,331
   lidar points in the padding, giving a scale of 5.114 vs 4.867 real-only (**+5.1 %**). Its DA3 relative error was
   8.4 % median vs 1–3 % for the other cameras. The other cameras have ≤315 padding points and <0.1 % bias. *Medium.*
   It affects every AV2 pair and clip (the front camera matters most for a forward chase view). Fix: one line, add
   `& (cv2.resize(fr[c]["valid"], (w, h), interpolation=cv2.INTER_NEAREST)[uv[:,1].astype(int), uv[:,0].astype(int)] > 0)`
   to `inb`'s use.
5. **Exposure mismatch between input and target** (25 % of pairs >15 %). *Medium.* Fix in the loader (Q5.2).
6. **Flicker metric partly circular / warp error counted as flicker** (Q8). *Medium:* it decides between models.
7. **Unbounded time gap between source and target** (up to 15 s). *Low–medium.* Cap at 2 s.
8. **`poly_mask` near-plane handling** under-masks movers that straddle the camera plane. *Low–medium,* not measured.
9. Train-loss logging is a single batch every 50 steps. *Low.* Log a running mean over 50 steps.
10. `fwd[:: max(1, len(fwd)//2)][:2]` picks the nearest-in-range plus the middle of the range, so pairs cluster at
    4–8 m. *Low,* and moot once displacement is reconsidered.

Not bugs (checked): no pose/time error (0-motion re-render is sub-pixel); the tokenizer patch is applied (no
`no_grad` on encode/decode in `~/fixerenv`); `params` excludes the frozen VAE; GAN real and fake share the same mask;
CARLA frame conventions are correct; `carla_bench` scale fallback is sane.

---

## 3. Schedule for tonight and overnight (all `nohup` on the boxes, no laptop)

Clock: the boxes run on UTC; 00:30 UTC ≈ 19:30 local. Disk: trainer 145 GB free, W1 142 GB, **CARLA box only 20 GB
free** (clean `~/rv` there first or keep 1–2 recordings), W3 143 GB.

### Code changes needed first (~45 min, one person; nothing here has been done)
`train_fixer.py`:
- `--full_frame` (no crop, batch 1, keep flips)
- `--accum N` (accumulate N micro-batches per optimizer step; divide the loss by N)
- `--warmup 250` (linear LR warmup)
- `--train_decoder` (unfreeze `net.vae.decoder` only, a separate AdamW param group with the same LR)
- `--target_suffix _gt|_gta` (which target file to load)
- exposure gain matching in `load()` (Q5.2)
- fixed 300-pair val across all val logs, seeded
- train-set eval on 200 pairs
- covered-pixel and hole metrics reported separately, plus the identity baseline at step 0
- checkpoint every 1,000 optimizer steps as `ckpt_XXXXX.pkl` (DiT and decoder only, ~2.7 GB each; keep all, there is
  space)
- running-mean training log

`lidar_scale` valid-mask fix (§2.4) in `av2_geom.py` before generating any new AV2 data.

New `align_targets.py` (CPU): for each pair, compute DIS flow (preset MEDIUM, histogram-equalised grey) from target
to input, then warp the target into the input's geometry with `cv2.remap`. In covered pixels keep the warped target
where forward-backward consistency is < 2 px; elsewhere use the raw target. Write `_gta.png` and a per-pair residual
score. Then drop the worst 10 % of pairs by residual. 8 vCPU, about 0.3 s per pair → ~6 min for 8.7k pairs with 8
processes. **Verify it before training:** residual flow on 100 pairs should fall from ~25 px to < 3 px, and look at
20 `_gta` images for tearing.

New `score_carla.py`:
- Run any checkpoint on `~/rv/carla/bench1/*_in.png` (134 frames, already rendered; no DA3 needed), with the car
  mask from `car.png`.
- Report PSNR and LPIPS on covered pixels and on hole pixels separately against `_gt.jpg`.
- Report covered-pixel PSNR of the **identity** (A itself, 14.7 dB) as the fidelity reference: a good model should
  *raise* covered PSNR, not lower it.
- Report the GT-gated temporal metric (Q8) on the consecutive frames (stride 2, so use pairs t, t+2).

### Box plan

| Box | 19:30–21:00 | 21:00–24:00 | 00:00–08:00 (unattended) |
|---|---|---|---|
| **T** 34.203 L40S | Diagnostics (Q1 tests 1–2) on ft3 and zero-shot with the new evaluator; Q3(c) inference-only grid test | **Arm A** starts | Arm A continues to 8,000 optimizer steps or 08:00 |
| **W1** 98.93 L40S | `align_targets.py` on a copy of `data3/pairs` (copy over the AWS private network, not via the Mac: `rsync` from T to W1), then verify | **Arm B** starts | Arm B continues |
| **W2** 35.173 L4 + CARLA | Free disk space; add depth sensors to cube faces (Q6); record Town01, 02, 03, 05 × 2 seeds, 300 frames each | `carla_bench.py` renders of the new recordings (stride 2), keeping GT depth for aligned targets | continue: Town04/07 + weather variants (ClearNoon, WetCloudySunset, HardRainNoon) |
| **W3** 32.197 L4 | Patched `av2_pairs.py` (lidar fix, time-gap cap 2 s, **20 source frames × 2 targets per drive**, displacement 2–10 m) on drives 60–120 | continue | continue: drives 120–250. At ~3.5 min / 6 sources, 20 sources ≈ 10 min/drive → ~45 drives overnight |

Arms A and B (identical except for the target):

| setting | value | why |
|---|---|---|
| init | `pretrained_fixer.pkl` (not ft3) | clean comparison; ft3 was trained on noisy targets |
| trainable | full DiT + **VAE decoder**, encoder frozen | official trains the VAE; Difix freezes the encoder; tests the grid hypothesis |
| LR | **2e-5**, 250-step linear warmup, constant, AdamW wd 1e-2, grad clip 1.0 | Fixer README |
| batch | 1 full frame, **accum 4** (effective 4) | one GPU; authors use 8; ~2.8 s per optimizer step → ~9–10k steps in 8 h |
| resolution | full 960×720 / 720×960, flips | matches inference (no crop) |
| loss | masked L2 (holes ×2) 1.0 + masked LPIPS **1.0** + **GAN 0.1 from step 1,000** (masked, as now), **Gram 0** | the README's LPIPS 0.3 / GAN 0 suits artifact repair. Our large holes need some adversarial push or they go grey (run 1). Keep it small and late so it can't dominate |
| target | A: `_gt` (exposure-matched); B: `_gta` (aligned + exposure-matched) | the A/B |
| data | `data3/pairs` (8,707), same val logs as run 3 | the only test is the target |
| timestep | 250 | as at inference |
| eval | every 1,000 steps: val-300 (hole/covered L2 + LPIPS), train-200, `score_carla.py`, flicker on `v2clip1` (both modes), snapshot | |
| checkpoints | every 1,000 steps, keep all | pick the best checkpoint in the morning, not the last |

**Memory/speed smoke test before leaving it unattended:** run 20 steps with `--full_frame --accum 4 --train_decoder`
and check `nvidia-smi` stays under 44 GB. If not, drop `--train_decoder` for arm A only and note it; the decoder is
a secondary question.

**Built-in stop rules** (put in the script so nobody has to watch):
- Abort the run if covered-pixel PSNR on CARLA falls **>1 dB below identity** at two consecutive evals: the model is
  damaging camera pixels.
- Halve the LR if val-300 hole-LPIPS hasn't improved by ≥1 % over the best in 3 consecutive evals; stop after the
  second halving.
- Write `DONE` and the eval table to `~/rv/armX/summary.txt`.

**CARLA and the extra AV2 data are not mixed in tonight.** They become the run-5 data tomorrow, after the A/B says
which target to use. Mixing them tonight would confound the A/B.

---

## 4. What success looks like by morning, and what would make me abandon the approach

Success (any one makes the morning productive):
- **Arm B beats arm A** on val-300 hole LPIPS and CARLA hole LPIPS, with covered-pixel CARLA PSNR ≥ identity. Its
  loss keeps falling past step 1,000 where A flattens. That confirms misalignment as the floor and fixes the training
  target for everything after.
- Either arm shows **no grid** in large filled regions at 1280×720 inference: the decoder training / no-Gram
  hypothesis is confirmed.
- Both arms beat zero-shot Fixer and ft3 on CARLA hole LPIPS. That is the first evidence the fine-tune transfers to
  the actual chase-view task.
- CARLA: ≥8 recordings with face-depth sensors, rendered. AV2: ~45 new drives with 20 source frames each.

Abandon or rethink signals:
- **Neither arm beats ft3 or zero-shot on CARLA holes after 8k steps.** Then the single-step Fixer can't learn
  plausible large-hole fills from this signal. Move holes to a different stage: a multi-step teacher (GEN3C/SEVA) to
  produce targets, distilled later, or cover holes with cameras and geometry instead.
- **Covered-pixel PSNR drops below identity in both arms:** the model can't help re-painting real pixels. Then
  composite: keep A's camera pixels, take the model output only in holes and smears (a smear mask from the
  resolution-ratio pass), with a feathered seam.
- **Arm B's aligned targets show tearing** that the model copies. Then fall back to smaller displacements (1–4 m) for
  covered-pixel supervision, plus GT-depth CARLA pairs for large-hole supervision.

---

## 5. What I could not verify

- The grid artifact's period and cause (JPEG snapshot FFT was inconclusive; no inference runs were done).
- Whether ft3 is better than identity on covered pixels (needs the new evaluator; it's the first diagnostic tonight).
- The `poly_mask` near-plane effect on real pairs (code reasoning only; one suspicious pair).
- Memory fit for full-frame batch 1 with a trainable decoder on 48 GB (smoke test in §3).
- Difix3D+ data counts (from a summary of the paper; the losses, τ and trainable parts were read directly).
- Whether DIS-aligned targets are clean enough (the verification step in §3 is mandatory).
- AV2 misalignment was measured on 248 random pairs and one drive's controlled sweep; other drives could differ.

## 6. Smaller suggestions
- Take hole-pixel LPIPS on crops centred on holes. Whole-image LPIPS is dominated by covered pixels.
- Snapshots should include 2 CARLA bench frames next to the GT.
- Record the git commit hash and all args in each run's `log.txt`.
- `av2_clip.py` and `temporal_infer.py` hard-code 1280×720 and 70° vertical FOV in two places; read them from one
  config.
- Prefill holes with a blurred nearest-colour fill instead of black at both training and inference. It is cheap and
  may remove the "constant latent" failure (Q3c).

## 7. Checks run (for reproducibility)
- **7.1 Pair statistics:** 400 random pairs. Hole fraction, invalid fraction, gt/input brightness ratio on covered
  valid pixels, global phase correlation. Ran on the trainer with `~/fixerenv/bin/python`.
- **7.2 Flow misalignment:** 248 pairs, DIS MEDIUM on histogram-equalised grey, textured (|Laplacian| > 20), covered
  and valid pixels, holes dilated by 15 px. Calibration on 60 pairs: blurred target vs target 0.3 px; 6 px roll
  6.0 px; input vs target 24.8 px (IQR 17.9–33.3). Tile phase correlation on confident 120 px tiles: per-pair median
  shift 4.5 / 7.0 / 12.9 / 18.9 px at p25/50/75/90.
- **7.3 Geometry self-check** on 98.93 (`train/16af3863-0d31-3cd1-8fa2-58053ffb953a`, source index 100): DA3 →
  lidar scale with and without padding points → `Renderer` → render into every ring camera at 0, 2.2, 3.8, 8.2 and
  12.0 m → DIS median flow against the undistorted photo.
- **7.4 Fixer source:** `~/Fixer/README.md`, `src/train_pix2pix_turbo_nocond_cosmos_base_faster_tokenizer.py`,
  `src/utils/training_utils.py`, `src/pix2pix_turbo_nocond_cosmos_base_faster_tokenizer.py`; checkpoint key listing
  of `/work/models/pretrained/pretrained_fixer.pkl`.
- **7.5 CARLA:** `run1/front|left/0080.jpg` inspected for seams; `bench1/0040` A render vs GT overlay and abs-diff;
  `bench.json` (134 frames, 14.69 dB, 94.3 % coverage).

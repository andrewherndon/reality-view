# Briefing for an independent reviewer: verify the long-haul training plan

You are reviewing an ongoing research project before a long (~5 h this evening + ~8 h overnight) GPU training
session. Your job is to **independently verify** the plan, the reasoning behind it, the training data and code, and
to say plainly where it is wrong or could be done better. Be skeptical; the previous reviewer found real bugs.
Do not trust the summary below — check it against the code, the data and (where useful) primary sources online.

## Ground rules
- **Read-only.** Do not start, stop or modify training/data jobs, instances, or repo files, except your report.
- You may SSH into the boxes to read logs, list files, look at images, and run small read-only checks
  (e.g. load one pair, count files, print a config). Do not use the GPUs for long jobs.
- If SSH fails, review from the repo (code, `RESULTS.md`, figures) and say what you couldn't verify.
- Deliverable: write **`research/TRAINING_PLAN_REVIEW.md`** in the repo (see "What to deliver").

## The project in one paragraph
"Reality View" for a 1995 Ford Mustang convertible: a live third-person chase-camera view (virtual camera 9.1 m behind,
4.5 m above the car, pitched down ~23°, 70° vertical FOV, 1280×720), built from 4 car-mounted 190° fisheye cameras
(grille, trunk lip, under each mirror). Requirements: stay faithful to what the cameras see (no invented houses);
reasonable latency with a path to live (cloud GPU over cellular is acceptable, ~250–450 ms end to end); new, never-seen
places must look good (no reliance on having driven there before). Hardware isn't installed yet; the owner can't
collect data. Licensing is not a concern (personal project). AWS cost is not a concern (~$10k credits).

## Where things are
- Repo (on the Mac): `/Users/andrewherndon/dev/projects/headunit/reality-view`, branch `pipeline-layered`.
  - `RESULTS.md` — running lab notebook (newest sections near the top of each block). Read the sections
    "Review fixes", "Distillation run 2/3", "Flicker fix", "Car cameras only", "C — GEN3C", "S — screen-space".
  - `tests/distill/` — the training pipeline: `av2_geom.py` (corrected AV2 geometry + renderer), `av2_pairs.py`
    (training-pair generator), `av2_clip.py` (chase-view video clips), `train_fixer.py` (fine-tune loop),
    `temporal_infer.py` (carry-forward inference + flicker metric), `run3_remote.sh`, `README.md`, `figures/`.
  - `tests/carla/` — `carla_rig.py` (simulated Mustang + the 4-fisheye rig + ground-truth chase camera),
    `carla_bench.py` (pipeline A on the fisheyes, scored vs ground truth), `record.sh`.
  - `tests/t4/viewer/index.html` — the 3D/2D viewer (Compare tab, Video tab), `build_video.py`.
  - `tests/fixer/README.md`, `tests/fixer/setup_fixer_env.sh` — how NVIDIA Fixer was installed without NGC.
- AWS, us-east-1, SSH: `ssh -i ~/.ssh/reality-view.pem ubuntu@<ip>` (PyTorch DLAMI, python at `/opt/pytorch/bin`):
  | IP | GPU | Role | Notable paths |
  |---|---|---|---|
  | <trainer-ip> | L40S 48 GB (g6e.2xlarge) | trainer | `~/Fixer` (+ `~/fixerenv` venv, patched), `~/rv/train_fixer.py`, `~/rv/data3/pairs` (8,707 v2 pairs), `~/rv/ft2`, `~/rv/ft3` (checkpoints, logs, `snap_*.jpg`), `~/rv/clips/v2clip{1,2,3}`, `~/GEN3C` (+ conda env `cosmos-predict1`) |
  | <worker1-ip> | L40S 48 GB | data worker + CARLA bench | `~/rv/distill` (generators), `~/rv/carla/run1` (CARLA recording), `~/rv/carla/bench1` (A renders + `bench.json`) |
  | <worker2-ip> | L4 24 GB (g6.2xlarge) | data worker + CARLA server | `~/carla` (CARLA 0.9.15, `record.sh`), `~/rv/distill`, conda env `carla` |
  | <worker3-ip> | L4 24 GB | data worker + KITTI-360 | `~/rv/distill`, `~/kitti/data_2d_raw` (300 frames, drive 0007, fisheyes 02/03 + perspective 00) |
- Quotas: G/VT on-demand 32 vCPU (fully used by the 4 boxes above); P instances (A100/H100) quota **0**.
  g6e.4xlarge had no capacity in any us-east-1 AZ; L4/L40S capacity is intermittent.

## The current pipeline (what produces the videos)
1. AV2 (Argoverse 2 sensor dataset, public S3) drive log → 7 ring cameras per frame.
2. Undistort (k1..k3), pad all images to a common 2048² canvas (DA3 otherwise centre-crops mixed portrait/landscape
   batches), each camera placed with the ego pose at its own capture timestamp.
3. Depth: Depth Anything 3 (`DA3NESTED-GIANT-LARGE`) with the known poses; per-camera metric scale from lidar (AV2) /
   from camera mount height via a ground-plane fit (CARLA, and the real car — no lidar).
4. Per-camera depth meshes (cut at >7 % depth jumps, own-car box removed) → nvdiffrast render at the chase pose with
   feathered 1/d² blending and mipmapped full-res textures = the **"A render"** (real pixels, black holes, smears).
5. Fill+fix model: NVIDIA **Fixer** (Cosmos-Predict2 0.6B DiT, single step, timestep 250, VAE frozen) fine-tuned by us.
6. Temporal carry-forward (no training): warp previous output into the current view (depth + ego motion), paste into
   holes before the model, blend 0.5 feathered, max carry age 15 frames.

## Training done so far (all fine-tunes of Fixer)
- Data: "real-photo target" pairs from AV2. Render the source frame's meshes into a ring camera at a time the car
  moved 4–12 m (forward/back); target = the real photo there. Loss mask excludes own car (SegFormer) and every
  annotated object that moved >0.3 m between the two times (AV2 cuboids, both positions). v2 data: 8,707 pairs,
  59 drives (of ~700 in AV2 train), 960×720, ~29 % holes typical.
- Loop (`train_fixer.py`): full DiT trained, VAE frozen, AdamW, bf16 autocast, batch 2, random 512² crops + flips,
  losses: masked L2 (holes ×2) + 5·LPIPS(vgg) + 1·Gram (after 300 steps) + 0.5·GAN (vision-aided CLIP
  discriminator, multilevel sigmoid), disc LR 1e-5; L40S ≈0.7–0.8 s/step.
- Runs: **run 1** (old buggy data, L2 + 2·LPIPS, LR 1e-5, 50 min) → metrics up, images blurry/gridded.
  **Run 2** (old data, full loss, LR 2e-6, 55 min) → sharp fills; plateau by ~step 500. **Run 3** (v2 data, same
  recipe, 55 min, 4,775 steps) → val L2 0.451→0.121, LPIPS 0.543→0.488, L2-in-holes 1.063→0.160; again flat after
  ~500 steps; faint grid pattern in large filled regions; preserves input smears.
- Flicker (mean |model output − warped previous output| over hole pixels, before blending): run 3 independent
  13.9 / 11.8 / 14.1 → carry-forward 9.9 / 9.0 / 10.7 (three AV2 clips). Inference 70 ms/frame (L40S, 1024 px).
- CARLA benchmark (pipeline A only, your rig, 150 frames): 94 % coverage, 14.7 dB PSNR on covered pixels vs GT
  chase camera; ground-plane scale factors 0.98–1.07. The model has **not** yet been scored on CARLA.

## The proposed plan (to verify / improve)
Window: ~19:00–24:00 this evening, then ~8 h overnight; unattended overnight (must not depend on the Mac staying
awake — a previous unattended job stalled 4 h because a file relay went through the laptop).
1. **CARLA as the measuring stick**: score every model on the CARLA drive vs ground truth (PSNR/LPIPS on covered and
   hole pixels separately, plus the flicker metric).
2. **Run 4 — "exam-matched" data**: generate CARLA chase-view pairs (A render at the real chase pose from the
   fisheyes → true chase frame), several towns/weathers/seeds, and mix with the AV2 real-photo pairs.
3. **Run 5 — temporal model**: train with the warped previous output as an additional input (either pre-filled into
   the holes as at inference, or as extra latent channels), on sequences (AV2 clips + CARLA drives).
4. **Scale data**: 300+ AV2 drives (generation ≈5–10 min/drive/GPU), more CARLA.
5. Later: fix the grid artifact (train VAE decoder / enable `vae_skip_connection` / drop Gram), and distil a fast
   depth model (DA3 giant is 5–9 s/frame — the actual live-latency blocker).

## Suspicions and questions to check (please answer each explicitly)
1. **Why does every run plateau by ~500 steps?** Candidates: LR 2e-6 too low; batch 2 too small/noisy; GAN or
   Gram dominating; data too homogeneous (59 drives, 4 views/source); task mismatch (street-level target views vs the
   high chase view); val metric (pixel L2/LPIPS on 24 val pairs) insensitive to what improves. How would you tell
   which, cheaply?
2. **Is full-DiT fine-tuning right**, or should it be LoRA / partial (the Fixer repo's `train_pix2pix_turbo_*`
   defaults, `lora_rank_*` args)? What did Difix3D+/Fixer papers do (steps, batch, LR, data size)?
3. **Grid artifact**: frozen VAE vs Gram loss vs DiT patching vs JPEG? Check Fixer's `vae_skip_connection` and how the
   official training sets the VAE.
4. **Training/inference mismatch**: trained on 512² crops of 960×720 at fixed timestep 250, inferred at 1024 px on
   1280×720 chase frames. Problem?
5. **Is the AV2 pair recipe sound?** Inspect several pairs (`~/rv/data3/pairs/*_{in,gt,hole,valid}.png`): alignment of
   input vs target on static content, mask coverage of movers, own-car masking, exposure differences across time,
   residual distortion/rolling-shutter issues. Is 4–12 m the right displacement range for a chase-view task?
6. **CARLA pairs**: is the fisheye stitching (6 cube faces, equidistant 190°) and the virtual-pinhole resampling in
   `carla_bench.py` geometrically correct (check sign conventions: UE left-handed vs our frame)? Is mixing synthetic
   CARLA with real AV2 likely to help or to teach a "game look"? How much CARLA vs AV2?
7. **Temporal design**: which conditioning is most likely to work with a one-step pretrained DiT — pre-filled input
   ("train as you infer"), concatenated latents, or a separate reference branch? Data needed?
8. **Evaluation**: is the flicker metric sound (it warps with filled-in depth — can warp error be mistaken for flicker)?
   Would an optical-flow-based temporal metric or CARLA GT temporal error be better?
9. **Better uses of the same GPU hours?** e.g. distilling a fast depth model first; a different base model; larger
   batch via gradient accumulation; multi-GPU (only 2 × L40S + 2 × L4 available; no P quota).
10. Anything in the code that is still wrong (geometry, masks, losses, data loading, metric) — look for bugs.

## What to deliver (`research/TRAINING_PLAN_REVIEW.md`)
1. Verdict on each suspicion above: confirmed / refuted / unclear, with evidence (file:line, images inspected,
   numbers, sources with links).
2. Any new bugs found, ranked by impact.
3. A concrete schedule for tonight + overnight across the 4 boxes: which data to generate where, which runs, with
   hyperparameters (LR, batch/accumulation, steps, losses, crops/resolution, trainable parts), checkpoint cadence,
   evaluation at each checkpoint (CARLA GT + AV2 clips + flicker), and stop/continue criteria — all runnable without
   the laptop (`nohup` on the boxes).
4. What success looks like by morning, and what would make you abandon the approach.
5. Clearly mark anything you could not verify.

# Distillation: a fast one-step "fill + fix" model for the chase frame

Goal: replace the slow hole fill (SDXL 12 s, GEN3C minutes) with one network pass (~0.1–0.2 s) by fine-tuning
NVIDIA Fixer (0.6B, one-step) on pairs of (A-style render with holes/smears → what it should look like).

**Data (`av2_pairs.py`)** — Argoverse 2 sensor dataset (public S3, no sign-up; 7 ring cameras, calibration, poses,
lidar). Source frame t: DA3 depth with AV2's known poses, **scaled per camera by lidar** (DA3's own scale alignment
to the given poses was off 3.6–5.4× with these clustered roof cameras) → per-camera depth meshes as in A →
nvdiffrast render into a ring camera at a time the car is 4–12 m away (forward or back). Target = the real photo
taken there. Own-car pixels (hood/trunk; SegFormer "car" glued to the bottom edge in all of 8 frames) are excluded
from the loss. ~150 pairs per log, ~3.5 min per log on an L4. Targets are real photos, so the student learns what
real streets look like, not a teacher's inventions (GEN3C as teacher painted a crosswalk where the car stood:
`figures/av2-gen3c-chase.jpg`).

**Training (`train_fixer.py`)** — Fixer's model class, pretrained Fixer weights, transformer trained, VAE frozen,
masked L2 (holes ×2) + LPIPS, 512² crops, batch 2, bf16, AdamW 1e-5; L40S 0.57 s/step. Needs Fixer's
`tokenizer.patch` (removes `no_grad` on the VAE decode). Env: `tests/fixer/setup_fixer_env.sh`.

Workers: `gen_logs.sh <first> <count>` over AV2 train logs.

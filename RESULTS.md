# Results

| Test | Status | Decision |
|---|---|---|
| T0 Surface GPU compute | ✅ Pass | Phase B (on-device refiner) stays alive: FP16 CNNs on the GPU, ≥512×288 |
| T1 Cellular RTT | ⏸ Skipped | No router/SIMs yet |
| T2 Camera latency | ⏸ Skipped | No cameras yet |
| T3 Calibration | ⏸ Skipped (phone) | Phone photos use Samsung shape correction (on) + EXIF focal length (13 mm-equiv.) as an ideal pinhole. Real fisheyes: calibrate later with the checkerboard shown full-screen on the Mac (no printer needed). |
| T4 Bowl render | ⏳ Waiting on photos | |
| T5–T7 | — | |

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

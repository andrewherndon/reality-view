

<pasted_content id="e7a0">
# Building a "Reality View" Chase Cam for a 1995 Mustang: Research Report and Test Plan

**Bottom line:** Use your leading plan with three changes. (1) Make the cheap geometry render much richer, and keep a pixel-aligned one-step refiner. (2) Plan for a feed-forward "memory" of routes you have already driven. (3) Don't count on a realistic generator running fully on the Surface until a one-day Vulkan benchmark shows it can. Your Surface Pro 11 X Plus actually has the larger **Adreno X1-85** GPU, not the X1-45. It runs on Linux through Turnip, but Linux GPU ML compute is still immature. The cellular cloud path is the realistic way to get photorealism in 2026–27.

## TL;DR

- **Tesla's design is confirmed, but you can't copy it as-is.** Musk confirmed on X that Reality View (FSD v15, rollout began Nov 21, 2026) is a ~1B-parameter conditional mean-flow diffusion model. It is conditioned on Universal Vision Encoder features and runs on half of one TRIP on SoC B. You have neither Tesla's fleet data nor its world model to distill from. Pixel-aligned conditioning is the better fit for you: a geometry render goes in and a one-step refiner outputs the frame.
- **Recommended path:** a Surface-side geometry pass (depth-aware bowl, point splats and a Mustang mesh) gives a fallback view with no ML. A cloud refiner adds realism: start from Difix/Fixer fine-tuned on DriveStudio/Instant NuRec chase renders, on an AWS g6/g6e instance, or a g4dn.2xlarge in the Atlanta Wavelength Zone. Prior-map splats of routes you've driven are the biggest quality lever for "places I've been." On-device distillation (Phase B) is a stretch goal to be gated by benchmarks.
- **Do these tests first. They are cheap and could kill the plan:**
  1. Turnip/Vulkan compute on your exact Surface (ncnn + llama.cpp, about 2 hours, $0).
  2. Cellular RTT/upload from the car to us-east-1 and to Wavelength.
  3. ELP camera latency with 4 streams on one hub.
  4. Phone-photo → bowl/VGGT → Difix "realism gap" test on your Mac and a g6 instance. This one costs under $5.

## Key Findings

### 1. Tesla Reality View: what is confirmed vs. speculation

**Confirmed (multiple outlets plus Musk's own posts):**
- FSD (Supervised) v15 began rolling out on November 21, 2026. Its headline feature is "Tesla Reality View," described in the release notes as a "real-time generative driving visualization that continuously streams a view from an arbitrary virtual camera situated above your vehicle." Per Unite.ai's reading of the full notes, it replaces all explicit model signals with one end-to-end visualization using less total compute.
- Musk's own post (X): "The (much) smaller version of that in the car is a conditional mean-flow model, based on the recent sequence of Tesla Universal Vision Encoder features, which are the same ones that are plugged into the 3B encoder model that produces the driving actions. We fork off from these UVE features, then run a separate ~1B diffusion model."
- In the same thread: it "takes in the previous reality-view generation with added noise and then denoises it to the current visualization. It then produces a small video chunk (8 images at 36 fps, at the resolution of the UI screen). This work is done by 1/2 of a TRIP engine every UVE frame at 18 hz and is spread over 4 cycles." Musk also wrote that Tesla can "interleave newer UVE features along the diffusion transformer layers to cut roughly 35% of the latency."
- Musk on Nov 22: "we only have half a TRIP out of three on SoC B, for this reality visualizer… TRIP basically only handles 8-bit int and has to run softmax in emulation mode in 28 steps. AI5 is a gigantic improvement. Roughly 12X more compute."
- "~pixel-perfect world model since last year… critical for synthetic data generation" is Musk's wording.
- **Observed latency is roughly 0.5–1 s.** The Next Web (Darius Popa, Nov 23, 2026) wrote: "The view runs about a second behind the road, TechRadar reported." Teslarati describes it as "a fraction of a second behind what you would see out of your windshield," and Particle's summary of user reports says "roughly a half-second." Either way, Tesla's own system is far outside your 150–300 ms target. That is useful calibration: you are asking for lower latency than Tesla ships.

**Your arithmetic is right:** 4 cycles ÷ 18 Hz = 0.222 s and 8 frames ÷ 36 fps = 0.222 s, so generation is pipelined at chunk granularity. Latency is still dominated by chunking, the 4-cycle spread, UVE history and display buffering, which is consistent with the reported 0.5–1 s.

**Unconfirmed or speculative (flag these):**
- "~20 TOPS INT8 for half a TRIP": no primary source found. Treat it as an estimate.
- That the in-car model is *distilled* from the world model, and that training targets come from rendered chase views. Musk said only that it is a "(much) smaller version." The distillation and training-data method are your inference and remain unconfirmed.
- AI5 going to Optimus first while cars stay on AI4: partly supported. A Teslarati headline says "Tesla eyes AI5 chip as exclusive Optimus trait, not needed for self-driving." But Not a Tesla App writes that Reality View will improve "even more once AI5 arrives." Treat the roadmap as fluid.
- The AI4 camera and compute specs in your brief (IMX963, 384 GB/s, 100–500 TOPS) were not re-verified in this research.

**The most useful data point for you** comes from a DIY reconstruction by YouTuber Ryan "vogel," reported by Not a Tesla App:
- He calibrated Tesla's 6 cameras from overlapping features and found them "up to 8.7 ms out of sync."
- He estimated depth, built Gaussian splats and refined them over ~3 hours.
- He said pure diffusion/AI generation "all of that stuff failed."
- He believes Tesla does a 3D approach plus diffusion for the "last 10%."

Community follow-ups now exist and are directly reusable:
- **jchacker5/open-tesla-reality-view:** COLMAP rig SfM, Brush splat training on Metal, a Spark/three.js chase viewer, an `nvs-export` for diffusion NVS models, and an optional Difix enhancement pass behind a license gate.
- **aditano/tesla-dashcam-splat (browser) and tesla-dashcam-splat-mac:** Depth Anything / MapAnything (MLX) on Apple Silicon.
- **skyalter/tesla-reality-view-repro:** a per-pixel feed-forward Gaussian head that renders chase-view targets, followed by pose-conditioned video diffusion.

### 2. Your Surface Pro 11: corrections and Linux GPU status

- **GPU correction:** the Surface Pro 11 Snapdragon X Plus SKU uses the **X1P-64-100 with Adreno X1-85 (3.8 TFLOPS)**. Notebookcheck describes the X1P-64-100 as having "10 Oryon CPU cores running at no more than 3.4 GHz, along with the 3.8 TFLOPS Adreno X1-85 GPU," and the X1-85 as having "1,536 unified shaders… up to 1,250 MHz." LaptopMedia measured sustained CPU clocks dropping to 1.94 GHz after 10–15 minutes on the Surface Pro 11, which matters for T0's thermal test. The **X1-45 (1.7 TFLOPS)** is in the X1P-42-100, used in the Surface Pro 12-inch and other cheaper laptops. Confirm with `cat /sys/firmware/devicetree/base/compatible` or `vulkaninfo`. If your device tree says x1p64100, you have about 2.2× the GPU you assumed.
- **Kernel/device tree:**
  - Dale Whinham's Surface Pro 11 ("Denali") device-tree patches went upstream; a linux-surface maintainer noted they were merged into linux-next on Jan 3, 2026.
  - A community Arch Linux ARM ISO (DoM1niC/Archlinux-ARM64-Surface) lists `sp11-lcd` = X1P64100 with `x1p64100-microsoft-denali.dtb`. It marks "GPU acceleration ✓ (FW)" on its linux-surface 7.3.1 kernel, meaning it works with firmware copied from Windows.
  - Linux 6.17 brought MSM VM_BIND (needed for Turnip sparse support) and X1-85 speedbin support (Phoronix).
- **Turnip/Vulkan:** a secondary reference (SBCwiki) states Turnip has Khronos Vulkan 1.4 conformance on a7xx, "including Adreno X1-85 / X1-45 from Mesa 24.2+." I could not confirm this on Khronos' conformance list, so treat it as likely but not verified.
- **ML compute on the Adreno is weak in practice:**
  - The snapbench project notes that existing numbers "suggest… the Adreno GPU paths are often *slower* than the CPU." One example: on X Elite, Llama 7B Q4_0 ran at 177/25 tok/s (prompt/gen) on CPU vs. 101/18 on OpenCL.
  - Upstream Turnip does not report signed int8 dot product as accelerated. A third-party patch (everyai-com/turnip-signed-dot4) is "not yet submitted upstream."
  - Unsloth's installer still auto-routes Turnip-on-Linux-arm64 to Vulkan, so llama.cpp Vulkan at least runs.
  - **Implication:** expect FP16 Vulkan compute at a fraction of the 3.8 TFLOPS peak, and no fast INT8 path. This is the opposite of Tesla's INT8-only TRIP.
- **Hexagon NPU on Linux (X1):** your understanding is correct.
  - Kora (Kora Systems, formerly Playtron, led by Cyanogen co-founder Kirt McMaster) is an AI-first Linux desktop OS announced Nov 10, 2026. Its consumer release is "later in 2027," after the enterprise HUMAIN OS.
  - McMaster told Tom's Hardware "only Hexagon on Snapdragon X2 Elite is supported today," reached via "llama.cpp Hexagon backend" and "the upstream FastRPC driver."
  - No source confirms a working X1 Hexagon ML path on Linux. llama.cpp's Hexagon backend is described elsewhere as "Experimental… compile from source with the Hexagon SDK," and is LLM-oriented anyway. **Plan for no NPU.**

### 3. AWS pricing and the Atlanta Wavelength Zone

| Item | Your brief | Verified (late 2026) | Status |
|---|---|---|---|
| g6.xlarge (L4) on-demand | ~$0.80/hr | $0.8048/hr us-east-1 | ✅ Confirmed |
| g6.xlarge spot | — | $0.41–0.72/hr by AZ (DoiT) | New info |
| g6e.xlarge (L40S) on-demand | ~$1.86/hr | $1.861/hr us-east-1 | ✅ Confirmed |
| g6e.xlarge spot | ~$0.87/hr | $1.32–1.62/hr in us-east-1 trackers (Holori, DoiT, DevZero); interruption >20% | ❌ **Outdated.** Spot discount is now only ~13–29% |
| Wavelength Zone GPU (N. America) | "check" | AWS docs list only **g4dn.2xlarge** (NVIDIA T4; $0.752/hr on-demand in us-east-1, spot $0.35–0.50/hr by AZ with >20% interruption, per Holori) plus t3.medium, t3.xlarge, r5.2xlarge | ✅ Only T4 available at the edge |

- **Wavelength implications:** a T4 is roughly an L4-minus. It is fine for a distilled 50–200M-parameter refiner at ~512p, but marginal for full Difix (SD-Turbo backbone) at 1024×576 in real time. That last point is an estimate to verify in test T7.
- Wavelength carrier IPs are reachable from the carrier's (Verizon's) mobile network, so the edge path requires a Verizon SIM in your router. Per aws-pricing.com, a g4dn.2xlarge costs $1.317/hr on-demand in the us-east-1-wl1-atl1 "US East (Verizon) - Atlanta" Wavelength Zone, versus $0.752/hr in us-east-1. That is about a 75% premium; the Atlanta Local Zone (us-east-1-atl-1) is $1.015/hr. A secondary source's "~29% premium" figure appears outdated or to describe Local Zones instead.
- **Decision rule:** use us-east-1 g6.xlarge unless T1 shows Verizon-to-Wavelength RTT is >30 ms better than T-Mobile-to-us-east-1 on your routes.

### 4. Cameras and phone

- **Galaxy Z Flip 7 ultrawide:** 12 MP, f/2.2, 13 mm-equivalent, **123° FOV**, 1/3.2", 1.12 µm (Wikipedia, Engadget, Android Central, TechRadar). Your "~120°" guess is right. It is rectilinear-corrected, not fisheye, so it under-covers the near-ground band that your 170–190° fisheyes will see.
- **ELP-USB3MP01H-L170:** confirmed AR0331, WDR "up to 100 dB," 2048×1536 max, H.264/MJPEG/YUY2, UVC, 38×38 mm, USB 2.0. ELP's own store lists it at **$64.50**; Alibaba lists $67.40 for 1–99 units. The IMX323 board's price, PoE camera prices, Teltonika TSW101, GL-X3000 and Jetson prices were not re-verified here.
- **USB UVC H.264 latency on Linux:** I found no trustworthy published glass-to-glass number for these boards. That makes test T2 mandatory.
- **Bandwidth physics:** your two USB-A ports sit behind one hub, and USB 2.0 cameras share a 480 Mbps budget per transaction translator. H.264 at 4–8 Mbps per camera is trivial. Four MJPEG 1080p streams (roughly 30–60 Mbps each) fit, but with less margin.

### 5. Licenses (verified by targeted check)

| Asset | License | Commercial? | Notes for you |
|---|---|---|---|
| Difix / Difix3D+ (nv-tlabs/Difix3D) | NVIDIA License (non-commercial research/eval); built on SD-Turbo (Stability AI Community License) | No | Fine for a personal project. Don't sell it. |
| NVIDIA Fixer (nv-tlabs/Fixer) | Repo: Apache-2.0; Cosmos-based single-step fixer | Code yes; weights' terms not verified | Has an "online mode" for real-time enhancement |
| VGGT | Code commercial-friendly since Jul 29, 2025; **VGGT-1B-Commercial** checkpoint commercial (excl. military); original checkpoint non-commercial | Checkpoint-dependent | Use the Commercial checkpoint by default |
| DriveVGGT | arXiv paper (2511.22264); code license not verified | Unknown | — |
| DriveStudio (incl. OmniRe) | MIT | Yes | The datasets you use with it keep their own licenses |
| Cosmos-Predict2/2.5, Cosmos-Drive-Dreams models | NVIDIA Open Model License (code Apache-2.0) | Yes | Derivative models allowed, with attribution |
| Cosmos-Drive-Dreams dataset | CC BY 4.0 (card also says "AV only use") | Yes (AV) | Slightly contradictory card |
| nuScenes | CC BY-NC-SA 4.0 + terms | No (paid commercial license) | OK for personal R&D |
| Waymo Open | Non-commercial (March 2025 version) | No | Trained models may be shared only as non-commercial "Distributed WOD Models"; no in-vehicle use "to assist in the operation of a vehicle" |
| Argoverse 2 | CC BY-NC-SA 4.0 | No | — |
| WoodScape | Proprietary Valeo data license; code MIT | No | Research/teaching/personal experimentation |
| PhysicalAI-AV | NVIDIA AV Dataset License | AV dev only, "using NVIDIA technology" | **No derivative works, no redistribution, expires 12 months after download.** Current card: ~1,700 h, 306,151 20-second clips, 7 cameras. An older NVIDIA blog says 1,727 h. |
| PhysicalAI-AV-NuRec | Same purpose-restricted grant | AV dev only | Card says 918 scenes; NVIDIA pages say "1,500+" |

**Waymo note:** the "assist in the operation of a vehicle" clause arguably covers a live in-car display. Use Waymo for offline research and evaluation, not for training the refiner that ships in your car.

**PhysicalAI-AV/NuRec note:** the no-derivatives clause and 12-month expiry make these poor foundations for a refiner you keep long-term. Use them for evaluation only.

### 6. Research survey (2025–2026): what's new and what beats your list

**Feed-forward / streaming driving reconstruction**
- **Instant NuRec (NVIDIA, arXiv 2607.14203, v3 Nov 25, 2026) is the most important new item for you.**
  - It turns a 10–20 s log from 1–5 calibrated cameras into a layered 3DGS world (static + dynamic + sky cubemap + per-camera ISP) in **~1.5 s**, versus ~75 min for per-scene NuRec.
  - It scores 2.01 dB PSNR above the best baseline on Waymo and supports non-pinhole cameras via 3DGUT.
  - Code is at github.com/nvidia/instant-nurec; license not verified.
  - Caveats: the authors state that "low-mounted or fisheye-only setups currently require fine-tuning." It was trained on ~40K internal clips with LiDAR-derived depth (6 days on 8 nodes). Inputs are sampled at 2–4 Hz.
  - **Bottom line: it can replace hours of DriveStudio per clip for building target data and prior maps. It is not a 30 fps live renderer.**
- **ReconDrive** (Mar 2026; code TuojingAI/ReconDrive): feed-forward 4DGS on nuScenes. It beats feed-forward baselines and "surpasses per-scene optimization methods in eight out of nine evaluation metrics."
- **DGGT** (Xiaomi, 2512.03004): pose-free feed-forward 4D from unposed images.
- **StreetForward** (2603.19552) and **StreamSplat** (2608.01659): streaming/causal feed-forward 3DGS that maintains a persistent scene state, which is exactly the "memory as you drive" idea.
- **DrivingForward** (AAAI 2025, MIT): surround-view feed-forward GS, the most hackable baseline.
- Also relevant: **DriveVGGT** (calibration-constrained VGGT for multi-camera rigs; scale-aware) and **Depth Anything 3** (2511.10647, the backbone Instant NuRec builds on). Further related work includes MapAnything, StreamVGGT/FastVGGT, VGD, Envision4D, GeoForward and UniSplat.
- **Verdict:** live per-frame feed-forward GS (your Strategy F) is still too heavy for the Surface. It is now cheap enough to be the **offline data engine** and the **route-memory builder**.

**Generative NVS and render fixing**
- Difix3D+ (CVPR 2025 Oral): single-step SD-Turbo fixer with offline (distill-back) and online (post-process) modes. The paper (arXiv 2503.01774) reports that "the additional rendering time is only 76 ms on an NVIDIA A100 GPU, over 10× faster than standard diffusion models with multiple denoising steps." Use that as the baseline for T7.
- NVIDIA **Fixer** is the Cosmos-based successor in NuRec, with a documented online mode.
- **DiffusionHarmonizer** (2602.24096) is an "online diffusion enhancer" for neural reconstructions.
- StreetCrafter and FreeVS condition video diffusion on LiDAR/point-cloud pseudo-renders, the same pixel-aligned idea as your plan.
- The **Xiaomi EV World Model** (2605.18137) couples a feed-forward reconstructor with a video generator so that "geometry anchor[s] generation while the generator fills unobserved regions." It is the closest published analogue to your full design.

**One-step / few-step generation**
- MeanFlow (Geng et al.) has matured fast. In "Improved Mean Flows" (Geng, Lu, Wu, Shechtman, Kolter & He, arXiv 2512.02012, CVPR 2026), iMF-XL/2 (610M parameters) "achieves 1.72 FID with a single function evaluation (1-NFE) on ImageNet 256×256" without distillation. That is a 50% relative improvement over MF-XL/2's 3.43.
- **FlashRender** (2609.03563, Sep 2026) is the closest match to "Tesla-style mean-flow for camera re-rendering." It is a camera-controlled video MeanFlow fine-tuned from Wan2.1-1.3B-CamCtrl that "retakes a source video along a target camera trajectory" with **4 NFE, 25× lower sampling cost** than multi-step baselines. Code and checkpoints are public (byeongjun-park/FlashRender). It is still a 1.3B video model measured in seconds per clip, so it is a teacher/offline tool for you, not a live one.
- For causal real-time video: Self-Forcing, Causal Forcing/Causal Forcing++, LongLive (ICLR 2026, "real-time interactive long video generation"), One-Forcing (stable one-step autoregressive video), rCM (score-regularized continuous-time consistency, ICLR 2026) and DMD-family distillation. These are the recipes for distilling a teacher into a causal one-step student that consumes its previous output, as Tesla does.

**Fisheye / surround view**
- 3DGUT (CVPR 2025) handles distorted cameras natively in Gaussian splatting. Use it, or tools built on it, rather than rectifying 190° fisheyes.
- WoodScape/SynWoodScape remain the fisheye benchmarks (non-commercial).

**Memory / map-augmented rendering**
- The strongest practical design is Instant NuRec (or DriveStudio) splats of routes you have already driven. Localize with GPS plus visual odometry, render the prior from the chase pose and feed it to the refiner as extra channels.
- Google Photorealistic 3D Tiles terms and quality were not re-verified here. Treat them as a coarse fallback for never-visited areas, and check the API terms before caching tiles.

### 7. Answers to your open questions

1. **Pixel-aligned vs. Tesla-style feature conditioning?** Go pixel-aligned, with confidence. Tesla's feature conditioning works because it has a fleet-scale world model to distill from and a shared encoder already trained. You'd be learning 3D-consistent view synthesis from 5–10 hours of data, and vogel's report that pure diffusion "failed" is a practical warning. A geometry render gives you 3D consistency, correct ego placement and a meaningful fallback for free; the network only learns the "last 10%." Borrow Tesla's *temporal* trick: condition on the previous output warped by ego-motion, plus a depth/validity mask channel.
2. **Best way to get "better in places I've been":** build route splats offline with Instant NuRec or DriveStudio from your own drives. On a revisit, render the prior at the chase pose and pass it as extra refiner input channels (RGB + validity). This beats retrieval of 2D frames because it is pose-exact. Train the refiner with the prior channel randomly dropped so it degrades gracefully in new places.
3. **Can anything realistic run fully on the Surface?** Rough estimate (to verify in T0/T12): a one-step SD-class U-Net costs on the order of hundreds of GFLOPs per 512² frame. With Turnip at perhaps 15–30% of the 3.8 TFLOPS peak, that is roughly 1 fps, so Difix on-device is not viable. A distilled 20–60M-parameter convolutional student at ~512×288 (upsampled for display) could plausibly reach 10–20 fps with ncnn Vulkan. Expect "clean and plausible," not "Tesla-real."
4. **Is unsynced 4–5 camera USB enough, or is Jetson/GMSL worth it?** For a display, unsynced is enough if you timestamp frames and compensate for ego-motion. Physics: a 33 ms offset at 30 mph (13.4 m/s) means 0.44 m of apparent displacement, and at 70 mph about 1.0 m. Ego-motion compensation removes this for static scenes; residual errors remain only on other moving objects, and the refiner hides small seams. Tesla's own cameras are reportedly up to 8.7 ms apart and corrected in software. **Skip the Jetson** unless T11 shows unacceptable seam artifacts after compensation.
5. **Off-the-shelf pieces you might be missing:** Instant NuRec, NVIDIA Fixer, FlashRender, the open-tesla-reality-view family of repos and 3DGUT. No open, off-the-shelf live chase-view generator for arbitrary rigs was found.

## Pipeline Comparison

| | **P1: Geometry-only** (adaptive bowl + depth splats + Mustang mesh) | **P2: Cloud one-step refiner** (P1 render → AWS refiner) | **P3: On-device distilled refiner** (P2 distilled to Surface) | **P4: Route memory + refiner** (P2/P3 + prior splats of known routes) |
|---|---|---|---|---|
| Visual quality | Low–medium; tall objects smear, holes behind objects | High where geometry is decent; plausible infill | Medium; softer, less detail | Highest on known routes; equals P2/P3 elsewhere |
| End-to-end latency (est.) | 60–120 ms | 250–450 ms (camera + encode + 45–80 ms RTT + 50–200 ms inference + decode) | 120–250 ms | P2/P3 latency + ~5–15 ms prior render |
| Where compute runs | Surface (Vulkan) | Surface + g6.xlarge us-east-1 or g4dn.2xlarge Wavelength ATL | Surface only | Surface + offline AWS (route building) + P2 or P3 |
| Data / training needs | Calibration only | Public data bootstrap + 5–10 h of own drives; per-clip reconstructions | Same as P2 + distillation runs | Same + one recording pass per route |
| New vs. known locations | Same everywhere (mediocre) | Good in new places; hallucinates unseen areas | OK in new places | Big jump on known routes; P2/P3 fallback elsewhere |
| Extra hardware | Cameras, housings, cables | 5G router/SIM (e.g., GL-X3000) | None beyond P1 | Storage for route splats (tens–hundreds of MB per route, est.) |
| Running cost | ~$0 | ~$0.80/hr on-demand while driving (g6.xlarge) | $0 | P2 cost + ~$1–5 per route to build (est.) |
| Difficulty | Medium | Medium–high | High (Turnip ML maturity is the risk) | High |
| Role | **Always-on fallback and refiner input** | **Phase A product** | **Phase B, gated by T0/T12** | **Phase C differentiator** |

Rejected or deferred:
- **A** (detection + game engine): unrealistic.
- **Pure G** (Tesla-style feature-conditioned generator): data-infeasible for you.
- **Live per-frame feed-forward GS on the Surface:** too heavy. Use it offline instead.
- **Jetson/GMSL:** deferred until T11.

## Recommended Stack

### Live path (Surface, Arch Linux ARM)
- **Kernel/GPU:** a linux-surface or Denali-DT kernel ≥7.2 with X1P64100 DTB, GPU firmware copied from Windows, and the current Mesa Turnip. Verify that `vulkaninfo` reports driver "turnip" and device "Adreno X1-85."
- **Capture:**
  - GStreamer `v4l2src` per camera. Use H.264 from the camera (`video/x-h264`) to save USB bandwidth, then `h264parse ! avdec_h264` (CPU decode; 4×1080p30 should fit the 10-core Oryon). Alternatively use MJPEG if T2 shows it has lower latency.
  - Stamp frames with `CLOCK_MONOTONIC` at buffer arrival. Subtract a per-camera latency offset measured in T2.
- **Ego-motion:** GPS (u-blox, or the phone via Android Auto bridge) plus wheel-speed-free visual odometry on the forward camera (e.g., ORB-SLAM3 or OpenVINS-style VO on CPU). Use it to time-align frames and warp the previous output.
- **Geometry pass (Vulkan compute or OpenGL ES):**
  1. Fisheye unprojection using calibrated Kannala-Brandt models.
  2. An adaptive bowl whose wall distance per azimuth comes from a cheap depth cue: ground-plane intersection plus monocular depth from a tiny model, or stereo from overlapping fisheye pairs.
  3. Point-splat rendering of the depth layer.
  4. The Mustang mesh, using a low-poly 1994–98 SN95 model.
  5. Validity and depth masks for the refiner.
- **Refiner client:** encode the composited 720p rough frame plus masks (packed into the alpha channel or a side stream) with x264 `tune=zerolatency` at ~1.5–3 Mbps. Send over **WebRTC** via GStreamer `webrtcbin` for congestion control and NAT traversal. SRT is the simpler fallback. Display the returned frame if it arrives within the deadline (e.g., 350 ms); otherwise show the local rough frame.
- **On-device inference (Phase B):**
  - **ncnn** (Vulkan backend; mature on Adreno for CNNs) first.
  - **IREE** (Vulkan/SPIR-V) second.
  - **llama.cpp/ggml Vulkan** only for transformer pieces.
  - ONNX Runtime has, to my knowledge, no production Vulkan execution provider. This was not re-verified here, so treat ORT as a CPU-only fallback.

### Offline path (AWS + Mac)
- **Calibration:**
  - Kalibr (multi-camera, `ds`/`eucm` fisheye models) or OpenCV `cv::fisheye` for intrinsics.
  - For extrinsics, use AprilGrid boards laid around the parked car plus a tape-measured rig. Refine with COLMAP/GLOMAP rig bundle adjustment on a short static-scene drive.
- **Poses/depth:** VGGT-1B-Commercial, DriveVGGT (multi-camera, scale-aware) or Depth Anything 3. Use GPS for metric scale.
- **Reconstruction (targets and route memory):**
  - **Instant NuRec** first: seconds per clip; fine-tune on your fisheye rig if quality is poor.
  - **DriveStudio/OmniRe** (MIT) when you need per-scene quality.
  - **3DGUT/3dgrut** for native fisheye.
  - **Brush** for quick Mac-side splats.
- **Training pairs:**
  - Target = chase render from the reconstruction, cleaned by Difix/Fixer offline.
  - Input = the *same live geometry pass* run on that moment's raw frames. Use only the past frames available at that time, to mimic live conditions.
  - Add the prior-map render channel, and randomly drop it during training.
- **Refiner models:**
  - Fine-tune **Difix** (non-commercial) or **Fixer** (Cosmos-based) as the Phase A server model.
  - For temporal stability, add the previous-output-warped channel and train with a short causal rollout (Self-Forcing-style) to avoid flicker.
  - Distill into a 20–60M-parameter student (pix2pix-turbo/U-Net style) with an adversarial + LPIPS + temporal loss for Phase B.
  - FlashRender or Cosmos models can act as *teachers* for offline target generation in unseen regions.
- **Simulation:** CARLA with a Mustang-proportioned vehicle and your exact camera poses. Run it on a g6.xlarge (x86, NVIDIA).
- **AWS:**
  - **g6e.xlarge** (L40S 48 GB, $1.861/hr) for fine-tuning and reconstruction.
  - **g6.xlarge** (L4, $0.8048/hr) for serving tests and the Phase A server.
  - **g4dn.2xlarge** in the Atlanta Wavelength Zone for the edge-latency experiment.
  - S3 for drive logs.
  - Spot only for interruptible batch reconstruction; the g6e spot discount is now small.

## Prioritized Test Plan (cheapest, highest-information first)

| # | Test | Machine | Time | Cost |
|---|---|---|---|---|
| T0 | Surface Vulkan/Turnip compute sanity + benchmarks | Surface | 2–3 h | $0 |
| T1 | Cellular RTT/upload from the car (T-Mobile + Verizon; us-east-1 vs. Wavelength) | Surface + AWS | 3–4 h | ~$5 |
| T2 | ELP camera latency, bitrate, 4-on-a-hub | Surface | 2–3 h | $65–260 hardware |
| T3 | Phone ultrawide calibration (and later the ELP) | Mac | 1–2 h | $0 |
| T4 | Phone-photo bowl/depth chase render | Mac | 3–5 h | $0 |
| T5 | VGGT/DA3 on phone photos → point-cloud chase render | Mac or g6 | 2–4 h | <$3 |
| T6 | Difix/Fixer realism gap on T4/T5 renders | g6.xlarge + Mac | 2–3 h | <$5 |
| T7 | Refiner speed matrix (L4/L40S/T4/M4) | AWS + Mac | 3–4 h | ~$10 |
| T8 | CARLA rig placement, tilt and sync-offset sim | g6.xlarge | 1–2 days | ~$20–40 |
| T9 | nuScenes → DriveStudio/Instant NuRec → pairs → Difix fine-tune (small) | g6e.xlarge | 2–3 days | ~$60–150 |
| T10 | First 30-min real drive recording + reconstruction | Surface + g6e | 1 day | ~$20 |
| T11 | Sync-offset/ego-compensation seam test on the real rig | Surface | 3 h | $0 |
| T12 | Distilled student on the Surface (ncnn) | AWS + Surface | 3–5 days | ~$100–200 |

**T0: Surface GPU compute (do this first; it decides Phase B)**
- **Goal:** confirm which GPU you have, that Turnip compute is stable, and what real FP16/INT8 throughput looks like.
- **Inputs:** Surface on AC power, cooled.
- **Steps:**
  1. Run `vulkaninfo --summary` and record the device name, driver (Turnip and its version), `shaderInt8`/`integerDotProduct` properties and `VK_KHR_cooperative_matrix`.
  2. Build ncnn with `-DNCNN_VULKAN=ON` and run `benchncnn 10 4 0 0` (GPU). Compare against CPU runs.
  3. Clone everyai-com/snapbench and run `python3 -m snapbench run --quick --backends cpu,vulkan`.
  4. Run a 10-minute sustained loop and log clocks and temperature from `/sys/class/thermal`.
- **Success:** no GPU hangs. Vulkan FP16 convnet (e.g., a resnet50-class model) ≥3× faster than CPU. Sustained throughput within 20% of the burst.
- **Kill/change criterion:** if Vulkan is slower than CPU or unstable, drop Phase B. P2 cloud becomes the only realistic path, and P1 runs in OpenGL ES.

**T1: Cellular from the car**
- **Goal:** measure the real uplink and RTT distribution on your routes. Upload is the plan's critical constraint.
- **Inputs:** phone hotspot (or GL-X3000) with T-Mobile and Verizon SIMs; a g6.xlarge in us-east-1 and a t3.medium/g4dn.2xlarge in the Atlanta Wavelength Zone (opt into the zone group first).
- **Steps:**
  1. Run `iperf3 -c <ip> -R` and the upload direction, each for 30 s, every 2 minutes.
  2. Run `ping -i 0.2` continuously.
  3. Run a GStreamer WebRTC echo of a 720p x264 2 Mbps stream and log glass-to-glass latency by timestamping frames.
  4. Drive campus → Midtown → I-75/85 Connector → a suburban loop.
- **Success:** ≥95% of seconds have ≥3 Mbps upload and p95 RTT ≤90 ms.
- **Decision:** pick the carrier and region. If p95 RTT is above 150 ms or there are frequent outages, P2 becomes "nice when available" and P3/P4 matter more.

**T2: Camera latency and bandwidth**
- **Goal:** measure each camera mode's glass-to-glass latency and the USB budget.
- **Inputs:** 1–4 ELP boards, a 5 m active USB cable, the hub.
- **Steps:**
  1. Display a millisecond clock on a 120 Hz screen and point the camera at it.
  2. Show the camera preview next to the clock and photograph both with the phone.
  3. Repeat for H.264 1080p30, MJPEG 1080p30 and MJPEG 720p60.
  4. Then run 4 streams at once and check `dmesg` for USB bandwidth errors and dropped frames (`gst-launch … ! fpsdisplaysink`).
- **Success:** ≤120 ms glass-to-glass in at least one mode, and 4 streams stable for 30 minutes.
- **Change criterion:** above 200 ms means switching to MJPEG/YUYV at lower resolution, or reconsidering GMSL.

**T3: Calibration**
- **Goal:** validate the calibration toolchain and the phone's FOV.
- **Steps:**
  1. Print an 8×11 checkerboard or AprilGrid and take 30 phone ultrawide photos.
  2. Run OpenCV `calibrateCamera` (rational model) and check that the FOV is about 123° and the RMS reprojection error is <0.5 px.
  3. Later, repeat with each ELP using Kalibr `--models ds-none`.
- **Success:** consistent intrinsics across two sessions (focal length within 1%).

**T4: Phone-photo bowl render (uses your static photos)**
- **Goal:** see how good the no-ML baseline looks from your actual mount spots and angles.
- **Inputs:** Z Flip 0.5× photos from the grille, trunk lip, under each mirror and the dash position, taken with the car parked in a varied scene such as a parking deck with poles and cars. Tape-measured positions and inclinometer-app tilts for each spot. Calibration from T3.
- **Steps (ask Claude Code for a numpy/Open3D script):**
  1. Build a bowl mesh: a flat disk out to 5 m, then a wall rising to 3 m height at 8–15 m.
  2. Project each photo onto it using its pose and blend by viewing angle.
  3. Insert a Mustang mesh.
  4. Render the virtual camera at 9.1 m behind and 4–5 m up, pitched down ~20°.
  5. Repeat with per-azimuth wall distance set by hand to the nearest obstacle.
- **Success:** a recognizable scene to ~20 m with ground continuity across seams. This also gives you the list of blind regions.
- **Decision:** whether mirror-mounted side cameras at 30–45° down see enough of the side wall content. If not, add a level-ish wide camera per side or raise the tilt angle.

**T5: VGGT / Depth Anything 3 on the phone photos**
- **Goal:** test whether learned geometry from 5 sparse, low-overlap views beats the bowl.
- **Steps:**
  1. Run VGGT-1B-Commercial (demo script) on the 5 photos, plus 10 extra overlap photos taken between the mount spots.
  2. Export the point cloud, scale it with one tape-measured distance and render the same chase camera (Open3D or gsplat).
  3. Also try DA3 multi-view.
- **Success:** recovered camera poses within ~10 cm / 3° of the tape measurements, and fewer smears than T4.
- **Decision:** learned depth vs. bowl for the live pass. Run it with and without the extra overlap photos to learn how much camera overlap matters.

**T6: Realism gap with Difix/Fixer**
- **Goal:** see how far a one-step fixer gets from your rough renders before any fine-tuning.
- **Steps:**
  1. On a g6.xlarge with the PyTorch DLAMI, clone nv-tlabs/Difix3D and run `nvidia/difix` and `nvidia/difix_ref` on the T4/T5 renders. For `difix_ref`, use the nearest real photo as the reference.
  2. Also run Fixer's online mode in its Docker container.
  3. Score with a blind A/B on 20 frames (you + 2 friends), plus LPIPS against a real photo taken from a ladder at the chase pose if you can get one.
- **Success:** fixers remove seams and smears without inventing wrong objects.
- **Decision:** if out-of-the-box Difix is already "good enough" on bowl renders, Phase A can start before any custom training.

**T7: Refiner speed matrix**
- **Goal:** measure milliseconds per frame vs. resolution for the refiner.
- **Steps:**
  1. Benchmark Difix at 512×288, 768×432 and 1024×576 in FP16 with `torch.compile`, then with TensorRT via `torch-tensorrt` or ONNX→TRT.
  2. Run on L4, L40S and T4 (Wavelength g4dn.2xlarge).
  3. On the M4, run MPS FP16 for a reference.
- **Success:** ≤120 ms at ≥768×432 on L4 or T4.
- **Decision:** g6 vs. Wavelength, and how much to shrink for serving.

**T8: CARLA rig simulation**
- **Goal:** choose mount tilts, test sync tolerance and generate perfectly paired data.
- **Steps:**
  1. Run CARLA 0.9.x on a g6.xlarge with fisheye camera sensors at your Mustang coordinates (scale a sedan blueprint to 4.6 m length and ~1.33 m height).
  2. Sweep side tilt (30/45/60°) and front/rear tilt (15/25°), and render ground-truth chase views from a virtual camera.
  3. Inject 0/10/20/33 ms timestamp offsets, with and without ego-motion compensation.
  4. Run the T4 geometry pass and measure seam error.
- **Success:** a quantified coverage map per tilt, and seam error after compensation of ≤2 px at 720p.
- **Decision:** final mount angles, and a Jetson go/no-go.

**T9: Small public-data training loop**
- **Goal:** validate the (input, target) pair generator and fine-tuning before you install hardware.
- **Steps:**
  1. Process nuScenes-mini (10 scenes) with DriveStudio (OmniRe). Separately, run Instant NuRec if its license permits.
  2. Re-project nuScenes images into synthetic fisheye views at your mount poses. This is approximate, because the cameras are at different heights.
  3. Generate rough chase renders from past-only frames as inputs, and full-reconstruction chase renders cleaned by Difix as targets.
  4. Fine-tune Difix for ~2k steps and evaluate on 2 held-out scenes.
- **Success:** the fine-tuned model beats zero-shot Difix on held-out LPIPS/FID with no temporal flicker in 10 s rollouts.

**T10: First real drive**
- **Goal:** check calibration, timestamps and storage on real data, and get reconstruction quality on your own rig.
- **Steps:**
  1. Record 30 minutes with 4 cameras + GPS to the SSD (H.264 passthrough, ~20–30 Mbps total).
  2. Upload to S3, run Instant NuRec and DriveStudio, and render the chase views.
- **Success:** usable reconstructions out to ~30 m on ≥70% of clips.

**T11: Real-rig sync test**
- **Goal:** test seam errors under real motion.
- **Steps:**
  1. Drive past a row of poles at 15 and 35 mph.
  2. Compare seam alignment with and without timestamp-based ego-motion compensation.
- **Success:** no visible doubled poles after compensation. If they remain, look at hardware sync.

**T12: Distilled student on the Surface**
- **Goal:** answer "can anything realistic run fully on the Surface?"
- **Steps:**
  1. Distill the T9 teacher into 3 students (~10M, 30M and 60M parameters).
  2. Export via PNNX to ncnn and benchmark on the Surface at 512×288 and 640×360.
- **Success:** ≥12 fps sustained at ≤150 ms added latency, and a blind A/B preference over P1 of ≥70%.

## Risks, Unknowns and Decision Points

1. **Turnip ML compute (highest risk, test T0 first).** Evidence suggests Adreno GPU paths often lose to the CPU, and INT8 isn't accelerated upstream. If T0 fails, Phase B is dead for now, and the project becomes a cloud-first product with a geometry fallback.
2. **Cellular coverage and latency.** The ~1–2 Mbps uplink is fine, but p95 RTT spikes and dead zones decide user experience. Tesla itself ships roughly 0.5–1 s latency (The Next Web, citing TechRadar, says "about a second"; user reports summarized by Particle say "roughly a half-second"), so set your expectations accordingly, and make the rough-frame fallback seamless with a cross-fade, not a hard switch.
3. **Hallucination vs. truth.** A chase camera 9 m back and ~4 m up sees car roofs, the far sides of vehicles and areas behind obstacles that no camera on a low convertible observes. The refiner *will* invent content. Not a Tesla App makes the same point about Reality View ("not necessarily something the car understands"). Keep it a display, and consider tinting or desaturating regions where the validity mask is low.
4. **Low mount height and fisheye-only rig.** Instant NuRec's authors say such rigs need fine-tuning. Public datasets use roof-height pinhole cameras, so expect a domain gap that only your own 5–10 hours of driving will close.
5. **Licensing.**
   - Difix is non-commercial (fine for you, not for a product).
   - Waymo forbids using trained models "to assist in the operation of a vehicle," so avoid Waymo-trained weights in the car.
   - NVIDIA PhysicalAI-AV/NuRec ban derivatives and expire after 12 months, so use them for evaluation only.
   - Cosmos models (Open Model License) and VGGT-1B-Commercial are the cleanest foundations.
6. **Surface as a car computer.** It is detachable: calibration lives with the cameras, but the time base and VO restart on every re-dock. Thermal throttling in a Georgia summer cabin is untested; T0's sustained run approximates it. The USB hub is a single point of failure for both cameras and audio.
7. **Camera latency unknown.** No published UVC H.264 latency was found for these boards. Cheap IP cameras quote 250–800 ms (your note; not re-verified), so USB is the right default.
8. **Fast-moving research.** Instant NuRec, FlashRender and StreamSplat all appeared within the last ~4 months. Re-check for an open streaming feed-forward model with fisheye support before investing heavily in per-scene DriveStudio pipelines.

**Decision points in order:**
- After T0: Phase B go/no-go.
- After T1: carrier and region (us-east-1 vs. Wavelength).
- After T2: camera mode, or a GMSL reconsideration.
- After T4–T6: bowl vs. learned depth, and whether zero-shot Difix is enough for a Phase A demo.
- After T8/T11: final mount angles and Jetson no-go.
- After T9: commit to the training-pair pipeline and the route-memory build.

## Caveats

- Many sources are from November 2026 and describe a product only days old. The Tesla technical details rest on Musk's X posts as quoted by several outlets, not on Tesla engineering documentation.
- The ~20 TOPS figure, the distillation lineage and the training-data method for Reality View are not confirmed.
- The Turnip conformance claim for X1-85/X1-45 comes from a secondary wiki.
- Turnip/ncnn/IREE performance on your exact device is unmeasured, so all on-device FPS figures here are estimates.
- AWS spot prices change hourly; figures are late-2026 tracker snapshots.
- Latency, storage and cost numbers marked "est." are engineering estimates, not measurements.
</pasted_content id="e7a0">

 so this is research for the reality view feature im working on. what i'd like to start doing is the testing portion and write up a doc with the results of our testing. starting with the first test, can skip 1/2 for now as i don't have the hardware and its not important. for the rest of the tests, I can take pictures from .5 mode on my z flip and provide them to you as a proxy for what the cameras might see (right now have no extra hardware outside of the surface pro and this mac). i'd assume we'd create a new folder under the headunit folder to start on these items. the surface pro is undocked and next to me inside and on the network. if you have any questions before we start feel free to ask
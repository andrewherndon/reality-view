# Glossary

**Scene representation (the 3D "world")**
- **Mesh** — a 3D surface made of triangles (*faces*) joining points (*vertices*). Ours: one mesh per camera, built from its depth map.
- **Point cloud** — 3D points with colours, no surface between them.
- **Gaussian splats (3DGS)** — a scene stored as millions of small, soft, coloured blobs, optimised so they reproduce the photos.
- **Texture** — an image painted onto a mesh. **Projective texturing**: colouring the mesh by projecting the real photos onto it (our "Textured" mode).
- **Bowl** — the classic surround-view shape (flat ground disk + a wall around the car) that camera images are projected onto.

**Cameras and geometry**
- **Intrinsics** — a camera's lens properties: focal length, image centre, distortion (fisheye).
- **Extrinsics / pose** — where a camera is and which way it points. **Calibration** measures both.
- **Depth map** — per-pixel distance from a camera. **Metric** depth is in metres (DA3 gives this).
- **Virtual camera / novel view** — a viewpoint no real camera occupied (the chase camera). **Novel view synthesis (NVS)**: making images from such viewpoints.
- **Occlusion** — something hidden behind something else. **Disocclusion** — areas revealed when the viewpoint moves (they become holes).
- **Validity mask** — per pixel: is there real data here or not.

**Rendering**
- **Render / rendered frame** — the 2D image drawn from the 3D scene for one camera position. What we'd "clean up" is the frame, not the mesh.
- **Geometry pass** — that drawing step with no ML: fast, exact, but shows every hole and seam.
- **Baking** — computing something expensive once and storing it in the scene (e.g. improved textures), so the live render stays cheap.
- **Lifting** — turning 2D pixels plus a depth into 3D points/mesh (E1).

**Generative / ML**
- **Diffusion model** — makes images by removing noise step by step. **Steps (NFE)** — how many passes; cost scales with it.
- **Distilled / one-step model** — a diffusion model compressed to 1–4 steps (Difix, SDXL-Turbo).
- **img2img** — regenerating from an existing image. **Strength** — how much it may change (0 = keep, 1 = ignore input).
- **Inpainting** — filling a masked region of an image. **Outpainting** — extending past its borders.
- **Refiner / fixer** — an image-to-image model that cleans up renders (Difix). **Pixel-aligned**: output pixels stay where the input's were, so the geometry stays true.
- **Super-resolution / upscaling** — adding resolution/sharpness; no new content.
- **Hallucination** — plausible content that isn't actually there.
- **Fine-tuning** — further training a model on your own data. **Distillation** — training a small fast *student* to copy a big slow *teacher*.
- **Domain gap** — the difference between what a model was trained on and what you give it.

**Real-time**
- **Latency** — delay from camera capture to pixels on screen (ms). **Throughput** — frames per second. A model can have good fps and still too much latency.
- **Temporal stability / flicker** — whether consecutive frames agree; per-frame generative models flicker unless built against it.

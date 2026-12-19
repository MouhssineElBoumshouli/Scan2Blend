# Scan-to-Editable-Blender (CNN Class Project) — Unified Strategy & Architecture Blueprint

> **Collaborating Perspectives Synthesized:**
> - **Gemini 4 Neon** — Orchestration, `wrong-nebula/sculta` source verification & synthesis
> - **Claude Opus 5.5** — CNN research rigor, prior-art literature, multi-family CNN benchmark & evaluation protocol
> - **GPT-6.3 Astra (medium)** — End-to-end systems engineering, `model.json` IR, tensor contracts, Blender `bpy` compiler & compute budget
> - **Gemini 4 Carbon** — Prior-art audit, fatal pitfall analysis, Sim-to-Real scan corruptor & live demo design

---

## 1. The Core Problem & Why Existing Tools Fall Short

Standard 3D scanning apps (Polycam, KIRI Engine, iPhone LiDAR, photogrammetry/COLMAP, 3DGS/NeuS) output **dense, uneditable "triangle soup"**: 100k+ chaotic triangles, melted edges, missing bottoms where objects sat on a table, and zero knowledge of holes, walls, bevels, or separate parts. Even auto-retopology tools (Quad Remesher, QuadriFlow, MeshAnything V2) only turn a dead triangle blob into a slightly prettier dead polygon blob—you still cannot drag a slider to widen a box, move a divider, thicken a handle, or resize a bolt hole from `8 mm` to `12 mm`.

### Closest Existing Research & Open-Source Repos

| Paradigm | Key Prior Art / Repos | What They Do | Gap You Can Exploit |
| :--- | :--- | :--- | :--- |
| **Procedural Blender Inference** | **GeoCode** (Pearl et al., CVPR '23); **PyTorchGeoNodes** (`vevenom/pytorchgeonodes`) | Predicts parameters of hand-coded **Blender Geometry Nodes** from point clouds/sketches (DGCNN/VGG). | Closest direct ancestor! Still lacks real tabletop scan corruption, multi-CNN ablations, CAD `.step` output, and fast non-Blender synthetic generation. |
| **Point Cloud → CAD / Code** | **SPFN** (CVPR '19), **ParSeNet** (ECCV '20), **HPNet** (ICCV '21), **Point2Cyl** (CVPR '22), **Point2CAD** (`prs-eth/point2cad`, CVPR '24), **CAD-Recode** (`filaPro/cad-recode`, ICCV '25), **Mesh2CAD** (`emirmrkaljevic/mesh2cad`) | Segments point clouds into analytic primitives (planes, cylinders, cones, spheres, tori), sketch+extrude trees, or CadQuery Python code. | **Two huge gaps:** (1) `CAD-Recode` uses a 1.5B LLM (not a CNN—weak fit for a CNN class); (2) CadQuery/STEP imports into Blender as **static tessellated triangles**, losing all parametric sliders ("The Blender Parametric Cliff"). |
| **3D Part Segmentation** | **MeshCNN** (`ranahanocka/MeshCNN`), **DGCNN**, **PartField** (`nv-tlabs/PartField`), **SAMPart3D** (`Pointcept/SAMPart3D`), **HoloPart** (`VAST-AI-Research/HoloPart`) | Splits a raw mesh into separate semantic parts (and completes occluded parts in HoloPart). | Parts remain **non-parametric static meshes**—great for moving/deleting a part, but no dimensional sliders or clean modifiers. |
| **Neural Auto-Retopology** | **MeshAnything V2** (`buaacyw/MeshAnythingV2`), **BPT** (`Tencent-Hunyuan/bpt`), **QuadriFlow** | Generates low-poly artist-style triangle/quad meshes. | Autoregressive transformers (not CNNs); zero semantic or parametric editability. |
| **Scan-to-CAD Retrieval** | **Scan2CAD** (`skanti/Scan2CAD`) | Uses a 3D CNN to retrieve & align the closest existing ShapeNet mesh. | Only retrieves pre-existing catalog items; cannot reconstruct novel dimensions. |

**Bottom Line:** Nobody has closed the loop from **messy real-world tabletop scans → CNN-driven inverse parametric reconstruction → live, slider-editable Blender `.blend` + exact `.step` CAD** using `sculta` as the millisecond synthetic factory & CAD kernel.

---

## 2. Verified Role of `wrong-nebula/sculta` (What It Can & Cannot Do)

Direct inspection of `https://github.com/wrong-nebula/sculta` confirmed four critical facts:

1. **What `sculta` IS (Huge Advantage):**
   - A **~1.7 MB native / ~0.8 MB WASM pure-Rust headless modeling kernel** evaluating declarative `Sculta-Pipe` scripts (`box | bevel | shell | cut` with semantic selectors like `top_rim`, `vertical`, `sides`) in **~4–15 ms** on CPU with zero GPU.
   - **`crates/sculta-cad/src/params.rs` already implements machine-readable JSON `ParamSchema` extraction** from top-level scalar annotations (`width = 60.0 # [20..120, step=1] mm: Outer width`) plus bounded override re-evaluation!
   - **`sandbox/sculta.py` already provides a zero-dependency Python wrapper** ready for Google Colab, Linux, macOS, and Windows.
   - Supports watertight `.glb`, `.obj`, `.stl`, `.3mf`, analytic B-Rep `.step`, `sculta inspect` (planes, bores/bosses, symmetry, wall thickness), `remesh` (all-quad voxel remesher), and `decimate`.
2. **What `sculta` IS NOT (Critical Gotcha!):**
   - It is a **forward, non-differentiable** modeling engine—not a 3D scanner or neural network.
   - **`bin/blend-bridge.mjs` ONLY imports a baked `.glb` into Blender** (`bpy.ops.import_scene.gltf` → `save_as_mainfile`). If you stop at Sculta's built-in `.blend` export, your output in Blender is a static mesh with **zero sliders or modifiers**.

### How We Leverage `sculta` Properly (3 Roles)
1. **Millisecond Synthetic Training Data Factory:** Generate **10,000–50,000+ procedurally randomized parametric objects** with exact ground-truth parameters, part meshes, and analytic surface labels in minutes on a laptop CPU—no Blender headless bottleneck, no GPU needed for data generation.
2. **Post-CNN Geometric Refinement & CAD Compiler:** Use Sculta's ~10 ms rebuilds for **analysis-by-synthesis refinement** (polishing CNN-predicted parameters against the raw scan) and 1-click watertight `.step` / `.3mf` export.
3. **Optional Live Blender Add-on Backend:** A tiny Blender N-panel add-on can invoke `sculta` in ~10 ms whenever a user drags a slider, bypassing Blender's brittle mesh Booleans when desired.

---

## 3. Recommended Unified System Architecture

The winning design (unanimously endorsed across Opus, Astra, and Carbon) is **CNN-Driven Inverse Parametric Compilation** around a shared typed Intermediate Representation (`model.json`):

```text
   Real-World Capture (Phone Polycam / KIRI Engine / LiDAR / COLMAP -> .ply/.obj/.glb)
                                        │
                                        ▼
               [1] Preprocess & Canonicalize (Open3D + NumPy)
                   • RANSAC tabletop plane removal (aligns table normal -> +Z)
                   • Outlier denoising + bounding-box normalization (save metric scale s_mm)
                   • XY PCA + orientation canonicalization (preserve raw scan branch!)
                                        │
                  ┌─────────────────────┴─────────────────────┐
                  ▼                                           ▼
     [2A] 2.5D Multi-View Geometric CNN          [2B] 3D Volumetric CNN / DGCNN
     • 6 orthographic views (128×128)            • 64³ 3D Conv3d U-Net (pure PyTorch,
       with [Depth, Normals, Validity,             Windows-safe!) OR DGCNN (PyG)
       Curvature] channels (RGB-free!)           • Amodal completion of missing bottom
     • Shared ResNet-18 / ConvNeXt-T             • Per-voxel/point primitive + part seg
     • 2D U-Net part/hole/crease decoder         • Family + parameter regression heads
                  └─────────────────────┬─────────────────────┘
                                        ▼
               [3] Multi-Task Predictions (H1–H4)
                   • H1: Object Family / Template Class (Cross-Entropy)
                   • H2: Normalized Continuous Parameters + Feature Presence (SmoothL1 + BCE)
                   • H3: Per-Pixel / Per-Point Primitive & Part Masks (CE + Dice)
                   • H4 (Optional): Sharp Edge / Crease Map
                                        │
                                        ▼
               [4] Analysis-by-Synthesis Geometric Refinement (~0.5–2 s)
                   • Constrained SciPy least_squares / Nelder-Mead / PyTorch SDF snap
                   • Locks predicted hole radii, wall thickness & widths to raw scan (<1 mm)
                                        │
                                        ▼
               [5] Validated Parametric IR (`model.json` + `Sculta-Pipe`)
                          ┌─────────────┴─────────────┐
                          ▼                           ▼
              [6A] Sculta Compiler         [6B] Native Blender `bpy` Compiler
              • Exact `.step` (B-Rep)      • Semantic Collections (Body, Dividers, Cutters)
              • Watertight `.3mf` / `.glb` • Non-Destructive Modifiers (Solidify, Boolean, Bevel)
              • `sculta inspect` metrics   • Live Geometry Nodes Sliders (60 FPS, zero-addon!)
                                           • Ghost Overlay of Raw Scan + Applied Edit Copy
```

### Why This Architecture Aces a CNN Class Rubric
- **Zero LLM shortcuts:** 100% genuine student-trained Convolutional Neural Networks.
- **Controlled Multi-CNN Comparison (Professor Favorite):** Keep the exact same dataset, canonicalization, and output IR, and benchmark **2–3 convolutional architectures head-to-head**:
  1. **Multi-View 2D Geometric CNN** (Shared ResNet-18 / ConvNeXt-T on 6 orthographic `[Depth, Normals, Validity, Curvature]` views — `[B, 6, C, 128, 128]`).
  2. **3D Volumetric CNN (`nn.Conv3d` 3D U-Net at $64^3$)** — pure PyTorch (avoids Windows C++ `MinkowskiEngine` build failures!) that naturally performs **amodal bottom completion** of missing tabletop undersides.
  3. **Optional 3rd Branch: DGCNN (EdgeConv)** via `torch_geometric` for graph convolution on 3D point clouds.
- **Rich CNN Diagnostics & Ablations:**
  - Grad-CAM & feature-map visualizations showing conv filters locking onto cylindrical bores, sharp corners, and wall edges.
  - Receptive-field / resolution ablations (1-view vs. 6-view; Depth-only vs. Depth+Normals+Curvature; $32^3$ vs. $64^3$ voxels; $k \in \{10, 20, 40\}$).
  - **Sim-to-Real Ablation:** Clean synthetic training vs. **"Virtual Bad Scanner" Corruptor** training evaluated on 10–20 real phone-scanned physical objects.
  - **CNN-Only vs. CNN + Refinement vs. Random-Start Refinement.**
  - **Automated Blender Editability Metric:** Automatically reopen every generated `.blend` file headlessly, perturb predicted sliders by $\pm 20\%$, and verify watertight manifold rebuild rate (static meshes score `0%`; your pipeline targets `>95%`).

---

## 4. Closing the Sim-to-Real Gap ("Virtual Bad Scanner" Corruptor)

Training on clean `sculta` meshes fails immediately on real phone scans. Your synthetic generator should simulate real tabletop capture artifacts using **Open3D `RaycastingScene`** (not just clean renders):
1. **Upper-hemisphere camera arcs only** ($10^\circ\text{–}75^\circ$ elevation) so the bottom face is genuinely missing.
2. **Simulated desk plane bleed** near $z = 0$ + partial cavity fill inside deep holes/mugs.
3. **Edge melting:** Run `sculta` `remesh` + Taubin smoothing at random coarse voxel sizes so crisp $90^\circ$ CAD corners round off like real Polycam/KIRI scans.
4. **Noise & occlusion:** Distance-dependent depth noise, random spherical dropout patches (10–25% missing surface), slight pose tilt ($\pm 10^\circ$), and random scale.
5. **Strict Train/Val/Test Split by Underlying Object** before scan augmentation to prevent leakage.

---

## 5. Making the Output *Genuinely Modifiable* in Blender

We bypass `sculta`'s baked GLB bridge (`bin/blend-bridge.mjs`) with a dedicated headless `bpy` script (`build_blend.py`):

```bash
blender --background --factory-startup --python-exit-code 1 --python build_blend.py -- model.json output.blend
```

Each generated `.blend` file contains:
1. **Clean Semantic Collections & Pivots:**
   - `Controls/Controller` (custom properties + drivers linking all dependent parts)
   - `Parts/` (separate named objects: `Outer_Shell`, `Divider_01`, `Handle`, etc.)
   - `Cutters/` (named non-renderable Boolean cutters: `Hole_01`, `Slot_01`)
   - `Reference/Original_Scan` (semi-transparent ghost wireframe overlay proving sub-millimeter fit!)
   - `Editable_Copy/Applied_Mesh` (baked, clean-topology, auto-UV-unwrapped copy ready for freeform sculpting/texturing)
2. **Live Parametric Controls (Two Complementary Modes):**
   - **Native Mode (Zero Add-on Required):** Geometry Nodes modifier group + native Blender modifiers (`Solidify`, `Boolean`, `Bevel`, `Array`, `Mirror`) exposing live 60 FPS sliders (`Width_mm`, `Wall_Thickness_mm`, `Corner_Radius_mm`, `Hole_Diameter_mm`) in Blender's standard Modifier panel.
   - **Bonus Power Mode (~80-line Blender Add-on):** N-panel sidebar that re-runs `sculta` CLI in ~12 ms on slider drag and includes a **1-Click Export `.STEP` / `.3MF`** button.

---

## 6. Selected Direction (Option B: Universal Any-Object CNN) & Compute Budget

### Chosen Architecture: Universal Category-Free Multi-Part Decomposition
Rather than locking v1 to 3 fixed object templates, the project uses **Option B (Universal Any-Object CNN)**:
- **Universal Parametric IR (`src/scan2blend/schema.py`):** Represents *any* 3D object as a multi-part assembly of editable geometric primitives (`box`, `cylinder`, `cone`, `sphere` + optional hollow `shell_t` and `bevel_w`), subtractive Boolean cutters (`cylinder` bores, `box` slots), and `freeform` curved/organic sub-parts.
- **Universal Synthetic Factory (`src/scan2blend/assembly_generator.py`):** Generates thousands of random connected multi-part 3D assemblies in `sculta` so the CNN learns universal geometry (part boundaries, primitive classes, cutouts, sharp edges, and missing-bottom completion) and generalizes to unseen real-world object categories.
- **Native Blender 5.3 Compiler (`blender_scripts/build_blend.py`):** Compiles geometric parts into live millimeter **Geometry Nodes** sliders + `SOLIDIFY`/`BOOLEAN`/`BEVEL` modifiers, and curved/organic parts into clean all-quad meshes with `SUBSURF` + `LATTICE` cage deformers.

### Local Hardware & Google Colab Split (Verified Machine Specs)
- **Local Machine:** NVIDIA RTX 3050 Laptop GPU (4 GB VRAM), Python 3.11.9, **Blender 5.3.1**, native **`sculta 0.4.7`** — used for synthetic dataset generation, rapid debugging, live inference (~1–2 s), and native `.blend` compilation & verification.
- **Google Colab Pro (T4 16 GB / L4 24 GB):** Used for full 2D Multi-View CNN and 3D `Conv3d` U-Net training runs on 10k–15k simulated scans.

| Task | Environment | Estimated Time / Footprint |
| :--- | :--- | :--- |
| Synthetic generation (1k pilot → 15k full) | Laptop CPU (`sculta` + Open3D) | 10 min pilot / ~1–2 hrs full (~5.9 GB uncompressed; compress or augment online) |
| Multi-View 2D CNN (ResNet-18, 20–30 epochs) | Colab T4/L4 GPU | 30 min – 2 hrs |
| 3D Volumetric CNN (`Conv3d` $64^3$ U-Net) | Colab T4/L4 GPU | 1 – 4 hrs |
| End-to-End Inference + Refinement + `.blend` | Laptop CPU/GPU | **~2 – 15 seconds** per scan |

### Phased Roadmap (6–10 Weeks)
- **Phase 1 (Weeks 1–2): Vertical Slice.** Lock `model.json` schema for 1–3 object families; write `Sculta-Pipe` templates + `build_blend.py` (with live Geometry Nodes sliders); verify round-trip (`model.json` → Sculta mesh + editable `.blend`).
- **Phase 2 (Weeks 2–4): Dataset Factory & First Working CNN.** Build Open3D "Virtual Bad Scanner" corruptor; generate 1k pilot → 15k full dataset; train Multi-View 2D Geometric CNN (`Conv2d`) baseline with parameter + presence + segmentation heads.
- **Phase 3 (Weeks 4–6): 2nd CNN Architecture + Refinement + Automation.** Train 3D `Conv3d` U-Net (amodal completion + parameters) and/or DGCNN; add SciPy / Sculta analysis-by-synthesis metric refinement; automate headless `.blend` editability tests.
- **Phase 4 (Weeks 6–8): Real Scans, Ablations & Killer Live Demo.** Scan 10–20 real physical objects via Polycam/KIRI (`.ply`/`.obj`), measure with calipers, run full Sim-to-Real & architecture ablations, and polish the 3-minute live Blender demo.

---

## 7. The 3-Minute Live Demo Flow
1. **0:00–0:35 (The Pain):** Hold up a real physical object (e.g., desk organizer or mounting bracket), open its raw phone scan in Blender Wireframe Mode—show the 95k-triangle soup, melted edges, and missing underside.
2. **0:35–1:25 (The CNN Science):** Run inference live (~2s). Display the 6 geometric input views, live **Grad-CAM & primitive segmentation masks** (walls/holes/bevels glowing in distinct colors), and the `Conv3d` **amodally completed bottom**.
3. **1:25–2:25 (The Blender Reveal):** Show the reconstructed model overlaid on a semi-transparent ghost of the raw scan, then **drag live Blender sliders at 60 FPS** (widen the body, resize a hole from `8 mm` → `12 mm`, move a divider, sharpen bevels) with zero broken topology.
4. **2:25–3:00 (CAD Export + Ablations):** 1-click export to watertight `.step`/`.3mf` via `sculta` (~12 ms), ending on one crisp slide of your `2D vs 3D CNN` and `Clean vs Sim-to-Real Corruptor` ablation table.

# Scan2Blend

Scan2Blend aims to turn a scan of an arbitrary object into an editable Blender 5.3 `.blend` project and a `.step` CAD model. The long-term goal is a CNN-driven pipeline with live slider controls for editing the reconstructed parts.

## Use the app

Double-click `Scan2Blend.bat`. It opens a page in your browser that runs only on this computer and needs no internet.

1. Drop in a phone scan (`.glb`, `.obj`, `.ply`, or a `.zip` holding one).
2. See what the CNN finds, then the separate parts.
3. Click **Open in Blender** to edit each part.

It needs the Setup below, Blender 5.3, and the trained model at `outputs/trained_checkpoints/voxel_3d/best.pt` (not stored in Git). Results are kept in `outputs/app/`; delete a folder there to remove a scan from the list.

## Setup

Install native `sculta` and Blender 5.3, then create the Python environment and install project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Phase 1: end-to-end demo

```powershell
.\.venv\Scripts\python.exe scripts\run_phase1_demo.py
```

## Phase 2: dataset pilot

```powershell
.\.venv\Scripts\python.exe scripts\build_dataset.py --out data/pilot_100 --num 100 --mode corrupted
.\.venv\Scripts\python.exe scripts\visualize_dataset_sample.py --npz data/pilot_100/train/obj_01000.npz
```

The visualizer writes a five-row diagnostic PNG beside the sample unless `--out` specifies another path.

## Layout

```text
blender_scripts/   Blender build and editability utilities
data/              Generated dataset and manifests
scripts/           Phase demos, dataset builder, and sample visualizer
src/scan2blend/    Pipeline, geometry, tensor, and export modules
requirements.txt   Python dependencies
```

## Tensor contract

| Key | Shape and meaning |
| --- | --- |
| `mv_input` | `(6, 6, H, W)` float16; views `+X, -X, +Y, -Y, +Z, -Z`; channels depth, Nx, Ny, Nz, validity, curvature |
| `mv_target_prim` | `(6, H, W)` uint8 primitive labels: 0 background, 1 box, 2 cylinder, 3 cone, 4 sphere, 5 freeform, 6 cutout bore |
| `mv_target_part` | `(6, H, W)` uint8 part instance IDs, 0 through K |
| `vox_input` | `(4, G, G, G)` float16; channel 0 is partial scan occupancy |
| `vox_target_occ` | `(G, G, G)` uint8 complete amodal solid occupancy |
| `vox_target_prim` | `(G, G, G)` uint8 voxel primitive labels |

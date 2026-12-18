# Scan2Blend

Scan2Blend aims to turn a scan of an arbitrary object into an editable Blender 5.3 `.blend` project and a `.step` CAD model. The long-term goal is a CNN-driven pipeline with live slider controls for editing the reconstructed parts.

## Use the app

Run `Scan2Blend-Setup.exe`. It needs Windows 10 or 11 (64-bit), no administrator password, and no graphics card. Install [Blender 5.3](https://www.blender.org/download/) as well; it is free.

1. Drop in a phone scan (`.glb`, `.obj`, `.ply`, or a `.zip` holding one).
2. See what the CNN finds, then the separate parts.
3. Click **Open in Blender** to edit each part, or **Export .blend** to save the file and take it to another computer.

Everything runs on your own computer, without internet. Your objects are kept in `%LOCALAPPDATA%\Scan2Blend\objects`, and stay there if you uninstall the app.

The installer is not signed, so Windows may show "Windows protected your PC". Click **More info**, then **Run anyway**.

### Run it from this folder

Follow the Setup below, put the trained model at `outputs/trained_checkpoints/voxel_3d/best.pt` (it is not stored in Git), then double-click `Scan2Blend.bat`. Objects are kept in `outputs/app/`.

### Build the installer

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

This needs [uv](https://docs.astral.sh/uv/), the trained model, and the four sample objects in `outputs/app/`. It writes `dist\Scan2Blend-Setup.exe`.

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
app/               The Scan2Blend app: window, local server, and page
blender_scripts/   Blender build and editability utilities
data/              Generated dataset and manifests
packaging/         Recipes for the Windows installer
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

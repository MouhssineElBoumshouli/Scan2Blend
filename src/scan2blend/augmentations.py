"""Physics-consistent 2D Multi-View + 3D Volumetric Data Augmentation for Scan2Blend.

Applies exact D4 symmetries (90/180/270 deg Z-rotations + X-mirror = 8x exact
geometric multiplier) plus realistic scan-robustness corruptions (random 2D/3D
cutout occlusions, depth & normal jitter, and bottom-view dropout) while keeping
the 6 orthographic views, surface normal vectors, 3D voxel grids, and pixel/voxel
ground-truth masks 100% physically aligned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class AugmentationConfig:
    """Knobs for on-the-fly CNN training data augmentation."""

    enable_z_rot90: bool = True
    enable_x_flip: bool = True
    depth_noise_std: float = 0.012
    depth_scale_jitter: float = 0.05
    normal_noise_std: float = 0.04
    cutout_2d_prob: float = 0.65
    cutout_2d_max_holes: int = 2
    cutout_3d_prob: float = 0.55
    cutout_3d_max_boxes: int = 2
    drop_bottom_view_prob: float = 0.35
    drop_random_side_view_prob: float = 0.15


def _rot90_z_once_mv(mv: np.ndarray, is_input: bool) -> np.ndarray:
    """Rotate 6-view tensor by +90 deg CCW around +Z: (x, y, z) -> (-y, x, z)."""
    # View permutation: -Y(3)->+X(0), +Y(2)->-X(1), +X(0)->+Y(2), -X(1)->-Y(3)
    perm = [3, 2, 0, 1, 4, 5]
    out = mv[perm].copy()
    out[4] = np.rot90(out[4], k=1, axes=(-2, -1))
    out[5] = np.rot90(out[5], k=-1, axes=(-2, -1))
    if is_input:
        # Rotate surface normals (Nx, Ny) -> (-Ny, Nx) across all 6 views
        nx = out[:, 1].copy()
        ny = out[:, 2].copy()
        out[:, 1] = -ny
        out[:, 2] = nx
    return out


def _rot90_z_once_vox(vox: np.ndarray, is_input: bool) -> np.ndarray:
    """Rotate 3D voxel tensor `(..., X, Y, Z)` by +90 deg CCW around +Z."""
    out = np.rot90(vox, k=1, axes=(-3, -2)).copy()
    if is_input:
        nx = out[1].copy()
        ny = out[2].copy()
        out[1] = -ny
        out[2] = nx
    return out


def _flip_x_mv(mv: np.ndarray, is_input: bool) -> np.ndarray:
    """Mirror 6-view tensor across X=0: (x, y, z) -> (-x, y, z)."""
    # Swap +X(0) <-> -X(1) and horizontally flip every view
    perm = [1, 0, 2, 3, 4, 5]
    out = np.flip(mv[perm], axis=-1).copy()
    if is_input:
        out[:, 1] = -out[:, 1]  # Negate Nx
    return out


def _flip_x_vox(vox: np.ndarray, is_input: bool) -> np.ndarray:
    """Mirror 3D voxel tensor `(..., X, Y, Z)` across X=0."""
    out = np.flip(vox, axis=-3).copy()
    if is_input:
        out[1] = -out[1]  # Negate Nx
    return out


def apply_d4_symmetry(
    sample: dict[str, np.ndarray],
    *,
    rot_k: int = 0,
    flip_x: bool = False,
) -> dict[str, np.ndarray]:
    """Apply an exact 3D D4 symmetry (k*90 deg Z-rotation + optional X-mirror) to all tensors."""
    out = {k: v.copy() for k, v in sample.items()}
    k_steps = rot_k % 4

    for _ in range(k_steps):
        if "mv_input" in out:
            out["mv_input"] = _rot90_z_once_mv(out["mv_input"], is_input=True)
        if "mv_target_prim" in out:
            out["mv_target_prim"] = _rot90_z_once_mv(out["mv_target_prim"], is_input=False)
        if "mv_target_part" in out:
            out["mv_target_part"] = _rot90_z_once_mv(out["mv_target_part"], is_input=False)
        if "vox_input" in out:
            out["vox_input"] = _rot90_z_once_vox(out["vox_input"], is_input=True)
        if "vox_target_occ" in out:
            out["vox_target_occ"] = _rot90_z_once_vox(out["vox_target_occ"], is_input=False)
        if "vox_target_prim" in out:
            out["vox_target_prim"] = _rot90_z_once_vox(out["vox_target_prim"], is_input=False)
        if "vox_target_part" in out:
            out["vox_target_part"] = _rot90_z_once_vox(out["vox_target_part"], is_input=False)

    if flip_x:
        if "mv_input" in out:
            out["mv_input"] = _flip_x_mv(out["mv_input"], is_input=True)
        if "mv_target_prim" in out:
            out["mv_target_prim"] = _flip_x_mv(out["mv_target_prim"], is_input=False)
        if "mv_target_part" in out:
            out["mv_target_part"] = _flip_x_mv(out["mv_target_part"], is_input=False)
        if "vox_input" in out:
            out["vox_input"] = _flip_x_vox(out["vox_input"], is_input=True)
        if "vox_target_occ" in out:
            out["vox_target_occ"] = _flip_x_vox(out["vox_target_occ"], is_input=False)
        if "vox_target_prim" in out:
            out["vox_target_prim"] = _flip_x_vox(out["vox_target_prim"], is_input=False)
        if "vox_target_part" in out:
            out["vox_target_part"] = _flip_x_vox(out["vox_target_part"], is_input=False)

    return out


def augment_training_sample(
    sample: dict[str, np.ndarray],
    *,
    rng: np.random.Generator | None = None,
    cfg: AugmentationConfig | None = None,
) -> dict[str, np.ndarray]:
    """Apply full physics-consistent geometric + scan-noise augmentation on the fly.

    Expects a dict containing any subset of `mv_input`, `mv_target_prim`,
    `mv_target_part`, `vox_input`, `vox_target_occ`, `vox_target_prim`,
    `vox_target_part`. Ground-truth targets are only modified by exact rigid
    symmetries — NEVER corrupted by input noise/cutouts!
    """
    rng = rng or np.random.default_rng()
    cfg = cfg or AugmentationConfig()

    # 1. Exact D4 3D geometric symmetry (up to 8x multiplier)
    rot_k = int(rng.integers(0, 4)) if cfg.enable_z_rot90 else 0
    flip_x = bool(rng.random() < 0.5) if cfg.enable_x_flip else False
    out = apply_d4_symmetry(sample, rot_k=rot_k, flip_x=flip_x)

    # 2. Multi-view input scan-robustness augmentations (leave GT masks untouched!)
    if "mv_input" in out:
        mv = out["mv_input"].astype(np.float32)
        valid = mv[:, 4] > 0.5
        _, _, h, w = mv.shape

        # Depth jitter + subtle depth scale shift on valid pixels
        if cfg.depth_noise_std > 0.0:
            scale = float(rng.uniform(1.0 - cfg.depth_scale_jitter, 1.0 + cfg.depth_scale_jitter))
            noise = rng.normal(0.0, cfg.depth_noise_std, size=(6, h, w)).astype(np.float32)
            mv[:, 0] = np.where(valid, np.clip(mv[:, 0] * scale + noise, 0.0, 1.0), 0.0)

        # Normal angular perturbation + re-normalization on valid pixels
        if cfg.normal_noise_std > 0.0:
            n_noise = rng.normal(0.0, cfg.normal_noise_std, size=(6, 3, h, w)).astype(np.float32)
            normals = mv[:, 1:4] + n_noise
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = normals / np.maximum(norms, 1e-6)
            mv[:, 1:4] = np.where(valid[:, None, :, :], normals, 0.0)

        # Random 2D rectangular cutout occlusions (simulates missing scan patches)
        if cfg.cutout_2d_prob > 0.0 and rng.random() < cfg.cutout_2d_prob:
            n_holes = int(rng.integers(1, cfg.cutout_2d_max_holes + 1))
            for _ in range(n_holes):
                v_i = int(rng.integers(0, 6))
                ch = int(rng.integers(max(6, h // 16), max(8, h // 5)))
                cw = int(rng.integers(max(6, w // 16), max(8, w // 5)))
                r0 = int(rng.integers(0, max(1, h - ch)))
                c0 = int(rng.integers(0, max(1, w - cw)))
                mv[v_i, :, r0 : r0 + ch, c0 : c0 + cw] = 0.0

        # Occasional bottom-view (-Z) dropout so CNN never relies on bottom views
        if cfg.drop_bottom_view_prob > 0.0 and rng.random() < cfg.drop_bottom_view_prob:
            mv[5] = 0.0

        # Occasional random side-view dropout (teaches cross-view fusion!)
        if cfg.drop_random_side_view_prob > 0.0 and rng.random() < cfg.drop_random_side_view_prob:
            drop_v = int(rng.integers(0, 4))
            mv[drop_v] = 0.0

        out["mv_input"] = mv.astype(sample["mv_input"].dtype)

    # 3. 3D voxel input scan-robustness augmentations (leave amodal GT untouched!)
    if "vox_input" in out:
        vox = out["vox_input"].astype(np.float32)
        occ = vox[0] > 0.5
        g = vox.shape[1]

        # Normal noise on occupied input voxels
        if cfg.normal_noise_std > 0.0 and np.any(occ):
            n_noise = rng.normal(0.0, cfg.normal_noise_std, size=(3, g, g, g)).astype(np.float32)
            vn = vox[1:4] + n_noise
            vnorm = np.linalg.norm(vn, axis=0, keepdims=True)
            vn = vn / np.maximum(vnorm, 1e-6)
            vox[1:4] = np.where(occ[None, ...], vn, 0.0)

        # Random 3D cubic occlusion cutouts (teaches amodal completion!)
        if cfg.cutout_3d_prob > 0.0 and rng.random() < cfg.cutout_3d_prob:
            n_boxes = int(rng.integers(1, cfg.cutout_3d_max_boxes + 1))
            for _ in range(n_boxes):
                sz = int(rng.integers(max(4, g // 12), max(6, g // 4)))
                x0 = int(rng.integers(0, max(1, g - sz)))
                y0 = int(rng.integers(0, max(1, g - sz)))
                z0 = int(rng.integers(0, max(1, g - sz)))
                vox[:, x0 : x0 + sz, y0 : y0 + sz, z0 : z0 + sz] = 0.0

        out["vox_input"] = vox.astype(sample["vox_input"].dtype)

    return out


def summarize_augmentation_multiplier(
    num_unique_objects: int,
    scans_per_object: int,
    cfg: AugmentationConfig | None = None,
) -> dict[str, Any]:
    """Report effective dataset diversity for class reports and training logs."""
    cfg = cfg or AugmentationConfig()
    d4_factor = (4 if cfg.enable_z_rot90 else 1) * (2 if cfg.enable_x_flip else 1)
    offline_scans = num_unique_objects * scans_per_object
    return {
        "unique_objects": num_unique_objects,
        "scans_per_object": scans_per_object,
        "offline_saved_scans": offline_scans,
        "exact_d4_symmetry_multiplier": d4_factor,
        "effective_symmetric_views": offline_scans * d4_factor,
        "online_continuous_noise_and_cutout": True,
    }

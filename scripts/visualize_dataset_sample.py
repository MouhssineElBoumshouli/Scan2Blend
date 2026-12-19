"""Render a compact diagnostic sheet for one Scan2Blend dataset sample."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

VIEWS = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
CHANNELS = ["Depth", "Nx", "Ny", "Nz", "Validity", "Curvature"]
CLASS_NAMES = ["bg", "box", "cyl", "cone", "sphere", "freeform", "cutout_bore"]
COLORS = ["#202b37", "#e76f51", "#f4a261", "#e9c46a", "#2a9d8f", "#577590", "#bc6c25"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, type=Path, help="Sample .npz file")
    parser.add_argument("--out", type=Path, help="Output PNG (default: <sample>_diagnostic.png)")
    args = parser.parse_args()
    out = args.out or args.npz.with_name(f"{args.npz.stem}_diagnostic.png")

    with np.load(args.npz) as sample:
        mv = sample["mv_input"].astype(np.float32)
        prim = sample["mv_target_prim"]
        part = sample["mv_target_part"]
        vox = sample["vox_input"]
        occ = sample["vox_target_occ"]
        vox_prim = sample["vox_target_prim"]

    if mv.ndim != 4 or mv.shape[:2] != (6, 6):
        raise ValueError(f"mv_input must have shape (6, 6, H, W); got {mv.shape}")
    fig, axes = plt.subplots(5, 6, figsize=(18, 15), facecolor="#17212b")
    fig.subplots_adjust(left=.08, right=.99, top=.94, bottom=.09, hspace=.35, wspace=.12)
    fig.suptitle(f"Scan2Blend sample diagnostic — {args.npz.name}", color="white", fontsize=16)
    for ax in axes.flat:
        ax.set_facecolor("#202b37")
        ax.set_xticks([])
        ax.set_yticks([])
    row_titles = ["Depth", "Surface normals RGB", "Edge / curvature", "Primitive class GT", "Part instances / voxel slices"]
    for row, title in enumerate(row_titles):
        axes[row, 0].set_ylabel(title, color="white", fontsize=10, labelpad=12)
    for i, view in enumerate(VIEWS):
        axes[0, i].imshow(mv[i, 0], cmap="viridis")
        axes[0, i].set_title(view, color="white")
        rgb = np.clip((mv[i, 1:4].transpose(1, 2, 0) * .5 + .5) * mv[i, 4, :, :, None], 0, 1)
        axes[1, i].imshow(rgb)
        axes[2, i].imshow(mv[i, 5], cmap="inferno")
        axes[3, i].imshow(prim[i], cmap=ListedColormap(COLORS), norm=BoundaryNorm(np.arange(-.5, 7.5), 7))
    fig.legend(
        handles=[Patch(color=c, label=n) for c, n in zip(COLORS, CLASS_NAMES)],
        loc="lower center",
        bbox_to_anchor=(0.35, 0.015),
        ncol=7,
        frameon=False,
        labelcolor="white",
        fontsize=9,
    )
    for col, view_idx in enumerate((0, 1, 2, 4)):
        axes[4, col].imshow(part[view_idx], cmap="tab20")
        axes[4, col].set_title(f"Parts {VIEWS[view_idx]}", color="white")
    grid = occ.shape[0]
    slice_index = grid // 2
    axes[4, 4].imshow(vox[0, :, slice_index, :].T, origin="lower", cmap="gray", vmin=0, vmax=1)
    axes[4, 4].set_title("Partial scan input (missing bottom!)", color="white", fontsize=9)
    axes[4, 5].imshow(vox_prim[:, slice_index, :].T, origin="lower", cmap=ListedColormap(COLORS), norm=BoundaryNorm(np.arange(-.5, 7.5), 7))
    axes[4, 5].set_title("Complete amodal GT primitives", color="white", fontsize=9)
    fig.text(.83, .025, f"XZ mid-slice (Z up) · y={slice_index}", color="#bdc7d1", ha="center", fontsize=9)
    for ax in axes.flat:
        for spine in ax.spines.values():
            spine.set_color("#465565")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Output: {out.resolve()}")
    print(f"mv_input: {mv.shape}, dtype=float32 view; depth range [{mv[:, 0].min():.3g}, {mv[:, 0].max():.3g}]")
    print(f"mv_target_prim: {prim.shape}, classes={np.unique(prim).tolist()}; mv_target_part: {part.shape}, ids={np.unique(part).size}")
    print(f"vox_input: {vox.shape}; vox_target_occ: {occ.shape}, occupied={int(occ.sum())}; vox_target_prim: {vox_prim.shape}")


if __name__ == "__main__":
    main()

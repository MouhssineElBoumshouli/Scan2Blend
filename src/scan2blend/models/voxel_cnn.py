"""Model B: 3D Volumetric Amodal CNN (`Conv3d` 3D U-Net at 64x64x64).

Pure PyTorch `nn.Conv3d` architecture (zero C++ sparse-conv build issues on
Windows!) that takes a partial tabletop scan voxel grid `[B, 4, 64, 64, 64]`
(`[Occupancy, Nx, Ny, Nz]`) and simultaneously predicts:
  - `occ_logits`:  `[B, 1, 64, 64, 64]` — complete amodal solid occupancy (fills missing bottom!)
  - `prim_logits`: `[B, 7, 64, 64, 64]` — per-voxel 7-class primitive type
  - `part_emb`:    `[B, 16, 64, 64, 64]` — per-voxel part instance embedding for universal clustering
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn_groups(ch: int, max_g: int = 8) -> int:
    for g in range(min(max_g, ch), 0, -1):
        if ch % g == 0:
            return g
    return 1


class _ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(_gn_groups(out_ch), out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return F.gelu(out + self.skip(x))


class _UpBlock3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.block = _ResBlock3D(out_ch + skip_ch, out_ch, stride=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-3:] != skip.shape[-3:]:
            x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class VoxelAmodalUNet3D(nn.Module):
    """4-Stage 3D Volumetric Residual U-Net using GroupNorm (batch-size agnostic!)."""

    def __init__(
        self,
        in_channels: int = 4,
        num_prim_classes: int = 7,
        emb_dim: int = 16,
        base_ch: int = 24,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c1), c1),
            nn.GELU(),
            _ResBlock3D(c1, c1, stride=1),
        )  # 64^3
        self.enc2 = _ResBlock3D(c1, c2, stride=2)  # 32^3
        self.enc3 = _ResBlock3D(c2, c3, stride=2)  # 16^3
        self.enc4 = _ResBlock3D(c3, c4, stride=2)  # 8^3

        self.bottleneck = _ResBlock3D(c4, c4, stride=1)

        self.dec3 = _UpBlock3D(c4, c3, c3)  # 16^3
        self.dec2 = _UpBlock3D(c3, c2, c2)  # 32^3
        self.dec1 = _UpBlock3D(c2, c1, c1)  # 64^3

        # Three coupled 3D output heads
        self.occ_head = nn.Conv3d(c1, 1, kernel_size=1)
        self.prim_head = nn.Conv3d(c1, num_prim_classes, kernel_size=1)
        self.emb_head = nn.Conv3d(c1, emb_dim, kernel_size=1)

    def forward(self, vox_input: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass on `[B, 4, 64, 64, 64]` -> `occ_logits`, `prim_logits`, `part_emb`."""
        s1 = self.stem(vox_input)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        b = self.bottleneck(s4)

        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        return {
            "occ_logits": self.occ_head(d1),
            "prim_logits": self.prim_head(d1),
            "part_emb": self.emb_head(d1),
        }

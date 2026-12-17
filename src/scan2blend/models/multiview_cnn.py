"""Model A: 2.5D Multi-View Geometric CNN (Shared ResNet Conv2d U-Net + Cross-View Context).

Takes 6 orthographic geometric maps `[B, 6, 6, 128, 128]` where the 6 channels
are `[Depth, Normal_X, Normal_Y, Normal_Z, Validity, Curvature]` (RGB-free for
strong Sim-to-Real transfer) and predicts:
  - `prim_logits`: `[B, 6, 7, 128, 128]` (7-class primitive segmentation)
  - `part_emb`:    `[B, 6, 16, 128, 128]` (cross-view consistent part instance embeddings)

Includes built-in `compute_gradcam()` for professor-ready CNN activation maps.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + self.skip(x))


class _UpBlock2D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.block = _ResBlock2D(out_ch + skip_ch, out_ch, stride=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class MultiViewGeometricUNet(nn.Module):
    """Shared-weight Conv2d ResNet-UNet with Cross-View Bottleneck Fusion."""

    def __init__(
        self,
        in_channels: int = 6,
        num_prim_classes: int = 7,
        emb_dim: int = 16,
        base_ch: int = 48,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6

        # Shared 2D Conv encoder across all 6 orthographic views
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            _ResBlock2D(c1, c1, stride=1),
        )  # 128x128
        self.enc2 = _ResBlock2D(c1, c2, stride=2)  # 64x64
        self.enc3 = _ResBlock2D(c2, c3, stride=2)  # 32x32
        self.enc4 = _ResBlock2D(c3, c4, stride=2)  # 16x16

        # Cross-view global context pooling so all 6 views communicate in 3D!
        self.view_fuse = nn.Sequential(
            nn.Conv2d(c4 * 2, c4, kernel_size=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.GELU(),
            _ResBlock2D(c4, c4, stride=1),
        )

        # 2D U-Net decoder with skip connections
        self.dec3 = _UpBlock2D(c4, c3, c3)  # 32x32
        self.dec2 = _UpBlock2D(c3, c2, c2)  # 64x64
        self.dec1 = _UpBlock2D(c2, c1, c1)  # 128x128

        # Dual task heads
        self.prim_head = nn.Conv2d(c1, num_prim_classes, kernel_size=1)
        self.emb_head = nn.Conv2d(c1, emb_dim, kernel_size=1)

    def forward(self, mv_input: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass on `[B, V=6, C=6, H, W]` -> `prim_logits`, `part_emb`."""
        b, v, c, h, w = mv_input.shape
        x = mv_input.reshape(b * v, c, h, w)

        s1 = self.stem(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)  # (B*V, c4, H/8, W/8)

        # Cross-view pooled global descriptor broadcast back into each view
        c4, bh, bw = s4.shape[1:]
        s4_views = s4.reshape(b, v, c4, bh, bw)
        global_ctx = s4_views.amax(dim=(1, 3, 4), keepdim=True).expand(b, v, c4, bh, bw)
        fused = self.view_fuse(torch.cat([s4, global_ctx.reshape(b * v, c4, bh, bw)], dim=1))

        d3 = self.dec3(fused, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        prim_logits = self.prim_head(d1).reshape(b, v, -1, h, w)
        part_emb = self.emb_head(d1).reshape(b, v, -1, h, w)
        return {"prim_logits": prim_logits, "part_emb": part_emb}

    def compute_gradcam(self, mv_input: torch.Tensor, target_class: int) -> torch.Tensor:
        """Compute per-view Grad-CAM heatmap `[B, 6, H, W]` for a chosen primitive class."""
        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def _fwd_hook(_m, _inp, out):
            activations.append(out)

        def _bwd_hook(_m, _gin, gout):
            gradients.append(gout[0])

        h1 = self.enc4.register_forward_hook(_fwd_hook)
        h2 = self.enc4.register_full_backward_hook(_bwd_hook)
        try:
            self.zero_grad(set_to_none=True)
            out = self.forward(mv_input)
            score = out["prim_logits"][:, :, target_class].sum()
            score.backward()
            act = activations[0]
            grad = gradients[0]
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=mv_input.shape[-2:], mode="bilinear", align_corners=False)
            b, v = mv_input.shape[:2]
            cam = cam.reshape(b, v, mv_input.shape[-2], mv_input.shape[-1])
            cam_max = cam.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
            return (cam / cam_max).detach()
        finally:
            h1.remove()
            h2.remove()


class PretrainedResNet18MultiViewUNet(nn.Module):
    """Transfer-learning / fine-tuning variant using ImageNet-pretrained ResNet-18 backbone.

    Adapts ResNet-18's `conv1` from 3 RGB channels to 6 geometric channels
    `[Depth, Nx, Ny, Nz, Validity, Curvature]` by replicating and scaling the
    pretrained RGB conv filters so early edge/corner detectors transfer cleanly.
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_prim_classes: int = 7,
        emb_dim: int = 16,
        pretrained: bool = True,
        freeze_encoder_epochs: int = 0,
    ) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        # Adapt conv1 (3 -> 6 channels) while preserving pretrained edge filters
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            if pretrained:
                w3 = old_conv.weight.data  # (64, 3, 7, 7)
                reps = (in_channels + 2) // 3
                w_ext = w3.repeat(1, reps, 1, 1)[:, :in_channels] * (3.0 / in_channels)
                new_conv.weight.copy_(w_ext)
        self.conv1 = new_conv
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # 64, H/4
        self.layer2 = backbone.layer2  # 128, H/8
        self.layer3 = backbone.layer3  # 256, H/16
        self.layer4 = backbone.layer4  # 512, H/32

        self.view_fuse = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU(),
        )
        self.dec3 = _UpBlock2D(512, 256, 256)  # H/16
        self.dec2 = _UpBlock2D(256, 128, 128)  # H/8
        self.dec1 = _UpBlock2D(128, 64, 64)    # H/4
        self.dec0 = _UpBlock2D(64, 64, 48)     # H/2
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(48, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.GELU(),
            _ResBlock2D(32, 32, stride=1),
        )
        self.prim_head = nn.Conv2d(32, num_prim_classes, kernel_size=1)
        self.emb_head = nn.Conv2d(32, emb_dim, kernel_size=1)
        self.freeze_encoder_epochs = freeze_encoder_epochs

    def set_encoder_trainable(self, trainable: bool) -> None:
        for mod in (self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4):
            for p in mod.parameters():
                p.requires_grad = trainable

    def forward(self, mv_input: torch.Tensor) -> dict[str, torch.Tensor]:
        b, v, c, h, w = mv_input.shape
        x = mv_input.reshape(b * v, c, h, w)

        s0 = self.relu(self.bn1(self.conv1(x)))  # H/2, 64
        s1 = self.layer1(self.maxpool(s0))       # H/4, 64
        s2 = self.layer2(s1)                     # H/8, 128
        s3 = self.layer3(s2)                     # H/16, 256
        s4 = self.layer4(s3)                     # H/32, 512

        c4, bh, bw = s4.shape[1:]
        s4_v = s4.reshape(b, v, c4, bh, bw)
        gctx = s4_v.amax(dim=(1, 3, 4), keepdim=True).expand(b, v, c4, bh, bw)
        fused = self.view_fuse(torch.cat([s4, gctx.reshape(b * v, c4, bh, bw)], dim=1))

        d3 = self.dec3(fused, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)
        out = self.final_up(d0)
        if out.shape[-2:] != (h, w):
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)

        return {
            "prim_logits": self.prim_head(out).reshape(b, v, -1, h, w),
            "part_emb": self.emb_head(out).reshape(b, v, -1, h, w),
        }

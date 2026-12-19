"""Unified PyTorch Trainer for Scan2Blend CNN Models (Local RTX 3050 & Google Colab Pro).

Supports 3 architectures for controlled CNN-class ablations:
  1. `multiview`          — 2.5D Multi-View Geometric ResNet-UNet (from scratch)
  2. `multiview_resnet18` — 2.5D Multi-View UNet fine-tuned from ImageNet ResNet-18!
  3. `voxel`              — 3D Volumetric Amodal Conv3d U-Net (64^3)

Example:
    python scripts/train_cnn.py --data data/dataset_2000 --model voxel --epochs 35 --batch-size 8
    python scripts/train_cnn.py --data data/dataset_2000 --model multiview_resnet18 --pretrained --epochs 30 --batch-size 12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scan2blend.models import (  # noqa: E402
    MultiViewGeometricUNet,
    MultiViewLoss,
    PretrainedResNet18MultiViewUNet,
    Scan2BlendDataset,
    VoxelAmodalLoss,
    VoxelAmodalUNet3D,
    compute_segmentation_metrics,
)


def _build_model_and_loss(model_name: str, pretrained: bool, base_ch: int | None):
    if model_name == "multiview":
        model = MultiViewGeometricUNet(base_ch=base_ch or 48)
        criterion = MultiViewLoss()
        ds_mode = "multiview"
    elif model_name == "multiview_resnet18":
        model = PretrainedResNet18MultiViewUNet(pretrained=pretrained)
        criterion = MultiViewLoss()
        ds_mode = "multiview"
    elif model_name == "voxel":
        model = VoxelAmodalUNet3D(base_ch=base_ch or 24)
        criterion = VoxelAmodalLoss()
        ds_mode = "voxel"
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model, criterion, ds_mode


def _run_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    ds_mode: str,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    sums: dict[str, float] = {}
    steps = 0

    for batch in loader:
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
                if ds_mode == "multiview":
                    x = batch["mv_input"].to(device, non_blocking=True)
                    tp = batch["mv_target_prim"].to(device, non_blocking=True)
                    tpart = batch["mv_target_part"].to(device, non_blocking=True)
                    out = model(x)
                    loss, stats = criterion(out["prim_logits"], out["part_emb"], tp, tpart)
                    b, v, c, h, w = out["prim_logits"].shape
                    metrics = compute_segmentation_metrics(
                        out["prim_logits"].reshape(b * v, c, h, w),
                        tp.reshape(b * v, h, w),
                    )
                else:
                    x = batch["vox_input"].to(device, non_blocking=True)
                    tocc = batch["vox_target_occ"].to(device, non_blocking=True)
                    tp = batch["vox_target_prim"].to(device, non_blocking=True)
                    tpart = batch["vox_target_part"].to(device, non_blocking=True)
                    out = model(x)
                    loss, stats = criterion(
                        out["occ_logits"], out["prim_logits"], out["part_emb"], tocc, tp, tpart
                    )
                    metrics = compute_segmentation_metrics(
                        out["prim_logits"],
                        tp,
                        occ_logits=out["occ_logits"],
                        target_occ=tocc,
                    )

            if is_train:
                if scaler is not None and use_amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()

        merged = {**stats, **metrics}
        for k, val in merged.items():
            sums[k] = sums.get(k, 0.0) + val
        steps += 1

    return {k: round(v / max(steps, 1), 4) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Scan2Blend 2.5D or 3D CNN")
    parser.add_argument("--data", type=str, required=True, help="Dataset dir with manifest.jsonl")
    parser.add_argument(
        "--model",
        choices=["multiview", "multiview_resnet18", "voxel"],
        default="voxel",
    )
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet weights (multiview_resnet18)")
    parser.add_argument("--freeze-epochs", type=int, default=3, help="Warmup epochs with frozen ResNet-18 encoder")
    parser.add_argument("--base-ch", type=int, default=None, help="Override base channel width")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience (epochs)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-augment", action="store_true", help="Disable online augmentation (for ablation)")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap samples for fast smoke tests")
    parser.add_argument("--out", type=str, default="outputs/checkpoints/run")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, criterion, ds_mode = _build_model_and_loss(args.model, args.pretrained, args.base_ch)
    model = model.to(device)
    criterion = criterion.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train_cnn] model={args.model} | params={n_params:,} | device={device}")

    train_ds = Scan2BlendDataset(
        args.data,
        split="train",
        mode=ds_mode,
        augment=not args.no_augment,
        max_samples=args.max_samples,
    )
    val_ds = Scan2BlendDataset(
        args.data,
        split="val",
        mode=ds_mode,
        augment=False,
        max_samples=args.max_samples,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = []
    best_miou = -1.0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        if isinstance(model, PretrainedResNet18MultiViewUNet) and args.pretrained:
            model.set_encoder_trainable(epoch > args.freeze_epochs)

        train_metrics = _run_epoch(
            model, criterion, train_loader, device, ds_mode, optimizer=optimizer, scaler=scaler
        )
        val_metrics = _run_epoch(model, criterion, val_loader, device, ds_mode)
        scheduler.step()
        dt = round(time.perf_counter() - t0, 2)

        row = {"epoch": epoch, "time_s": dt, "train": train_metrics, "val": val_metrics}
        history.append(row)

        val_score = val_metrics["prim_fg_miou"]
        improved = val_score > best_miou
        if improved:
            best_miou = val_score
            no_improve = 0
            torch.save(
                {
                    "model_name": args.model,
                    "base_ch": args.base_ch,
                    "pretrained": args.pretrained,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "state_dict": model.state_dict(),
                },
                out_dir / "best.pt",
            )
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({dt:5.1f}s) | "
            f"train_loss={train_metrics['loss_total']:.4f} mIoU={train_metrics['prim_fg_miou']:.3f} | "
            f"val_loss={val_metrics['loss_total']:.4f} mIoU={val_metrics['prim_fg_miou']:.3f}"
            + (f" occ_IoU={val_metrics['amodal_occ_iou']:.3f}" if "amodal_occ_iou" in val_metrics else "")
            + (" *BEST*" if improved else "")
        )

        if no_improve >= args.patience:
            print(f"[train_cnn] Early stopping triggered after {epoch} epochs (best val mIoU={best_miou:.4f}).")
            break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[train_cnn] Done! Best val mIoU={best_miou:.4f} saved to {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

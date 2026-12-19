"""Multi-task CNN losses (Weighted CE + Soft Dice + Discriminative Instance Loss) & Metrics."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_PRIM_CLASSES = 7  # bg, box, cyl, cone, sphere, freeform, cutout_bore

# Up-weight smaller geometric features (cone, sphere, freeform, cutout_bore) vs background
DEFAULT_CLASS_WEIGHTS = (0.35, 1.0, 1.1, 1.8, 1.5, 1.8, 3.0)


def soft_multiclass_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_classes: int = NUM_PRIM_CLASSES,
    ignore_background: bool = True,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Multi-class Soft Dice loss over arbitrary spatial dims (2D views or 3D voxels)."""
    probs = F.softmax(logits, dim=1)
    # Reshape to (N, C, S)
    n, c = probs.shape[:2]
    probs_flat = probs.reshape(n, c, -1)
    targets_flat = targets.reshape(n, -1)
    one_hot = F.one_hot(targets_flat.clamp(0, num_classes - 1), num_classes=num_classes)
    one_hot = one_hot.permute(0, 2, 1).to(probs_flat.dtype)

    start_c = 1 if ignore_background else 0
    p = probs_flat[:, start_c:]
    t = one_hot[:, start_c:]

    inter = (p * t).sum(dim=(0, 2))
    denom = p.sum(dim=(0, 2)) + t.sum(dim=(0, 2))
    present = t.sum(dim=(0, 2)) > 0
    if not torch.any(present):
        return logits.new_tensor(0.0)
    dice = (2.0 * inter[present] + eps) / (denom[present] + eps)
    return 1.0 - dice.mean()


def discriminative_instance_loss(
    embeddings: torch.Tensor,
    part_ids: torch.Tensor,
    *,
    delta_v: float = 0.5,
    delta_d: float = 1.8,
    max_samples_per_item: int = 2048,
) -> torch.Tensor:
    """De Brabandere et al. pull-push metric loss for universal part instance clustering.

    Works for ANY number of parts K per object (category-free!).
    Pulls embeddings of the same part within radius `delta_v` of their part mean
    and pushes distinct part means at least `2 * delta_d` apart.

    Args:
        embeddings: (B, D, ...) spatial embedding tensor
        part_ids: (B, ...) integer part IDs (0 = background, 1..K = instances)
    """
    b, d = embeddings.shape[:2]
    emb_flat = embeddings.reshape(b, d, -1).transpose(1, 2)  # (B, S, D)
    ids_flat = part_ids.reshape(b, -1)  # (B, S)

    total_loss = embeddings.new_tensor(0.0)
    valid_batches = 0

    for i in range(b):
        fg_mask = ids_flat[i] > 0
        fg_idx = torch.nonzero(fg_mask, as_tuple=False).squeeze(-1)
        if fg_idx.numel() < 16:
            continue
        # Subsample foreground points/voxels for fast O(1) memory loss computation
        if fg_idx.numel() > max_samples_per_item:
            perm = torch.randperm(fg_idx.numel(), device=fg_idx.device)[:max_samples_per_item]
            fg_idx = fg_idx[perm]

        e = emb_flat[i, fg_idx]  # (M, D)
        lbl = ids_flat[i, fg_idx]  # (M,)
        uniq = torch.unique(lbl)
        k = uniq.numel()
        if k == 0:
            continue

        means = []
        l_var = embeddings.new_tensor(0.0)
        for u in uniq:
            pts_u = e[lbl == u]
            mu = pts_u.mean(dim=0)
            means.append(mu)
            dist = torch.norm(pts_u - mu.unsqueeze(0), dim=1)
            l_var = l_var + F.relu(dist - delta_v).pow(2).mean()
        l_var = l_var / k

        means_t = torch.stack(means, dim=0)  # (K, D)
        l_reg = torch.norm(means_t, dim=1).mean()

        if k > 1:
            pdist = torch.cdist(means_t, means_t, p=2)  # (K, K)
            eye = torch.eye(k, device=pdist.device, dtype=torch.bool)
            off_diag = pdist[~eye]
            l_dist = F.relu(2.0 * delta_d - off_diag).pow(2).mean()
        else:
            l_dist = embeddings.new_tensor(0.0)

        total_loss = total_loss + (l_var + l_dist + 0.005 * l_reg)
        valid_batches += 1

    if valid_batches == 0:
        return embeddings.new_tensor(0.0)
    return total_loss / valid_batches


class MultiViewLoss(nn.Module):
    """Combined primitive segmentation + part-instance embedding loss for 2.5D Multi-View CNN."""

    def __init__(self, emb_weight: float = 0.25) -> None:
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(DEFAULT_CLASS_WEIGHTS, dtype=torch.float32))
        self.emb_weight = emb_weight

    def forward(
        self,
        prim_logits: torch.Tensor,  # (B, 6, C, H, W)
        part_emb: torch.Tensor,  # (B, 6, D, H, W)
        target_prim: torch.Tensor,  # (B, 6, H, W)
        target_part: torch.Tensor,  # (B, 6, H, W)
    ) -> tuple[torch.Tensor, dict[str, float]]:
        b, v, c, h, w = prim_logits.shape
        pl = prim_logits.reshape(b * v, c, h, w)
        tp = target_prim.reshape(b * v, h, w)

        l_ce = F.cross_entropy(pl, tp, weight=self.class_weights.to(pl.dtype))
        l_dice = soft_multiclass_dice_loss(pl, tp, num_classes=c)

        # Reshape part_emb across all 6 views of each object so same part shares 1 embedding across views!
        d = part_emb.shape[2]
        emb_obj = part_emb.permute(0, 2, 1, 3, 4).reshape(b, d, v * h * w)
        part_obj = target_part.reshape(b, v * h * w)
        l_emb = discriminative_instance_loss(emb_obj, part_obj)

        loss = l_ce + 0.8 * l_dice + self.emb_weight * l_emb
        return loss, {
            "loss_total": float(loss.detach().item()),
            "loss_ce": float(l_ce.detach().item()),
            "loss_dice": float(l_dice.detach().item()),
            "loss_emb": float(l_emb.detach().item()),
        }


class VoxelAmodalLoss(nn.Module):
    """Combined 3D amodal occupancy + primitive segmentation + part embedding loss."""

    def __init__(self, occ_weight: float = 1.2, emb_weight: float = 0.25) -> None:
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(DEFAULT_CLASS_WEIGHTS, dtype=torch.float32))
        self.occ_weight = occ_weight
        self.emb_weight = emb_weight

    def forward(
        self,
        occ_logits: torch.Tensor,  # (B, 1, G, G, G)
        prim_logits: torch.Tensor,  # (B, C, G, G, G)
        part_emb: torch.Tensor,  # (B, D, G, G, G)
        target_occ: torch.Tensor,  # (B, G, G, G)
        target_prim: torch.Tensor,  # (B, G, G, G)
        target_part: torch.Tensor,  # (B, G, G, G)
    ) -> tuple[torch.Tensor, dict[str, float]]:
        occ_l = occ_logits.squeeze(1)
        # Positive class weight balances solid voxels (~4-8% of 64^3 grid) vs empty air
        pos_w = occ_l.new_tensor(6.0)
        l_occ_bce = F.binary_cross_entropy_with_logits(occ_l, target_occ, pos_weight=pos_w)
        occ_prob = torch.sigmoid(occ_l)
        inter = (occ_prob * target_occ).sum(dim=(1, 2, 3))
        denom = occ_prob.sum(dim=(1, 2, 3)) + target_occ.sum(dim=(1, 2, 3)) + 1e-5
        l_occ_dice = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
        l_occ = l_occ_bce + l_occ_dice

        l_ce = F.cross_entropy(prim_logits, target_prim, weight=self.class_weights.to(prim_logits.dtype))
        l_dice = soft_multiclass_dice_loss(prim_logits, target_prim, num_classes=prim_logits.shape[1])
        l_emb = discriminative_instance_loss(part_emb, target_part)

        loss = self.occ_weight * l_occ + l_ce + 0.8 * l_dice + self.emb_weight * l_emb
        return loss, {
            "loss_total": float(loss.detach().item()),
            "loss_occ": float(l_occ.detach().item()),
            "loss_ce": float(l_ce.detach().item()),
            "loss_dice": float(l_dice.detach().item()),
            "loss_emb": float(l_emb.detach().item()),
        }


@torch.no_grad()
def compute_segmentation_metrics(
    prim_logits: torch.Tensor,
    target_prim: torch.Tensor,
    *,
    occ_logits: torch.Tensor | None = None,
    target_occ: torch.Tensor | None = None,
    num_classes: int = NUM_PRIM_CLASSES,
) -> dict[str, float]:
    """Compute foreground mIoU, overall accuracy, and optional 3D amodal occupancy IoU."""
    preds = prim_logits.argmax(dim=1).reshape(-1)
    targs = target_prim.reshape(-1)

    fg_ious = []
    for c in range(1, num_classes):
        p_c = preds == c
        t_c = targs == c
        union = (p_c | t_c).sum().item()
        if union > 0:
            inter = (p_c & t_c).sum().item()
            fg_ious.append(inter / union)

    fg_mask = targs > 0
    fg_acc = float((preds[fg_mask] == targs[fg_mask]).float().mean().item()) if fg_mask.any() else 0.0
    metrics = {
        "prim_fg_miou": float(sum(fg_ious) / max(len(fg_ious), 1)),
        "prim_fg_acc": fg_acc,
    }
    if occ_logits is not None and target_occ is not None:
        pred_occ = (torch.sigmoid(occ_logits.squeeze(1)) > 0.5).reshape(-1)
        targ_occ = (target_occ > 0.5).reshape(-1)
        inter = (pred_occ & targ_occ).sum().item()
        union = (pred_occ | targ_occ).sum().item()
        metrics["amodal_occ_iou"] = float(inter / max(union, 1))
    return metrics

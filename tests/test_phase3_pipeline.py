"""End-to-end Phase 3 smoke tests: 3 CNN architectures, Grad-CAM, and voxel -> Blender reconstruction."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scan2blend.blender_compiler import build_editable_blend, verify_blend_editability  # noqa: E402
from scan2blend.canonicalize import CanonicalTransform  # noqa: E402
from scan2blend.models import (  # noqa: E402
    MultiViewGeometricUNet,
    MultiViewLoss,
    PretrainedResNet18MultiViewUNet,
    Scan2BlendDataset,
    VoxelAmodalLoss,
    VoxelAmodalUNet3D,
    compute_segmentation_metrics,
)
from scan2blend.reconstruct import reconstruct_assembly_from_voxel_predictions  # noqa: E402


class Phase3PipelineTests(unittest.TestCase):
    def test_multiview_scratch_and_gradcam(self) -> None:
        model = MultiViewGeometricUNet(base_ch=16)
        crit = MultiViewLoss()
        x = torch.randn(2, 6, 6, 64, 64)
        tp = torch.randint(0, 7, (2, 6, 64, 64))
        tpart = torch.randint(0, 4, (2, 6, 64, 64))

        out = model(x)
        self.assertEqual(tuple(out["prim_logits"].shape), (2, 6, 7, 64, 64))
        self.assertEqual(tuple(out["part_emb"].shape), (2, 6, 16, 64, 64))
        loss, stats = crit(out["prim_logits"], out["part_emb"], tp, tpart)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        cam = model.compute_gradcam(x[:1], target_class=1)
        self.assertEqual(tuple(cam.shape), (1, 6, 64, 64))

    def test_multiview_resnet18_finetune_adapter(self) -> None:
        # Use pretrained=False in unit test so it runs offline without downloading weights
        model = PretrainedResNet18MultiViewUNet(pretrained=False)
        model.set_encoder_trainable(False)
        self.assertFalse(any(p.requires_grad for p in model.layer1.parameters()))
        model.set_encoder_trainable(True)
        self.assertTrue(all(p.requires_grad for p in model.layer1.parameters()))

        x = torch.randn(1, 6, 6, 128, 128)
        out = model(x)
        self.assertEqual(tuple(out["prim_logits"].shape), (1, 6, 7, 128, 128))
        self.assertEqual(tuple(out["part_emb"].shape), (1, 6, 16, 128, 128))

    def test_voxel_3d_unet_forward_backward(self) -> None:
        model = VoxelAmodalUNet3D(base_ch=12)
        crit = VoxelAmodalLoss()
        x = torch.randn(1, 4, 64, 64, 64)
        tocc = torch.randint(0, 2, (1, 64, 64, 64)).float()
        tp = torch.randint(0, 7, (1, 64, 64, 64))
        tpart = torch.randint(0, 4, (1, 64, 64, 64))

        out = model(x)
        self.assertEqual(tuple(out["occ_logits"].shape), (1, 1, 64, 64, 64))
        self.assertEqual(tuple(out["prim_logits"].shape), (1, 7, 64, 64, 64))
        self.assertEqual(tuple(out["part_emb"].shape), (1, 16, 64, 64, 64))
        loss, _ = crit(out["occ_logits"], out["prim_logits"], out["part_emb"], tocc, tp, tpart)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        metrics = compute_segmentation_metrics(
            out["prim_logits"], tp, occ_logits=out["occ_logits"], target_occ=tocc
        )
        self.assertIn("amodal_occ_iou", metrics)

    def test_reconstruct_from_gt_voxels_to_editable_blend(self) -> None:
        """Oracle test: feed perfect GT voxels from pilot_aug into reconstructor -> Blender 5.3."""
        pilot_dir = ROOT / "data" / "pilot_aug"
        if not (pilot_dir / "manifest.jsonl").is_file():
            self.skipTest("data/pilot_aug not present")

        ds = Scan2BlendDataset(pilot_dir, split="val", mode="voxel", augment=False, max_samples=1)
        rec = ds.records[0]
        with np.load(pilot_dir / rec["npz"]) as data:
            occ_prob = data["vox_target_occ"].astype(np.float32)
            prim_preds = data["vox_target_prim"].astype(np.int32)
            part_ids = data["vox_target_part"].astype(np.int32)
            xform = CanonicalTransform(
                rotation_3x3=data["canon_rotation"].tolist(),
                center_mm=data["canon_center_mm"].tolist(),
                scale_mm=float(data["canon_scale_mm"]),
            )

        # Build ideal separated 16-D embeddings (one-hot scaled by 3.0 per GT part ID)
        g = occ_prob.shape[0]
        emb = np.zeros((16, g, g, g), dtype=np.float32)
        for pid in np.unique(part_ids):
            if pid > 0:
                emb[(pid - 1) % 16][part_ids == pid] = 3.0

        with tempfile.TemporaryDirectory(prefix="scan2blend_recon_test_") as tmp:
            tmp_p = Path(tmp)
            spec = reconstruct_assembly_from_voxel_predictions(
                occ_prob, prim_preds, emb, xform, tmp_p, name="oracle_recon"
            )
            self.assertGreaterEqual(len(spec.parts), 1)
            json_path = spec.save_json(tmp_p / "oracle_recon.json")
            blend_res = build_editable_blend(json_path, tmp_p / "oracle_recon.blend")
            report = verify_blend_editability(blend_res.blend_path)
            self.assertTrue(report["all_parts_editable_and_valid"])


if __name__ == "__main__":
    unittest.main()

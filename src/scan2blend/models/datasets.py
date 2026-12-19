"""PyTorch Dataset reading `.npz` shards with on-the-fly physics-consistent augmentation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ..augmentations import AugmentationConfig, augment_training_sample


class Scan2BlendDataset(Dataset):
    """Loads Scan2Blend `.npz` samples for either `multiview`, `voxel`, or `both` models.

    Applies `augment_training_sample()` on the fly when `augment=True` (training
    split only) and keeps validation/test splits strictly deterministic.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str = "train",
        *,
        mode: str = "both",
        augment: bool | None = None,
        aug_cfg: AugmentationConfig | None = None,
        max_samples: int | None = None,
    ) -> None:
        if mode not in ("multiview", "voxel", "both"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.root = Path(dataset_dir)
        self.split = split
        self.mode = mode
        self.augment = (split == "train") if augment is None else augment
        self.aug_cfg = aug_cfg or AugmentationConfig()

        manifest_path = self.root / "manifest.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.jsonl at {manifest_path}")

        self.records: list[dict[str, Any]] = []
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("split") == split:
                    self.records.append(rec)

        if max_samples is not None:
            self.records = self.records[:max_samples]
        if not self.records:
            raise ValueError(f"No samples found for split='{split}' in {self.root}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        npz_path = self.root / rec["npz"]

        sample: dict[str, np.ndarray] = {}
        with np.load(npz_path) as data:
            if self.mode in ("multiview", "both"):
                sample["mv_input"] = data["mv_input"]
                sample["mv_target_prim"] = data["mv_target_prim"]
                sample["mv_target_part"] = data["mv_target_part"]
            if self.mode in ("voxel", "both"):
                sample["vox_input"] = data["vox_input"]
                sample["vox_target_occ"] = data["vox_target_occ"]
                sample["vox_target_prim"] = data["vox_target_prim"]
                sample["vox_target_part"] = data["vox_target_part"]

        if self.augment:
            sample = augment_training_sample(sample, cfg=self.aug_cfg)

        out: dict[str, Any] = {"name": rec["name"]}
        if "mv_input" in sample:
            out["mv_input"] = torch.from_numpy(np.ascontiguousarray(sample["mv_input"], dtype=np.float32))
            out["mv_target_prim"] = torch.from_numpy(np.ascontiguousarray(sample["mv_target_prim"], dtype=np.int64))
            out["mv_target_part"] = torch.from_numpy(np.ascontiguousarray(sample["mv_target_part"], dtype=np.int64))
        if "vox_input" in sample:
            out["vox_input"] = torch.from_numpy(np.ascontiguousarray(sample["vox_input"], dtype=np.float32))
            out["vox_target_occ"] = torch.from_numpy(np.ascontiguousarray(sample["vox_target_occ"], dtype=np.float32))
            out["vox_target_prim"] = torch.from_numpy(np.ascontiguousarray(sample["vox_target_prim"], dtype=np.int64))
            out["vox_target_part"] = torch.from_numpy(np.ascontiguousarray(sample["vox_target_part"], dtype=np.int64))
        return out

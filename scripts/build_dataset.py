"""CLI entrypoint to generate synthetic 2.5D + 3D CNN datasets with Sculta + Open3D."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scan2blend.dataset_builder import build_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build universal Scan2Blend CNN dataset")
    parser.add_argument("--out", type=str, default="data/pilot_100", help="Output dataset directory")
    parser.add_argument("--num", type=int, default=100, help="Number of unique objects to generate")
    parser.add_argument("--scans-per-object", type=int, default=1, help="Distinct noisy scans per train object (offline augmentation)")
    parser.add_argument("--start-seed", type=int, default=1000, help="Initial RNG seed")
    parser.add_argument("--mode", choices=["corrupted", "clean"], default="corrupted")
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-ply", type=int, default=5, help="Save raw canonical .ply for first N samples")
    args = parser.parse_args()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    summary = build_dataset(
        out_path,
        num_objects=args.num,
        scans_per_object=args.scans_per_object,
        start_seed=args.start_seed,
        mode=args.mode,
        img_size=args.img_size,
        grid_size=args.grid_size,
        workers=args.workers,
        save_ply_first_n=args.save_ply,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

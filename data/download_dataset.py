"""Dataset verification and sample-copy utility for the Garbage Classification dataset.

Dataset source:
  Roboflow Universe - material-identification / garbage-classification-3 (version 2)
  URL: https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2
  Licence: CC BY 4.0
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from src.config import DEFAULT_DATASET_DIR, SAMPLE_DATA_DIR


def verify_dataset_layout(dataset_dir: Path) -> bool:
    """Verify expected train/valid/test folders and data.yaml exist."""
    required = [
        dataset_dir / "data.yaml",
        dataset_dir / "train" / "images",
        dataset_dir / "train" / "labels",
        dataset_dir / "valid" / "images",
        dataset_dir / "valid" / "labels",
        dataset_dir / "test" / "images",
        dataset_dir / "test" / "labels",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("Missing dataset paths:")
        for item in missing:
            print(f"  - {item}")
        return False

    print(f"Dataset verified at: {dataset_dir}")
    for split in ("train", "valid", "test"):
        n_img = len(list((dataset_dir / split / "images").iterdir()))
        n_lbl = len(list((dataset_dir / split / "labels").iterdir()))
        print(f"  {split:5s}: {n_img} images, {n_lbl} labels")
    return True


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a downloaded dataset archive into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    print(f"Extracted {zip_path} -> {dest_dir}")


def copy_sample_subset(dataset_dir: Path, per_class: int = 2) -> None:
    """Populate data/sample_images/ with a small balanced subset from train."""
    import random

    random.seed(42)
    img_dir = dataset_dir / "train" / "images"
    lbl_dir = dataset_dir / "train" / "labels"
    out_img_dir = SAMPLE_DATA_DIR / "images"
    out_lbl_dir = SAMPLE_DATA_DIR / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dataset_dir / "data.yaml", SAMPLE_DATA_DIR / "data.yaml")

    buckets = {str(i): 0 for i in range(6)}
    label_files = sorted(lbl_dir.glob("*.txt"))
    random.shuffle(label_files)

    for lbl_file in label_files:
        text = lbl_file.read_text(encoding="utf-8").strip()
        if not text:
            continue
        cls_id = text.splitlines()[0].split()[0]
        if cls_id in buckets and buckets[cls_id] < per_class:
            matches = list(img_dir.glob(f"{lbl_file.stem}.*"))
            if matches:
                shutil.copy2(matches[0], out_img_dir / matches[0].name)
                shutil.copy2(lbl_file, out_lbl_dir / lbl_file.name)
                buckets[cls_id] += 1
        if all(v >= per_class for v in buckets.values()):
            break

    print(f"Sample subset written to {SAMPLE_DATA_DIR}: {buckets}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or extract the Smart Waste dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--zip-path", type=Path, default=None)
    parser.add_argument("--make-sample", action="store_true")
    args = parser.parse_args()

    if args.zip_path is not None:
        extract_zip(args.zip_path, args.dataset_dir.parent)

    ok = verify_dataset_layout(args.dataset_dir)
    if ok and args.make_sample:
        copy_sample_subset(args.dataset_dir)


if __name__ == "__main__":
    main()

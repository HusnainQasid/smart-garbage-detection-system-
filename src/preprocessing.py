"""Box-aware preprocessing, augmentation pipeline, and visualization utilities."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    CLASS_ID_TO_NAME,
    DEFAULT_DATASET_DIR,
    DEFAULT_IMAGE_SIZE,
    FIGURES_DIR,
    RANDOM_SEED,
    ensure_output_dirs,
)
from src.data_loader import load_split_records, yolo_norm_to_xyxy_pixels


def build_train_augmenter(
    image_size: int = DEFAULT_IMAGE_SIZE,
    seed: int = RANDOM_SEED,
) -> Callable:
    """Create a box-aware KerasCV augmentation pipeline for training samples."""
    import keras
    import keras_cv

    augmenter = keras.Sequential(
        [
            keras_cv.layers.RandomFlip(
                mode="horizontal",
                bounding_box_format="xyxy",
                seed=seed,
            ),
            keras_cv.layers.JitteredResize(
                target_size=(image_size, image_size),
                scale_factor=(0.8, 1.25),
                bounding_box_format="xyxy",
                seed=seed,
            ),
            keras_cv.layers.RandomBrightness(factor=0.15, value_range=(0, 255), seed=seed),
            keras_cv.layers.RandomContrast(factor=0.15, value_range=(0, 255), seed=seed),
        ],
        name="waste_box_aware_augmenter",
    )
    return augmenter


def preview_augmentations(
    dataset_dir: Path,
    output_path: Path,
    image_size: int = DEFAULT_IMAGE_SIZE,
    num_samples: int = 4,
    seed: int = RANDOM_SEED,
) -> None:
    """Render before/after augmented images with transformed bounding boxes."""
    import keras_cv

    ensure_output_dirs()
    records = load_split_records(dataset_dir, "train", max_samples=64, seed=seed)
    chosen = records[:num_samples]
    if not chosen:
        raise RuntimeError(f"No valid training records found under {dataset_dir}")

    resizer = keras_cv.layers.Resizing(
        height=image_size,
        width=image_size,
        pad_to_aspect_ratio=True,
        bounding_box_format="xyxy",
    )
    augmenter = build_train_augmenter(image_size=image_size, seed=seed)

    fig, axes = plt.subplots(len(chosen), 2, figsize=(10, 4 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, rec in enumerate(chosen):
        from PIL import Image

        img = Image.open(rec.image_path).convert("RGB")
        orig_w, orig_h = img.size
        img_arr = np.asarray(img, dtype=np.float32)
        boxes_xyxy = yolo_norm_to_xyxy_pixels(rec.boxes_xywh_norm, orig_w, orig_h)

        sample = {
            "images": np.expand_dims(img_arr, axis=0),
            "bounding_boxes": {
                "boxes": np.expand_dims(boxes_xyxy, axis=0),
                "classes": np.expand_dims(rec.classes.astype(np.float32), axis=0),
            },
        }
        resized = resizer(sample)
        augmented = augmenter(resized, training=True)

        for col_idx, (title, item) in enumerate(
            [("Resized Ground Truth", resized), ("Box-Aware Augmented", augmented)]
        ):
            canvas = np.clip(item["images"][0].numpy(), 0, 255).astype(np.uint8).copy()
            b_arr = item["bounding_boxes"]["boxes"][0].numpy()
            c_arr = item["bounding_boxes"]["classes"][0].numpy()
            for box, cid in zip(b_arr, c_arr):
                if cid < 0:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                if x2 <= x1 or y2 <= y1:
                    continue
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (46, 204, 113), 2)
                cv2.putText(
                    canvas,
                    CLASS_ID_TO_NAME.get(int(cid), str(int(cid))),
                    (max(x1, 2), max(y1 - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (46, 204, 113),
                    2,
                )
            axes[row_idx, col_idx].imshow(canvas)
            axes[row_idx, col_idx].set_title(f"{title} ({rec.image_path.name[:20]})", fontsize=9)
            axes[row_idx, col_idx].axis("off")

    fig.suptitle("Box-Aware Augmentation Preview", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved augmentation preview to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview box-aware augmentations.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    if args.preview:
        preview_augmentations(
            args.dataset_dir,
            FIGURES_DIR / "augmentation_preview.png",
            image_size=args.image_size,
        )


if __name__ == "__main__":
    main()

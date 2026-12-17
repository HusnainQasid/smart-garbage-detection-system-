"""Reproducible training script for Variant A (YOLOv8-XS) and Variant B (YOLOv8-S)."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from src.config import (
    DEFAULT_DATASET_DIR,
    DEFAULT_IMAGE_SIZE,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    ensure_output_dirs,
    set_global_seed,
)
from src.data_loader import build_tf_dataset, load_split_records
from src.models import build_yolov8_detector, get_variant_config
from src.preprocessing import build_train_augmenter


def plot_learning_curves(history_dict: dict, variant_key: str, output_path: Path) -> None:
    """Plot training vs validation total, box, and classification loss curves."""
    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    if not epochs:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    metric_pairs = [
        ("loss", "val_loss", "Total Loss"),
        ("box_loss", "val_box_loss", "Box Loss (CIoU)"),
        ("class_loss", "val_class_loss", "Classification Loss"),
    ]
    for ax, (tr_k, val_k, title) in zip(axes, metric_pairs):
        if tr_k in history_dict:
            ax.plot(epochs, history_dict[tr_k], marker="o", label="Train")
        if val_k in history_dict:
            ax.plot(epochs, history_dict[val_k], marker="s", label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle(f"Training History - Variant {variant_key}", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_variant(
    variant_key: str,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    epochs: int = 30,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    seed: int = RANDOM_SEED,
    use_augmentation: bool = True,
    load_pretrained_backbone: bool = True,
) -> dict:
    """Train one YOLOv8 variant with fixed seeds and overfitting controls."""
    import keras
    import tensorflow as tf

    ensure_output_dirs()
    set_global_seed(seed)

    cfg = get_variant_config(variant_key)
    bs = batch_size if batch_size is not None else cfg.default_batch_size
    lr = learning_rate if learning_rate is not None else cfg.default_learning_rate

    train_records = load_split_records(dataset_dir, "train", max_samples=max_train_samples, seed=seed)
    val_records = load_split_records(dataset_dir, "valid", max_samples=max_val_samples, seed=seed)
    if not train_records or not val_records:
        raise RuntimeError(f"Empty train/valid records from {dataset_dir}")

    augmenter = build_train_augmenter(image_size=image_size, seed=seed) if use_augmentation else None
    train_ds = build_tf_dataset(
        train_records,
        image_size=image_size,
        batch_size=bs,
        shuffle=True,
        augment_fn=augmenter,
        seed=seed,
    )
    val_ds = build_tf_dataset(
        val_records,
        image_size=image_size,
        batch_size=bs,
        shuffle=False,
        augment_fn=None,
        seed=seed,
    )

    model = build_yolov8_detector(
        variant_key=cfg.key,
        learning_rate=lr,
        load_pretrained_backbone=load_pretrained_backbone,
    )

    ckpt_path = MODELS_DIR / cfg.checkpoint_filename
    csv_log_path = METRICS_DIR / f"history_variant_{cfg.key.lower()}.csv"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(csv_log_path)),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed_sec = time.perf_counter() - t0

    if not ckpt_path.exists():
        model.save_weights(str(ckpt_path))

    hist_clean = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    plot_learning_curves(
        hist_clean,
        cfg.key,
        FIGURES_DIR / f"learning_curves_variant_{cfg.key.lower()}.png",
    )

    gpus = tf.config.list_physical_devices("GPU")
    metadata = {
        "variant": cfg.key,
        "display_name": cfg.display_name,
        "preset": cfg.preset,
        "seed": seed,
        "image_size": image_size,
        "batch_size": bs,
        "learning_rate": lr,
        "epochs_requested": epochs,
        "epochs_ran": len(hist_clean.get("loss", [])),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "use_augmentation": use_augmentation,
        "load_pretrained_backbone": load_pretrained_backbone,
        "total_params": int(model.count_params()),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
        "training_seconds": round(elapsed_sec, 2),
        "device": "GPU" if gpus else "CPU",
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "platform": platform.platform(),
        "history": hist_clean,
    }

    meta_path = METRICS_DIR / f"train_summary_variant_{cfg.key.lower()}.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved training summary to {meta_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Smart Waste YOLOv8 Variant A or B.")
    parser.add_argument("--variant", choices=["A", "B", "a", "b"], required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    train_variant(
        variant_key=args.variant.upper(),
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        image_size=args.image_size,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        seed=args.seed,
        use_augmentation=not args.no_aug,
        load_pretrained_backbone=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()

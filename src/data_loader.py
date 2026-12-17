"""Dataset audit, validation, duplicate detection, and tf.data pipeline for YOLO waste data."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import (
    CLASS_ID_TO_NAME,
    CLASS_NAMES,
    DATA_DIR,
    DEFAULT_DATASET_DIR,
    DEFAULT_IMAGE_SIZE,
    FIGURES_DIR,
    METRICS_DIR,
    NUM_CLASSES,
    RANDOM_SEED,
    ensure_output_dirs,
)

STRATIFIED_MANIFEST_PATH = DATA_DIR / "splits_stratified_seed42.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SampleRecord:
    """Validated image + YOLO bounding boxes record."""

    image_path: Path
    label_path: Path
    width: int
    height: int
    boxes_xywh_norm: np.ndarray  # shape (N, 4) normalized [x_c, y_c, w, h]
    classes: np.ndarray          # shape (N,) int32


def _index_split_files(split_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """Map stem -> image path and stem -> label path for one split."""
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    images = {
        p.stem: p
        for p in sorted(img_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    labels = {
        p.stem: p
        for p in sorted(lbl_dir.iterdir())
        if p.is_file() and p.suffix.lower() == ".txt"
    }
    return images, labels


def _parse_yolo_label_file(
    label_path: Path,
) -> Tuple[List[List[float]], List[int], List[str]]:
    """Parse one YOLO .txt annotation file and collect any format errors."""
    boxes: List[List[float]] = []
    classes: List[int] = []
    errors: List[str] = []

    raw_text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw_text:
        return boxes, classes, errors

    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) < 5:
            errors.append(f"{label_path.name}:L{line_no} malformed (<5 tokens)")
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            errors.append(f"{label_path.name}:L{line_no} non-numeric coordinate")
            continue

        if not (0 <= cls_id < NUM_CLASSES):
            errors.append(f"{label_path.name}:L{line_no} invalid class_id={cls_id}")
            continue

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(
                f"{label_path.name}:L{line_no} out-of-range box ({xc:.3f},{yc:.3f},{w:.3f},{h:.3f})"
            )
            continue

        boxes.append([xc, yc, w, h])
        classes.append(cls_id)

    return boxes, classes, errors


def _file_md5(path: Path) -> str:
    """Compute MD5 hex digest for exact duplicate image detection."""
    hasher = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_split_records(
    dataset_dir: Path,
    split: str,
    max_samples: Optional[int] = None,
    seed: int = RANDOM_SEED,
    use_stratified: bool = True,
) -> List[SampleRecord]:
    """Load validated SampleRecord objects for a split ('train', 'valid', or 'test')."""
    if use_stratified and STRATIFIED_MANIFEST_PATH.exists():
        manifest = json.loads(STRATIFIED_MANIFEST_PATH.read_text(encoding="utf-8"))
        entries = manifest["splits"][split]
        if max_samples is not None and max_samples < len(entries):
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(entries), size=max_samples, replace=False)
            entries = [entries[int(i)] for i in sorted(indices)]
        pairs = [
            (dataset_dir / item["image_rel"], dataset_dir / item["label_rel"])
            for item in entries
        ]
    else:
        split_dir = dataset_dir / split
        images_map, labels_map = _index_split_files(split_dir)
        common_stems = sorted(set(images_map) & set(labels_map))

        if max_samples is not None and max_samples < len(common_stems):
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(common_stems), size=max_samples, replace=False)
            common_stems = [common_stems[int(i)] for i in sorted(indices)]
        pairs = [(images_map[stem], labels_map[stem]) for stem in common_stems]

    records: List[SampleRecord] = []
    for img_path, lbl_path in pairs:
        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except (UnidentifiedImageError, OSError):
            continue

        boxes, classes, _ = _parse_yolo_label_file(lbl_path)
        if not boxes:
            # Skip unannotated / empty-label images for supervised detection training.
            continue

        records.append(
            SampleRecord(
                image_path=img_path,
                label_path=lbl_path,
                width=width,
                height=height,
                boxes_xywh_norm=np.asarray(boxes, dtype=np.float32),
                classes=np.asarray(classes, dtype=np.int32),
            )
        )
    return records


def create_stratified_split_manifest(
    dataset_dir: Path,
    manifest_path: Path = STRATIFIED_MANIFEST_PATH,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """Create a stratified 70/20/10 train/valid/test manifest across all valid images.

    Addresses class-imbalance / missing-class skew (e.g., 0 GLASS in raw test)
    without duplicating or modifying the original dataset directory.
    """
    from sklearn.model_selection import StratifiedShuffleSplit

    ensure_output_dirs()
    all_items: List[Tuple[str, str, int, np.ndarray]] = []
    for orig_split in ("train", "valid", "test"):
        recs = load_split_records(dataset_dir, orig_split, use_stratified=False)
        for rec in recs:
            dominant_cls = Counter(rec.classes.tolist()).most_common(1)[0][0]
            all_items.append(
                (
                    str(rec.image_path.relative_to(dataset_dir)),
                    str(rec.label_path.relative_to(dataset_dir)),
                    int(dominant_cls),
                    rec.classes,
                )
            )

    y = np.array([item[2] for item in all_items])
    indices = np.arange(len(all_items))

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(sss1.split(indices, y))

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1.0 / 3.0, random_state=seed)
    val_rel_idx, test_rel_idx = next(sss2.split(temp_idx, y[temp_idx]))
    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    splits_payload = {}
    strat_summary = {"seed": seed, "splits": {}}
    for split_name, idxs in [("train", train_idx), ("valid", val_idx), ("test", test_idx)]:
        entries = []
        box_counts = Counter()
        img_counts = Counter()
        for i in sorted(idxs.tolist()):
            img_rel, lbl_rel, _, cls_arr = all_items[i]
            entries.append({"image_rel": img_rel, "label_rel": lbl_rel})
            for c in cls_arr:
                box_counts[CLASS_ID_TO_NAME[int(c)]] += 1
            for c in set(cls_arr.tolist()):
                img_counts[CLASS_ID_TO_NAME[int(c)]] += 1
        splits_payload[split_name] = entries
        strat_summary["splits"][split_name] = {
            "num_images": len(entries),
            "total_boxes": int(sum(box_counts.values())),
            "boxes_per_class": {name: int(box_counts[name]) for name in CLASS_NAMES},
            "images_per_class": {name: int(img_counts[name]) for name in CLASS_NAMES},
        }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"seed": seed, "splits": splits_payload}, indent=2),
        encoding="utf-8",
    )
    (METRICS_DIR / "stratified_split_summary.json").write_text(
        json.dumps(strat_summary, indent=2),
        encoding="utf-8",
    )
    plot_class_balance(strat_summary, FIGURES_DIR / "class_balance_stratified.png")
    return strat_summary


def audit_dataset(dataset_dir: Path, save_outputs: bool = True) -> Dict[str, object]:
    """Run full integrity, class-balance, and duplicate checks across all splits."""
    ensure_output_dirs()
    summary: Dict[str, object] = {
        "dataset_dir": str(dataset_dir),
        "classes": CLASS_NAMES,
        "splits": {},
        "cross_split_exact_duplicates": 0,
    }
    hashes_by_split: Dict[str, Dict[str, str]] = {}

    for split in ("train", "valid", "test"):
        split_dir = dataset_dir / split
        images_map, labels_map = _index_split_files(split_dir)

        missing_labels = sorted(set(images_map) - set(labels_map))
        orphan_labels = sorted(set(labels_map) - set(images_map))
        corrupt_images: List[str] = []
        empty_labels: List[str] = []
        invalid_entries: List[str] = []
        resolutions: Counter = Counter()
        box_counts_per_class: Counter = Counter()
        img_counts_per_class: Counter = Counter()
        objects_per_image: List[int] = []
        split_hashes: Dict[str, str] = {}
        within_split_dups = 0

        for stem in sorted(set(images_map) & set(labels_map)):
            img_path = images_map[stem]
            lbl_path = labels_map[stem]

            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    resolutions[f"{im.size[0]}x{im.size[1]}"] += 1
            except (UnidentifiedImageError, OSError):
                corrupt_images.append(img_path.name)
                continue

            digest = _file_md5(img_path)
            if digest in split_hashes:
                within_split_dups += 1
            else:
                split_hashes[digest] = img_path.name

            boxes, classes, errs = _parse_yolo_label_file(lbl_path)
            invalid_entries.extend(errs)
            if not boxes:
                empty_labels.append(lbl_path.name)
                objects_per_image.append(0)
                continue

            objects_per_image.append(len(boxes))
            for c in classes:
                box_counts_per_class[CLASS_ID_TO_NAME[c]] += 1
            for c in set(classes):
                img_counts_per_class[CLASS_ID_TO_NAME[c]] += 1

        hashes_by_split[split] = split_hashes
        summary["splits"][split] = {
            "num_images": len(images_map),
            "num_labels": len(labels_map),
            "missing_label_count": len(missing_labels),
            "orphan_label_count": len(orphan_labels),
            "corrupt_image_count": len(corrupt_images),
            "empty_label_count": len(empty_labels),
            "invalid_annotation_lines": len(invalid_entries),
            "invalid_examples": invalid_entries[:10],
            "within_split_duplicate_hashes": within_split_dups,
            "total_boxes": int(sum(box_counts_per_class.values())),
            "avg_boxes_per_image": float(np.mean(objects_per_image)) if objects_per_image else 0.0,
            "max_boxes_in_image": int(max(objects_per_image)) if objects_per_image else 0,
            "multi_object_images": int(sum(1 for n in objects_per_image if n > 1)),
            "top_resolutions": dict(resolutions.most_common(5)),
            "boxes_per_class": {name: int(box_counts_per_class[name]) for name in CLASS_NAMES},
            "images_per_class": {name: int(img_counts_per_class[name]) for name in CLASS_NAMES},
        }

    # Check exact MD5 overlaps across splits (data leakage check)
    train_h = set(hashes_by_split["train"])
    val_h = set(hashes_by_split["valid"])
    test_h = set(hashes_by_split["test"])
    cross_dups = {
        "train_valid": len(train_h & val_h),
        "train_test": len(train_h & test_h),
        "valid_test": len(val_h & test_h),
    }
    summary["cross_split_exact_duplicates"] = cross_dups

    if save_outputs:
        audit_json = METRICS_DIR / "dataset_audit.json"
        audit_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        plot_class_balance(summary, FIGURES_DIR / "class_balance.png")
        plot_sample_ground_truth(dataset_dir, FIGURES_DIR / "sample_ground_truth_grid.png")

    return summary


def plot_class_balance(audit_summary: Dict[str, object], output_path: Path) -> None:
    """Save a grouped bar chart of bounding-box counts per class across splits."""
    splits_data = audit_summary["splits"]
    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for idx, split in enumerate(("train", "valid", "test")):
        counts = [splits_data[split]["boxes_per_class"][cls] for cls in CLASS_NAMES]
        bars = ax.bar(x + (idx - 1) * width, counts, width=width, label=split.capitalize())
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=15)
    ax.set_ylabel("Bounding Box Count")
    ax.set_title("Class Balance Across Train / Valid / Test Splits (Bounding Boxes)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_sample_ground_truth(
    dataset_dir: Path,
    output_path: Path,
    num_samples: int = 6,
    seed: int = RANDOM_SEED,
) -> None:
    """Draw ground-truth YOLO boxes on representative training images (1 per class)."""
    records = load_split_records(dataset_dir, "train", max_samples=500, seed=seed)
    chosen: List[SampleRecord] = []
    seen_cls = set()
    for rec in records:
        cls_id = int(rec.classes[0])
        if cls_id not in seen_cls:
            chosen.append(rec)
            seen_cls.add(cls_id)
        if len(chosen) >= num_samples:
            break

    cols = 3
    rows = max(1, (len(chosen) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    palette = [
        (46, 204, 113),
        (230, 126, 34),
        (52, 152, 219),
        (155, 89, 182),
        (241, 196, 15),
        (231, 76, 60),
    ]

    for ax, rec in zip(axes_flat, chosen):
        img = cv2.imread(str(rec.image_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h_img, w_img = img.shape[:2]

        for box, cls_id in zip(rec.boxes_xywh_norm, rec.classes):
            xc, yc, bw, bh = box
            x1 = int((xc - bw / 2.0) * w_img)
            y1 = int((yc - bh / 2.0) * h_img)
            x2 = int((xc + bw / 2.0) * w_img)
            y2 = int((yc + bh / 2.0) * h_img)
            color = palette[int(cls_id) % len(palette)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = CLASS_ID_TO_NAME[int(cls_id)]
            cv2.putText(
                img,
                label,
                (max(x1, 2), max(y1 - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        ax.imshow(img)
        ax.set_title(f"{rec.image_path.name[:24]} ({len(rec.boxes_xywh_norm)} boxes)", fontsize=9)
        ax.axis("off")

    for ax in axes_flat[len(chosen):]:
        ax.axis("off")

    fig.suptitle("Ground-Truth Bounding Box Verification (Train Split Sample)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def yolo_norm_to_xyxy_pixels(
    boxes_xywh_norm: np.ndarray,
    img_width: int,
    img_height: int,
) -> np.ndarray:
    """Convert normalized [x_c, y_c, w, h] boxes to pixel [x1, y1, x2, y2] boxes."""
    if len(boxes_xywh_norm) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    xc = boxes_xywh_norm[:, 0] * img_width
    yc = boxes_xywh_norm[:, 1] * img_height
    bw = boxes_xywh_norm[:, 2] * img_width
    bh = boxes_xywh_norm[:, 3] * img_height

    x1 = np.clip(xc - bw / 2.0, 0.0, float(img_width))
    y1 = np.clip(yc - bh / 2.0, 0.0, float(img_height))
    x2 = np.clip(xc + bw / 2.0, 0.0, float(img_width))
    y2 = np.clip(yc + bh / 2.0, 0.0, float(img_height))
    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


def build_tf_dataset(
    records: List[SampleRecord],
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 8,
    shuffle: bool = False,
    augment_fn=None,
    seed: int = RANDOM_SEED,
):
    """Build a KerasCV-compatible tf.data.Dataset yielding padded bounding_boxes dicts.

    Images are float32 in [0, 255] and boxes are pixel 'xyxy' in [0, image_size],
    matching keras_cv.models.YOLOV8Detector(..., bounding_box_format='xyxy').
    """
    import keras_cv
    import tensorflow as tf

    def _generator():
        for rec in records:
            img = Image.open(rec.image_path).convert("RGB")
            orig_w, orig_h = img.size
            img_arr = np.asarray(img, dtype=np.float32)
            boxes_xyxy = yolo_norm_to_xyxy_pixels(rec.boxes_xywh_norm, orig_w, orig_h)
            yield {
                "images": img_arr,
                "bounding_boxes": {
                    "boxes": boxes_xyxy,
                    "classes": rec.classes.astype(np.float32),
                },
            }

    output_signature = {
        "images": tf.TensorSpec(shape=(None, None, 3), dtype=tf.float32),
        "bounding_boxes": {
            "boxes": tf.TensorSpec(shape=(None, 4), dtype=tf.float32),
            "classes": tf.TensorSpec(shape=(None,), dtype=tf.float32),
        },
    }

    ds = tf.data.Dataset.from_generator(_generator, output_signature=output_signature)
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(records), 512), seed=seed, reshuffle_each_iteration=True)

    resizer = keras_cv.layers.Resizing(
        height=image_size,
        width=image_size,
        pad_to_aspect_ratio=True,
        bounding_box_format="xyxy",
    )
    ds = ds.map(resizer, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.ragged_batch(batch_size, drop_remainder=False)

    if augment_fn is not None:
        ds = ds.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)

    def _to_dense_tuple(inputs):
        boxes = keras_cv.bounding_box.to_dense(inputs["bounding_boxes"], max_boxes=400)
        return inputs["images"], boxes

    ds = ds.map(_to_dense_tuple, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the Smart Waste YOLO dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--audit", action="store_true", help="Run full dataset audit and save figures.")
    parser.add_argument("--stratify", action="store_true", help="Build stratified 70/20/10 split manifest.")
    args = parser.parse_args()

    if args.audit:
        summary = audit_dataset(args.dataset_dir, save_outputs=True)
        print(json.dumps(summary, indent=2))
    if args.stratify:
        strat = create_stratified_split_manifest(args.dataset_dir)
        print(json.dumps(strat, indent=2))
    if not args.audit and not args.stratify:
        for split in ("train", "valid", "test"):
            recs = load_split_records(args.dataset_dir, split, max_samples=5)
            print(f"{split}: loaded {len(recs)} sample records")


if __name__ == "__main__":
    main()

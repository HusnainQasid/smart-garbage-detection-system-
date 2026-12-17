"""Object-detection evaluation (Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95) & failure analysis."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import (
    CLASS_ID_TO_NAME,
    CLASS_NAMES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DATASET_DIR,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_IOU_THRESHOLD,
    FAILURES_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    NUM_CLASSES,
    RANDOM_SEED,
    ensure_output_dirs,
)
from src.data_loader import SampleRecord, load_split_records, yolo_norm_to_xyxy_pixels
from src.models import build_yolov8_detector, get_variant_config


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = np.split(boxes_a, 4, axis=1)
    bx1, by1, bx2, by2 = np.split(boxes_b, 4, axis=1)

    inter_x1 = np.maximum(ax1, bx1.T)
    inter_y1 = np.maximum(ay1, by1.T)
    inter_x2 = np.minimum(ax2, bx2.T)
    inter_y2 = np.minimum(ay2, by2.T)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b.T - inter_area + 1e-9
    return (inter_area / union).astype(np.float32)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute all-point interpolated Average Precision (COCO/VOC continuous PR area)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_detection_metrics(
    predictions: List[dict],
    ground_truths: List[dict],
    iou_thresholds: List[float],
    operating_iou: float = 0.50,
) -> Dict[str, object]:
    """Compute Precision, Recall, F1 at operating_iou and mAP across iou_thresholds."""
    per_iou_map: Dict[float, float] = {}
    per_class_ap50: Dict[str, float] = {}

    total_tp_op = 0
    total_fp_op = 0
    total_gt = sum(len(gt["classes"]) for gt in ground_truths)

    for iou_thr in iou_thresholds:
        aps: List[float] = []
        for cls_id in range(NUM_CLASSES):
            # Gather predictions and GTs for this class across images
            cls_preds = []
            gt_by_img: Dict[int, np.ndarray] = {}
            gt_used: Dict[int, np.ndarray] = {}
            num_gt_cls = 0

            for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
                gt_mask = gt["classes"] == cls_id
                gt_boxes = gt["boxes"][gt_mask]
                gt_by_img[img_idx] = gt_boxes
                gt_used[img_idx] = np.zeros(len(gt_boxes), dtype=bool)
                num_gt_cls += len(gt_boxes)

                p_mask = pred["classes"] == cls_id
                for b, s in zip(pred["boxes"][p_mask], pred["scores"][p_mask]):
                    cls_preds.append((float(s), img_idx, b))

            if num_gt_cls == 0:
                continue

            cls_preds.sort(key=lambda x: x[0], reverse=True)
            tp = np.zeros(len(cls_preds), dtype=np.float32)
            fp = np.zeros(len(cls_preds), dtype=np.float32)

            for i, (_, img_idx, p_box) in enumerate(cls_preds):
                g_boxes = gt_by_img[img_idx]
                if len(g_boxes) == 0:
                    fp[i] = 1.0
                    continue
                ious = compute_iou_matrix(p_box[None, :], g_boxes)[0]
                best_idx = int(np.argmax(ious))
                if ious[best_idx] >= iou_thr and not gt_used[img_idx][best_idx]:
                    tp[i] = 1.0
                    gt_used[img_idx][best_idx] = True
                else:
                    fp[i] = 1.0

            if abs(iou_thr - operating_iou) < 1e-6:
                total_tp_op += int(tp.sum())
                total_fp_op += int(fp.sum())

            if len(cls_preds) == 0:
                ap = 0.0
            else:
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                recalls = tp_cum / max(num_gt_cls, 1)
                precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
                ap = _compute_ap(recalls, precisions)

            aps.append(ap)
            if abs(iou_thr - 0.50) < 1e-6:
                per_class_ap50[CLASS_ID_TO_NAME[cls_id]] = round(ap, 4)

        per_iou_map[iou_thr] = float(np.mean(aps)) if aps else 0.0

    precision = total_tp_op / max(total_tp_op + total_fp_op, 1)
    recall = total_tp_op / max(total_gt, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-9)

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "mAP_50": round(per_iou_map.get(0.50, 0.0), 4),
        "mAP_50_95": round(float(np.mean(list(per_iou_map.values()))), 4),
        "per_class_AP50": per_class_ap50,
        "true_positives": total_tp_op,
        "false_positives": total_fp_op,
        "total_ground_truth_boxes": total_gt,
    }


def _resize_letterbox_np(
    image_rgb: np.ndarray,
    target_size: int,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize RGB image preserving aspect ratio onto target_size x target_size canvas."""
    h, w = image_rgb.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_size, target_size, 3), dtype=np.float32)
    canvas[:new_h, :new_w, :] = resized.astype(np.float32)
    return canvas, scale, (w, h)


def _save_failure_case(
    rec: SampleRecord,
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes_resized: np.ndarray,
    image_size: int,
    reason: str,
    out_dir: Path,
    case_idx: int,
) -> dict:
    """Save side-by-side ground truth vs prediction image for error analysis."""
    img_rgb = np.asarray(Image.open(rec.image_path).convert("RGB"))
    canvas, _, _ = _resize_letterbox_np(img_rgb, image_size)
    canvas_u8 = np.clip(canvas, 0, 255).astype(np.uint8)

    gt_vis = canvas_u8.copy()
    for b, c in zip(gt_boxes_resized, rec.classes):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(gt_vis, (x1, y1), (x2, y2), (46, 204, 113), 2)
        cv2.putText(gt_vis, f"GT:{CLASS_ID_TO_NAME[int(c)]}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (46, 204, 113), 2)

    pred_vis = canvas_u8.copy()
    for b, c, s in zip(pred_boxes, pred_classes, pred_scores):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(pred_vis, (x1, y1), (x2, y2), (231, 76, 60), 2)
        cv2.putText(pred_vis, f"{CLASS_ID_TO_NAME.get(int(c), '?')} {s:.2f}",
                    (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (231, 76, 60), 2)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].imshow(gt_vis)
    axes[0].set_title(f"Ground Truth ({len(rec.classes)} boxes)")
    axes[0].axis("off")
    axes[1].imshow(pred_vis)
    axes[1].set_title(f"Predicted ({len(pred_classes)} boxes)")
    axes[1].axis("off")
    fig.suptitle(f"Failure #{case_idx}: {reason} | {rec.image_path.name}", fontsize=10)
    fig.tight_layout()
    out_file = out_dir / f"failure_{case_idx:02d}_{rec.image_path.stem[:30]}.png"
    fig.savefig(out_file, dpi=140)
    plt.close(fig)

    return {
        "case_id": case_idx,
        "image": rec.image_path.name,
        "reason": reason,
        "gt_classes": [CLASS_ID_TO_NAME[int(c)] for c in rec.classes],
        "pred_classes": [CLASS_ID_TO_NAME.get(int(c), str(c)) for c in pred_classes],
        "pred_scores": [round(float(s), 3) for s in pred_scores],
        "figure_path": str(out_file),
    }


def evaluate_variant(
    variant_key: str,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    split: str = "test",
    image_size: int = DEFAULT_IMAGE_SIZE,
    conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    max_samples: Optional[int] = None,
    weights_path: Optional[Path] = None,
    seed: int = RANDOM_SEED,
    max_failure_cases: int = 8,
) -> Dict[str, object]:
    """Evaluate a trained YOLOv8 variant on the test (or valid) split."""
    ensure_output_dirs()
    cfg = get_variant_config(variant_key)
    ckpt = weights_path if weights_path is not None else (MODELS_DIR / cfg.checkpoint_filename)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt}. Train the model first with `python -m src.train --variant {cfg.key}`."
        )

    records = load_split_records(dataset_dir, split, max_samples=max_samples, seed=seed)
    if not records:
        raise RuntimeError(f"No records found in split '{split}' under {dataset_dir}")

    model = build_yolov8_detector(
        variant_key=cfg.key,
        confidence_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        load_pretrained_backbone=False,
        weights_path=ckpt,
    )

    predictions: List[dict] = []
    ground_truths: List[dict] = []
    failure_cases: List[dict] = []
    fail_dir = FAILURES_DIR / f"variant_{cfg.key.lower()}"
    fail_dir.mkdir(parents=True, exist_ok=True)

    # Warmup once so timing excludes graph compilation overhead.
    dummy = np.zeros((1, image_size, image_size, 3), dtype=np.float32)
    _ = model.predict(dummy, verbose=0)

    latencies_ms: List[float] = []
    for rec in records:
        img_rgb = np.asarray(Image.open(rec.image_path).convert("RGB"))
        orig_h, orig_w = img_rgb.shape[:2]
        canvas, scale, _ = _resize_letterbox_np(img_rgb, image_size)

        gt_boxes = yolo_norm_to_xyxy_pixels(rec.boxes_xywh_norm, orig_w, orig_h) * scale
        ground_truths.append({"boxes": gt_boxes, "classes": rec.classes})

        t0 = time.perf_counter()
        raw_pred = model.predict(np.expand_dims(canvas, axis=0), verbose=0)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        num_det = int(raw_pred["num_detections"][0])
        p_boxes = np.asarray(raw_pred["boxes"][0][:num_det], dtype=np.float32)
        p_classes = np.asarray(raw_pred["classes"][0][:num_det], dtype=np.int32)
        p_scores = np.asarray(raw_pred["confidence"][0][:num_det], dtype=np.float32)
        predictions.append({"boxes": p_boxes, "classes": p_classes, "scores": p_scores})

        # Collect diverse failure cases (missed detections, false positives, or misclassifications).
        if len(failure_cases) < max_failure_cases:
            reason = None
            if num_det == 0 and len(rec.classes) > 0:
                reason = "Missed all ground-truth objects (false negative)"
            elif num_det > len(rec.classes) + 1:
                reason = "Extra false-positive detections"
            elif num_det > 0 and len(rec.classes) > 0:
                ious = compute_iou_matrix(p_boxes, gt_boxes)
                max_iou = float(ious.max()) if ious.size else 0.0
                if max_iou < 0.50:
                    reason = f"Poor localization (max IoU={max_iou:.2f} < 0.50)"
                elif set(p_classes.tolist()) != set(rec.classes.tolist()):
                    reason = "Class confusion / partial miss"
            if reason is not None:
                failure_cases.append(
                    _save_failure_case(
                        rec, p_boxes, p_classes, p_scores, gt_boxes,
                        image_size, reason, fail_dir, len(failure_cases) + 1,
                    )
                )

    iou_grid = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    metrics = compute_detection_metrics(predictions, ground_truths, iou_grid, operating_iou=0.50)

    avg_ms = float(np.mean(latencies_ms))
    result = {
        "variant": cfg.key,
        "display_name": cfg.display_name,
        "split": split,
        "num_evaluated_images": len(records),
        "image_size": image_size,
        "confidence_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "checkpoint_size_mb": round(ckpt.stat().st_size / (1024 * 1024), 3),
        "total_params": int(model.count_params()),
        "avg_latency_ms": round(avg_ms, 2),
        "fps": round(1000.0 / max(avg_ms, 1e-6), 2),
        **metrics,
        "failure_cases": failure_cases,
    }

    out_json = METRICS_DIR / f"eval_{split}_variant_{cfg.key.lower()}.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved evaluation results to {out_json}")
    return result


def compare_variants(split: str = "test") -> None:
    """Create comparison summary JSON, Markdown table, and grouped bar plot."""
    ensure_output_dirs()
    records = []
    for key in ("a", "b"):
        p = METRICS_DIR / f"eval_{split}_variant_{key}.json"
        if p.exists():
            records.append(json.loads(p.read_text(encoding="utf-8")))

    if not records:
        raise FileNotFoundError("No evaluation JSONs found to compare.")

    summary_path = METRICS_DIR / "comparison_summary.json"
    summary_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    lines = [
        "| Variant | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Latency (ms/img) | Size (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        lines.append(
            f"| {r['display_name']} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1_score']:.4f} | {r['mAP_50']:.4f} | {r['mAP_50_95']:.4f} | "
            f"{r['avg_latency_ms']:.1f} | {r['checkpoint_size_mb']:.2f} |"
        )
    (METRICS_DIR / "comparison_table.md").write_text("\n".join(lines), encoding="utf-8")

    if len(records) >= 2:
        metric_keys = ["precision", "recall", "f1_score", "mAP_50", "mAP_50_95"]
        x = np.arange(len(metric_keys))
        width = 0.35
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        for idx, r in enumerate(records):
            vals = [r[k] for k in metric_keys]
            ax.bar(x + (idx - 0.5) * width, vals, width=width, label=f"Variant {r['variant']}")
        ax.set_xticks(x)
        ax.set_xticklabels(["Precision", "Recall", "F1", "mAP@0.5", "mAP@0.5:0.95"])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title(f"Variant A vs Variant B ({split} split)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "variant_comparison.png", dpi=150)
        plt.close(fig)

    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Smart Waste YOLOv8 detectors.")
    parser.add_argument("--variant", choices=["A", "B", "a", "b"])
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--conf-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    if args.variant:
        evaluate_variant(
            variant_key=args.variant.upper(),
            dataset_dir=args.dataset_dir,
            split=args.split,
            image_size=args.image_size,
            conf_threshold=args.conf_threshold,
            iou_threshold=args.iou_threshold,
            max_samples=args.max_samples,
        )
    if args.compare:
        compare_variants(split=args.split)


if __name__ == "__main__":
    main()

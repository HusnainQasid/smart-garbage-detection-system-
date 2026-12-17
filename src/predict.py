"""Inference pipeline: run detector on unseen images, draw boxes, count classes & map disposal rules."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.config import (
    CLASS_ID_TO_NAME,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_IOU_THRESHOLD,
    MODELS_DIR,
)
from src.evaluate import _resize_letterbox_np
from src.models import build_yolov8_detector, get_variant_config
from src.recycling_rules import DISPOSAL_DISCLAIMER, summarize_detections

CLASS_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "BIODEGRADABLE": (46, 204, 113),
    "CARDBOARD": (230, 126, 34),
    "GLASS": (52, 152, 219),
    "METAL": (155, 89, 182),
    "PAPER": (241, 196, 15),
    "PLASTIC": (231, 76, 60),
}


@dataclass
class DetectionItem:
    """Single detected object in original image pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    box_xyxy: Tuple[int, int, int, int]


def draw_detections(image_rgb: np.ndarray, detections: List[DetectionItem]) -> np.ndarray:
    """Draw labeled bounding boxes and confidence scores on an RGB image copy."""
    canvas = image_rgb.copy()
    thickness = max(2, min(canvas.shape[:2]) // 220)
    font_scale = max(0.5, min(canvas.shape[:2]) / 900.0)

    for det in detections:
        x1, y1, x2, y2 = det.box_xyxy
        color = CLASS_PALETTE.get(det.class_name, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        y_text = max(y1 - 6, th + 6)
        cv2.rectangle(canvas, (x1, y_text - th - 6), (x1 + tw + 6, y_text + 2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, y_text - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas


def predict_pil_image(
    model,
    pil_image: Image.Image,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> dict:
    """Run object detection on a PIL image and return annotated image, counts & rules."""
    rgb_img = np.asarray(pil_image.convert("RGB"))
    orig_h, orig_w = rgb_img.shape[:2]
    canvas, scale, _ = _resize_letterbox_np(rgb_img, image_size)

    raw = model.predict(np.expand_dims(canvas, axis=0), verbose=0)
    num_det = int(raw["num_detections"][0])
    boxes = np.asarray(raw["boxes"][0][:num_det], dtype=np.float32)
    classes = np.asarray(raw["classes"][0][:num_det], dtype=np.int32)
    scores = np.asarray(raw["confidence"][0][:num_det], dtype=np.float32)

    detections: List[DetectionItem] = []
    for box, cid, score in zip(boxes, classes, scores):
        if cid < 0:
            continue
        x1 = int(np.clip(round(box[0] / scale), 0, orig_w))
        y1 = int(np.clip(round(box[1] / scale), 0, orig_h))
        x2 = int(np.clip(round(box[2] / scale), 0, orig_w))
        y2 = int(np.clip(round(box[3] / scale), 0, orig_h))
        if x2 <= x1 or y2 <= y1:
            continue
        cls_name = CLASS_ID_TO_NAME.get(int(cid), f"CLASS_{cid}")
        detections.append(
            DetectionItem(
                class_id=int(cid),
                class_name=cls_name,
                confidence=float(score),
                box_xyxy=(x1, y1, x2, y2),
            )
        )

    annotated_rgb = draw_detections(rgb_img, detections)
    guidance = summarize_detections([d.class_name for d in detections])
    return {
        "annotated_image": Image.fromarray(annotated_rgb),
        "detections": detections,
        "guidance_by_class": guidance,
        "disclaimer": DISPOSAL_DISCLAIMER,
    }


def load_trained_detector(
    variant_key: str,
    weights_path: Optional[Path] = None,
    conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
):
    """Load trained detector weights (falls back to pretrained backbone only if requested externally)."""
    cfg = get_variant_config(variant_key)
    ckpt = weights_path if weights_path is not None else (MODELS_DIR / cfg.checkpoint_filename)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Trained weights not found at {ckpt}. Run `python -m src.train --variant {cfg.key}` first."
        )
    return build_yolov8_detector(
        variant_key=cfg.key,
        confidence_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        load_pretrained_backbone=False,
        weights_path=ckpt,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Smart Waste detection on an unseen image.")
    parser.add_argument("--variant", choices=["A", "B", "a", "b"], default="A")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--conf-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD)
    args = parser.parse_args()

    model = load_trained_detector(
        args.variant.upper(),
        weights_path=args.weights,
        conf_threshold=args.conf_threshold,
        iou_threshold=args.iou_threshold,
    )
    pil_img = Image.open(args.image)
    result = predict_pil_image(model, pil_img, image_size=args.image_size)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result["annotated_image"].save(args.output)
        print(f"Annotated image saved to {args.output}")

    payload = {
        "image": str(args.image),
        "num_detections": len(result["detections"]),
        "detections": [
            {
                "class_name": d.class_name,
                "confidence": round(d.confidence, 4),
                "box_xyxy": list(d.box_xyxy),
            }
            for d in result["detections"]
        ],
        "guidance_by_class": result["guidance_by_class"],
        "disclaimer": result["disclaimer"],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

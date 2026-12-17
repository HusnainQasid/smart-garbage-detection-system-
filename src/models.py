"""Model factory for comparing two KerasCV YOLOv8 detector variants."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.config import (
    BOUNDING_BOX_FORMAT,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    MODEL_VARIANTS,
    NUM_CLASSES,
    ModelVariantConfig,
)


def get_variant_config(variant_key: str) -> ModelVariantConfig:
    """Resolve 'A' or 'B' into a ModelVariantConfig."""
    key = variant_key.strip().upper()
    if key not in MODEL_VARIANTS:
        raise ValueError(f"Unknown variant '{variant_key}'. Expected one of {list(MODEL_VARIANTS)}.")
    return MODEL_VARIANTS[key]


def build_yolov8_detector(
    variant_key: str,
    learning_rate: Optional[float] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    load_pretrained_backbone: bool = True,
    weights_path: Optional[Path] = None,
):
    """Instantiate, configure NMS, and compile a KerasCV YOLOV8Detector.

    Variant A uses 'yolo_v8_xs_backbone_coco' (lightweight).
    Variant B uses 'yolo_v8_s_backbone_coco' (higher capacity).
    """
    import keras
    import keras_cv

    cfg = get_variant_config(variant_key)
    lr = learning_rate if learning_rate is not None else cfg.default_learning_rate

    if load_pretrained_backbone:
        model = keras_cv.models.YOLOV8Detector.from_preset(
            cfg.preset,
            num_classes=NUM_CLASSES,
            bounding_box_format=BOUNDING_BOX_FORMAT,
        )
    else:
        backbone = keras_cv.models.YOLOV8Backbone.from_preset(
            cfg.preset,
            load_weights=False,
        )
        model = keras_cv.models.YOLOV8Detector(
            num_classes=NUM_CLASSES,
            bounding_box_format=BOUNDING_BOX_FORMAT,
            backbone=backbone,
            fpn_depth=2,
        )

    # Configure Non-Maximum Suppression decoder with stated validation thresholds.
    model.prediction_decoder = keras_cv.layers.NonMaxSuppression(
        bounding_box_format=BOUNDING_BOX_FORMAT,
        from_logits=False,
        iou_threshold=iou_threshold,
        confidence_threshold=confidence_threshold,
        max_detections=50,
    )

    optimizer = keras.optimizers.Adam(learning_rate=lr, global_clipnorm=10.0)
    model.compile(
        optimizer=optimizer,
        classification_loss="binary_crossentropy",
        box_loss="ciou",
    )

    if weights_path is not None and weights_path.exists():
        model.load_weights(str(weights_path))

    return model

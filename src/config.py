"""Central configuration for the AI335L Smart Waste Detection and Sorting System."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DATA_DIR = DATA_DIR / "sample_images"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
FAILURES_DIR = RESULTS_DIR / "failures"

# Default local dataset path provided by user; override via SMART_WASTE_DATA_DIR env var.
DEFAULT_DATASET_DIR = Path(
    os.environ.get(
        "SMART_WASTE_DATA_DIR",
        r"C:\Users\ail32\Downloads\archive\GARBAGE CLASSIFICATION",
    )
)

# Dataset schema from data.yaml
CLASS_NAMES: List[str] = [
    "BIODEGRADABLE",
    "CARDBOARD",
    "GLASS",
    "METAL",
    "PAPER",
    "PLASTIC",
]
NUM_CLASSES: int = len(CLASS_NAMES)
CLASS_ID_TO_NAME: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}
CLASS_NAME_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Reproducibility & training defaults
RANDOM_SEED: int = 42
DEFAULT_IMAGE_SIZE: int = 416  # Balanced default; 640 recommended on Colab GPU
BOUNDING_BOX_FORMAT: str = "xyxy"  # Pixel coordinates [x_min, y_min, x_max, y_max]
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.35
DEFAULT_IOU_THRESHOLD: float = 0.50


@dataclass(frozen=True)
class ModelVariantConfig:
    """Configuration for a comparable YOLOv8 model variant."""

    key: str
    display_name: str
    preset: str
    backbone_description: str
    checkpoint_filename: str
    default_batch_size: int
    default_learning_rate: float


MODEL_VARIANTS: Dict[str, ModelVariantConfig] = {
    "A": ModelVariantConfig(
        key="A",
        display_name="Variant A - Lightweight (YOLOv8-XS)",
        preset="yolo_v8_xs_backbone_coco",
        backbone_description="KerasCV YOLOV8Detector with COCO-pretrained YOLOv8 Extra-Small CSPDarknet backbone",
        checkpoint_filename="variant_a_yolov8_xs.weights.h5",
        default_batch_size=8,
        default_learning_rate=1e-3,
    ),
    "B": ModelVariantConfig(
        key="B",
        display_name="Variant B - Higher Capacity (YOLOv8-S)",
        preset="yolo_v8_s_backbone_coco",
        backbone_description="KerasCV YOLOV8Detector with COCO-pretrained YOLOv8 Small CSPDarknet backbone",
        checkpoint_filename="variant_b_yolov8_s.weights.h5",
        default_batch_size=8,
        default_learning_rate=8e-4,
    ),
}


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and TensorFlow where available."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def ensure_output_dirs() -> None:
    """Ensure artifact output directories exist."""
    for path in (MODELS_DIR, FIGURES_DIR, METRICS_DIR, FAILURES_DIR, SAMPLE_DATA_DIR):
        path.mkdir(parents=True, exist_ok=True)

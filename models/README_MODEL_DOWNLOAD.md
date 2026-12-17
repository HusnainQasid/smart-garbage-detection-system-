# Trained Model Checkpoints

Per the AI335L submission guidelines:
- Checkpoints **<= 50 MB** may be committed directly into `models/` (after updating `.gitignore` exceptions if desired).
- Checkpoints **> 50 MB** should be hosted externally (Google Drive / Hugging Face / GitHub Releases) and linked below with SHA256 checksums.

## Expected Checkpoint Files

| Variant | Architecture / Preset | Expected Path | Download Link (if >50 MB) |
| :--- | :--- | :--- | :--- |
| Variant A (Lightweight) | KerasCV `YOLOV8Detector` (`yolo_v8_xs_backbone_coco`) | `models/variant_a_yolov8_xs.keras` | `<ADD_LINK_AFTER_FULL_TRAINING>` |
| Variant B (Higher Capacity) | KerasCV `YOLOV8Detector` (`yolo_v8_s_backbone_coco`) | `models/variant_b_yolov8_s.keras` | `<ADD_LINK_AFTER_FULL_TRAINING>` |

## How to Reproduce Training

- **Local CPU verification**:
  ```bash
  python -m src.train --variant A --epochs 2 --max-train-samples 64 --max-val-samples 32
  ```
- **Full GPU training (Recommended on Google Colab T4/L4)**:
  Run `notebooks/02_training_variant_a.ipynb` and `notebooks/03_training_variant_b.ipynb` using the same splits, image size (`640x640`), seed (`42`), and loss/metrics configuration.

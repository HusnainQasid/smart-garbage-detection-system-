# AI-Based Smart Waste Detection and Sorting System (AI335L)

An end-to-end **TensorFlow / Keras (KerasCV YOLOv8)** computer-vision object detection application for identifying multiple waste items in an image, counting detections per category, and mapping each category to transparent recycling, composting, or general-disposal guidance.

> **Framework note**: Built strictly on **TensorFlow + Keras + KerasCV** (`YOLOV8Detector`) to align with the AI335L TensorFlow/Keras requirement. Please confirm with your instructor that KerasCV's `YOLOV8Detector` satisfies the architecture requirement (as noted in Section 5 of the project implementation guide).

---

## Team Members

| Role | Student Name | Registration ID | GitHub / GitLab Handle |
| :--- | :--- | :--- | :--- |
| Member 1 – Dataset & Preprocessing *(Leader)* | `<TBD>` | `<TBD>` | `<TBD>` |
| Member 2 – Model Training | `<TBD>` | `<TBD>` | `<TBD>` |
| Member 3 – Evaluation & Analysis | `<TBD>` | `<TBD>` | `<TBD>` |
| Member 4 – Application & Integration | `<TBD>` | `<TBD>` | `<TBD>` |

---

## Dataset Source & Licence

- **Dataset**: `garbage-classification-3` (Version 2) — Roboflow Universe (`material-identification`)
- **URL**: https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2
- **Licence**: `CC BY 4.0`
- **Classes (`nc = 6`)**: `BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`
- **Splits**: `train` (7,324 images), `valid` (2,098 images), `test` (1,042 images) — see [data/DATASET_SOURCE_AND_LICENCE.md](data/DATASET_SOURCE_AND_LICENCE.md).

---

## Repository Structure

```text
semester_project_Deep_learning/
├── README.md
├── requirements.txt
├── .gitignore
├── GIT_LINK.txt
├── data/
│   ├── DATASET_SOURCE_AND_LICENCE.md
│   ├── download_dataset.py
│   └── sample_images/              # 12-image balanced sample + labels + data.yaml
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_training_variant_a.ipynb
│   ├── 03_training_variant_b.ipynb
│   └── 04_evaluation_and_error_analysis.ipynb
├── src/
│   ├── config.py
│   ├── data_loader.py              # Audit, split verification, tf.data pipeline
│   ├── preprocessing.py            # Resizing, box-aware augmentation & previews
│   ├── models.py                   # Variant A (YOLOv8-XS) & Variant B (YOLOv8-S)
│   ├── train.py                    # Reproducible training + callbacks
│   ├── evaluate.py                 # Precision, Recall, F1, mAP, latency, failures
│   ├── predict.py                  # Inference + box drawing + counts + rules
│   └── recycling_rules.py          # Transparent 6-class disposal guidance table
├── app/
│   └── streamlit_app.py            # Interactive upload & sorting web app
├── models/
│   └── README_MODEL_DOWNLOAD.md
├── results/
│   ├── figures/
│   ├── metrics/
│   └── failures/
└── report/
    └── REPORT_TEMPLATE.md
```

---

## Setup & Reproducibility

### 1. Create Environment (Python 3.11)

```bash
conda create -n smart_waste python=3.11 -y
conda activate smart_waste
pip install -r requirements.txt
```

### 2. Point to Dataset

By default `src/config.py` reads `C:\Users\ail32\Downloads\archive\GARBAGE CLASSIFICATION`.
Override it anytime with an environment variable or `--dataset-dir`:

```bash
set SMART_WASTE_DATA_DIR=C:\path\to\GARBAGE CLASSIFICATION
python -m data.download_dataset --verify
```

---

## Usage

### 1. Full Dataset Audit & Augmentation Preview

```bash
python -m src.data_loader --audit
python -m src.preprocessing --preview
```

Outputs are saved to `results/metrics/dataset_audit.json`, `results/figures/class_balance.png`, `results/figures/sample_ground_truth_grid.png`, and `results/figures/augmentation_preview.png`.

### 2. Train Model Variants (Fixed Seed = 42)

- **Variant A (Lightweight – `yolo_v8_xs_backbone_coco`)**:
  ```bash
  python -m src.train --variant A --epochs 30 --image-size 416 --batch-size 8
  ```
- **Variant B (Higher Capacity – `yolo_v8_s_backbone_coco`)**:
  ```bash
  python -m src.train --variant B --epochs 30 --image-size 416 --batch-size 8
  ```

> **Note for CPU-only machines**: Full 30-epoch training on 7,324 images takes several hours on CPU. Use `notebooks/02_training_variant_a.ipynb` and `notebooks/03_training_variant_b.ipynb` on Google Colab (T4 GPU) for full training, or pass `--max-train-samples` and `--epochs 2` for quick local pipeline verification.

### 3. Evaluate & Collect Failure Cases (Held-Out Test Split)

```bash
python -m src.evaluate --variant A
python -m src.evaluate --variant B
python -m src.evaluate --compare
```

### 4. Run Inference on Unseen Images

```bash
python -m src.predict --variant A --image path/to/waste_photo.jpg --output results/prediction.jpg
```

### 5. Launch the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

---

## Limitations & Ethics

- Detects **only** the 6 dataset classes (`BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`).
- Disposal advice is general guidance only; local municipal recycling rules take precedence.
- Uploaded images in the Streamlit app are processed in-memory and are not retained on disk.

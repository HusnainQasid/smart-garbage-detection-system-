# Dataset Source and Licence

## Primary Source (from `data.yaml`)

- **Project**: `garbage-classification-3` (Version 2)
- **Workspace / Publisher**: `material-identification` (Roboflow Universe)
- **Source URL**: https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2
- **Licence**: **CC BY 4.0** (Creative Commons Attribution 4.0 International)
- **Annotation Format**: YOLO normalized bounding boxes (`class_id x_center y_center width height`)
- **Number of Classes (`nc`)**: `6`
- **Class Names**:
  - `0`: `BIODEGRADABLE`
  - `1`: `CARDBOARD`
  - `2`: `GLASS`
  - `3`: `METAL`
  - `4`: `PAPER`
  - `5`: `PLASTIC`

## Split Summary (Verified Local Audit)

| Split | Image Files | Label Files |
| :--- | :---: | :---: |
| `train` | 7,324 | 7,324 |
| `valid` | 2,098 | 2,098 |
| `test` | 1,042 | 1,042 |
| **Total** | **10,464** | **10,464** |

## Citation / Attribution Note

When citing this dataset in the final report, credit the Roboflow Universe workspace `material-identification` (`garbage-classification-3`, v2) under **CC BY 4.0** and include the download date and any mirror link (if obtained via Kaggle).

## Scope & Ethical Note

- This dataset contains 6 material/waste categories (`BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`). The trained detector can only recognize these 6 classes; it does not detect unlisted categories such as e-waste, batteries, or hazardous medical waste.
- This problem and dataset are distinct from weekly AI335L lab exercises.

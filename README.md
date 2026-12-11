# Deep Learning for Secondary Caries Detection on Panoramic Radiographs

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the evaluation code and tools accompanying the paper:

> **Design and Performance Analysis of Deep Learning Models for the Preliminary Detection of Secondary Caries on Panoramic Radiographs**  
> Göktuğ Yersel, Ahmet Ekiz, Kaplan Kaplan, Alican Kuran, Neslihan Tekçe  
> *BMC Medical Imaging* (2025)

## Overview

This study develops YOLO-based deep learning models (YOLOv8 and YOLOv11) for automatic detection of secondary caries on panoramic radiographs. The best-performing model, **YOLOv11x-Crop**, uses an anatomical cropping strategy to divide panoramic images into four quadrants, achieving:

| Metric | Value |
|--------|-------|
| Precision (box level, IoU 0.5) | 0.808 (95% CI: 0.751–0.855) |
| Recall (box level, IoU 0.5) | 0.672 (95% CI: 0.614–0.727) |
| F1-Score (box level) | 0.734 |
| mAP@0.5 | 0.799 |
| Tooth-level Sensitivity | 0.692 (95% CI: 0.629–0.748) |
| Tooth-level Specificity | 0.915 (95% CI: 0.893–0.933) |
| Tooth-level PPV | 0.710 (95% CI: 0.647–0.766) |
| Tooth-level NPV | 0.908 (95% CI: 0.885–0.927) |
| Tooth-level F1-Score | 0.701 (95% CI: 0.650–0.748) |
| Tooth-level Accuracy | 0.864 (95% CI: 0.841–0.884) |
| Classification Accuracy (matched) | 97.3% (252/259) |

Tooth-level values are for secondary caries at a confidence threshold of 0.25 and an IoU matching threshold of 0.3.

## Repository Structure

```
secondary-caries-detection/
├── evaluation/
│   ├── tooth_site_level_evaluation.py   # Main evaluation script (Tables 4–6)
│   └── export_predictions.py            # Export YOLO predictions to label files
├── utils/
│   └── crop_panoramic.py                # Anatomical cropping tool (Fig. 1)
├── configs/
│   ├── yolov11x_crop.yaml               # Training configuration (Table 2)
│   └── dataset.yaml                     # Dataset YAML template
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/goktugyersel/secondary-caries-detection.git
cd secondary-caries-detection
pip install -r requirements.txt
```

## Usage

### 1. Panoramic Image Cropping

Divide panoramic radiographs into four anatomical quadrants:

```bash
# Automatic mode (center split)
python utils/crop_panoramic.py \
    --input-dir  data/panoramic_images/ \
    --output-dir data/cropped_images/ \
    --mode auto

# Interactive manual mode
python utils/crop_panoramic.py \
    --input-dir  data/panoramic_images/ \
    --output-dir data/cropped_images/ \
    --mode manual
```

### 2. Model Training

```bash
# Using Ultralytics CLI
yolo detect train \
    model=yolo11x.pt \
    data=configs/dataset.yaml \
    imgsz=640 \
    batch=16 \
    epochs=2000 \
    patience=200

# Or use the provided config
yolo detect train cfg=configs/yolov11x_crop.yaml data=configs/dataset.yaml
```

### 3. Export Predictions

Export model predictions with confidence scores for evaluation:

```bash
python evaluation/export_predictions.py \
    --model   runs/detect/yolov11x_crop/weights/best.pt \
    --img-dir data/cropped_images/test/ \
    --out-dir results/predictions/ \
    --conf 0.01
```

> **Note:** Use a very low confidence threshold (e.g., 0.01) during export so the evaluation script can apply different thresholds.

### 4. Tooth/Site-Level Evaluation

Run the full diagnostic evaluation as described in the manuscript:

```bash
python evaluation/tooth_site_level_evaluation.py \
    --gt-dir   data/cropped_images/test/labels/ \
    --pred-dir results/predictions/ \
    --iou-threshold 0.3 \
    --conf-thresholds 0.25 0.30 0.40 0.50 \
    --output-dir results/
```

This produces:
- **`threshold_sweep.csv`** — TP, FN, FP, TN, sensitivity, specificity, PPV, NPV, F1 and accuracy with 95% CIs at each confidence threshold (Table 4)
- **`confusion_matrix.csv`** — Classification confusion matrix for matched detections (Table 5)
- **`calibration.csv`** — Confidence calibration analysis (Table 6)
- **`evaluation_results.json`** — Complete results in JSON format

## Evaluation Methodology

### Greedy IoU-Based Matching

The tooth/site-level evaluation uses a greedy matching strategy:

1. Each ground-truth bounding box is treated as an individual tooth/site unit
2. For each GT box, the prediction with the highest IoU is selected (IoU ≥ 0.3)
3. One-to-one assignment is enforced (no double counting)
4. Unmatched GT secondary caries, or GT secondary caries matched to a primary caries prediction → False Negatives
5. Every secondary caries prediction that is not matched to a GT secondary caries box → one False Positive, wherever it lies (on a primary caries lesion, on a healthy tooth, as a duplicate or poorly localised detection, or on an unannotated region)
6. Healthy teeth (annotated in the test set) without any overlapping caries prediction (IoU ≥ 0.3) → True Negatives

Because false positives are counted per prediction and true negatives per healthy tooth, specificity reflects the overall false-positive burden relative to the number of healthy teeth. As a sanity check, the script asserts that TP + FP equals the number of secondary caries predictions at each threshold.

### Confidence Calibration

Matched detections are grouped into confidence bins (0.10 width), and the observed accuracy of the secondary-versus-primary classification within each bin is compared with the mean confidence score.

### Confidence Intervals

Confidence intervals for sensitivity, specificity, PPV, NPV and accuracy are computed with the Wilson score method. The confidence interval for the F1-score is estimated by bootstrap resampling (10,000 iterations, seed 42).

## Label Format

### Ground Truth (YOLO format)
```
class_idx  cx  cy  w  h
```

### Predictions (YOLO format + confidence)
```
class_idx  cx  cy  w  h  confidence
```

### Class Indices: Tooth/Site-Level Evaluation (cropped images)
Used by `evaluation/tooth_site_level_evaluation.py`:

| Index | Class |
|-------|-------|
| 0 | Primary Caries |
| 1 | Secondary Caries |
| 2 | Healthy Teeth (test set only) |

### Class Indices: Full Panoramic Annotations
Used by `configs/dataset.yaml`:

| Index | Class |
|-------|-------|
| 0 | Healthy Teeth |
| 1 | Primary Caries |
| 2 | Secondary Caries |
| 3 | Prosthetic Dental Crown |
| 4 | Implant |
| 5 | Fractured Teeth |

## Changelog

- **2026-12** — Fixed a double count of false positives in `tooth_site_level_evaluation.py`: secondary caries predictions on healthy teeth were counted twice. Corrected values at a confidence threshold of 0.25: FP 64 (was 68), specificity 0.915 (was 0.910), PPV 0.710 (was 0.698), F1 0.701 (was 0.695), accuracy 0.864 (was 0.860). Sensitivity, NPV, the confusion matrix and the calibration results are unchanged. The script now also reports TN, specificity, NPV and accuracy, uses the class indices of the cropped dataset, and checks that TP + FP equals the number of secondary caries predictions.

## Data Availability

The panoramic radiograph dataset used in this study is available from the corresponding author on reasonable request, subject to ethical approval constraints.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{yersel2025secondary,
  title={Design and Performance Analysis of Deep Learning Models for the Preliminary Detection of Secondary Caries on Panoramic Radiographs},
  author={Yersel, Göktuğ and Ekiz, Ahmet and Kaplan, Kaplan and Kuran, Alican and Tekçe, Neslihan},
  journal={BMC Medical Imaging},
  year={2025}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Contact

**Göktuğ Yersel**  
Department of Restorative Dentistry, Faculty of Dentistry, Kocaeli University  
Email: goktugyersel@gmail.com

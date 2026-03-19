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
| Precision | 0.808 (95% CI: 0.751–0.855) |
| Recall | 0.672 (95% CI: 0.614–0.727) |
| F1-Score | 0.734 |
| mAP@0.5 | 0.799 |
| Tooth-level Sensitivity | 0.661 (95% CI: 0.599–0.718) |
| Tooth-level PPV | 0.664 (95% CI: 0.602–0.721) |
| Classification Accuracy (matched) | 97.3% |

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
git clone https://github.com/<your-username>/secondary-caries-detection.git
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
- **`threshold_sweep.csv`** — Sensitivity, PPV, F1 at each confidence threshold (Table 4)
- **`confusion_matrix.csv`** — Classification confusion matrix for matched detections (Table 5)
- **`calibration.csv`** — Confidence calibration analysis (Table 6)
- **`evaluation_results.json`** — Complete results in JSON format

## Evaluation Methodology

### Greedy IoU-Based Matching

The tooth/site-level evaluation uses a greedy matching strategy:

1. Each ground-truth bounding box is treated as an individual tooth/site unit
2. For each GT box, the prediction with the highest IoU is selected (IoU ≥ 0.3)
3. One-to-one assignment is enforced (no double counting)
4. Unmatched GT secondary caries → False Negatives
5. Unmatched predicted secondary caries → False Positives

### Confidence Calibration

Predictions are grouped into confidence bins (0.10 width) and the observed classification accuracy within each bin is reported, following standard calibration assessment methodology.

### Wilson Score Confidence Intervals

All confidence intervals are computed using the Wilson score method, which provides better coverage than the Wald interval, especially for proportions near 0 or 1.

## Label Format

### Ground Truth (YOLO format)
```
class_idx  cx  cy  w  h
```

### Predictions (YOLO format + confidence)
```
class_idx  cx  cy  w  h  confidence
```

### Class Indices
| Index | Class |
|-------|-------|
| 0 | Healthy Teeth |
| 1 | Primary Caries |
| 2 | Secondary Caries |
| 3 | Prosthetic Dental Crown |
| 4 | Implant |
| 5 | Fractured Teeth |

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

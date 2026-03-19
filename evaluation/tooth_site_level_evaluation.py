"""
Tooth/Site-Level Diagnostic Evaluation for Secondary Caries Detection
=====================================================================

This script implements the tooth/site-level diagnostic evaluation described in:
    "Design and Performance Analysis of Deep Learning Models for the Preliminary
     Detection of Secondary Caries on Panoramic Radiographs"

The evaluation maps YOLO object-detection predictions to ground-truth bounding
boxes using a greedy IoU-based matching strategy, then computes:
    - Sensitivity, PPV (Positive Predictive Value), and F1-score with 95% Wilson
      score confidence intervals for secondary caries at the tooth/site level
    - Classification confusion matrix for matched detections (secondary vs. primary)
    - Confidence calibration analysis (observed accuracy per confidence bin)
    - Threshold sweep analysis (sensitivity–PPV trade-off)

Usage:
    python tooth_site_level_evaluation.py \
        --gt-dir   path/to/ground_truth/labels/ \
        --pred-dir path/to/prediction/labels/ \
        --iou-threshold 0.3 \
        --conf-thresholds 0.25 0.30 0.40 0.50 \
        --output-dir results/

Author : Göktuğ Yersel et al.
License: MIT
"""

import argparse
import os
import glob
import json
import numpy as np
import csv
from collections import defaultdict
from typing import List, Tuple, Dict, Optional


# ---------------------------------------------------------------------------
# Class index mapping (YOLO label file convention used in the study)
# ---------------------------------------------------------------------------
CLASS_NAMES = {
    0: "healthy_teeth",
    1: "primary_caries",
    2: "secondary_caries",
    3: "prosthetic_dental_crown",
    4: "implant",
    5: "fractured_teeth",
}

# Target classes for tooth-level evaluation
PRIMARY_CARIES_IDX = 1
SECONDARY_CARIES_IDX = 2


# ---------------------------------------------------------------------------
# Bounding-box utilities
# ---------------------------------------------------------------------------
def yolo_to_xyxy(cx: float, cy: float, w: float, h: float,
                 img_w: int = 1, img_h: int = 1) -> Tuple[float, float, float, float]:
    """Convert YOLO normalised (cx, cy, w, h) to (x1, y1, x2, y2) in pixels."""
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return x1, y1, x2, y2


def compute_iou(box_a: Tuple[float, ...], box_b: Tuple[float, ...]) -> float:
    """Compute Intersection over Union between two (x1, y1, x2, y2) boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# File I/O – YOLO format labels
# ---------------------------------------------------------------------------
def load_yolo_labels(label_path: str, has_confidence: bool = False) -> List[dict]:
    """
    Parse a YOLO-format label file.

    Ground-truth format  : class_idx  cx  cy  w  h
    Prediction format    : class_idx  cx  cy  w  h  confidence

    Returns a list of dicts with keys: class_idx, bbox_yolo, confidence.
    """
    entries = []
    if not os.path.isfile(label_path):
        return entries
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            conf = float(parts[5]) if has_confidence and len(parts) >= 6 else 1.0
            entries.append({
                "class_idx": cls,
                "bbox_yolo": (cx, cy, w, h),
                "confidence": conf,
            })
    return entries


# ---------------------------------------------------------------------------
# Greedy IoU-based matching (one-to-one)
# ---------------------------------------------------------------------------
def greedy_iou_matching(
    gt_boxes: List[dict],
    pred_boxes: List[dict],
    iou_threshold: float = 0.3,
    img_w: int = 640,
    img_h: int = 640,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    Match predictions to ground-truth boxes using a greedy IoU strategy.

    Algorithm (as described in the manuscript):
        1. For each ground-truth box, find the prediction with the highest IoU.
        2. Accept the match only if IoU >= iou_threshold.
        3. Enforce one-to-one assignment: once a prediction is matched, it cannot
           be matched to another ground-truth box.

    Returns:
        matched  : list of dicts {gt, pred, iou}
        unmatched_gt   : ground-truth boxes with no matching prediction (FN)
        unmatched_pred : predictions with no matching ground-truth box (FP)
    """
    # Convert to xyxy for IoU computation
    gt_xyxy = [yolo_to_xyxy(*g["bbox_yolo"], img_w, img_h) for g in gt_boxes]
    pred_xyxy = [yolo_to_xyxy(*p["bbox_yolo"], img_w, img_h) for p in pred_boxes]

    # Compute full IoU matrix
    iou_matrix = np.zeros((len(gt_boxes), len(pred_boxes)))
    for i in range(len(gt_boxes)):
        for j in range(len(pred_boxes)):
            iou_matrix[i, j] = compute_iou(gt_xyxy[i], pred_xyxy[j])

    matched = []
    matched_gt_indices = set()
    matched_pred_indices = set()

    # Greedy assignment: iterate over GT boxes, pick best available pred
    # Sort GT by max possible IoU (descending) for stable greedy results
    gt_order = sorted(range(len(gt_boxes)),
                      key=lambda i: iou_matrix[i].max() if len(pred_boxes) > 0 else 0,
                      reverse=True)

    for gt_idx in gt_order:
        if len(pred_boxes) == 0:
            break
        # Find best unmatched prediction for this GT
        best_pred_idx = -1
        best_iou = 0.0
        for pred_idx in range(len(pred_boxes)):
            if pred_idx in matched_pred_indices:
                continue
            if iou_matrix[gt_idx, pred_idx] > best_iou:
                best_iou = iou_matrix[gt_idx, pred_idx]
                best_pred_idx = pred_idx

        if best_pred_idx >= 0 and best_iou >= iou_threshold:
            matched.append({
                "gt": gt_boxes[gt_idx],
                "pred": pred_boxes[best_pred_idx],
                "iou": best_iou,
            })
            matched_gt_indices.add(gt_idx)
            matched_pred_indices.add(best_pred_idx)

    unmatched_gt = [gt_boxes[i] for i in range(len(gt_boxes)) if i not in matched_gt_indices]
    unmatched_pred = [pred_boxes[j] for j in range(len(pred_boxes)) if j not in matched_pred_indices]

    return matched, unmatched_gt, unmatched_pred


# ---------------------------------------------------------------------------
# Wilson score confidence interval
# ---------------------------------------------------------------------------
def wilson_ci(p: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n) / denom
    lower = max(0.0, centre - margin)
    upper = min(1.0, centre + margin)
    return (round(lower, 3), round(upper, 3))


# ---------------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------------
def evaluate_tooth_site_level(
    gt_dir: str,
    pred_dir: str,
    iou_threshold: float = 0.3,
    conf_threshold: float = 0.25,
    img_w: int = 640,
    img_h: int = 640,
    target_classes: Optional[List[int]] = None,
) -> dict:
    """
    Run the full tooth/site-level evaluation across all images.

    Parameters
    ----------
    gt_dir : str
        Directory containing ground-truth YOLO label files (.txt).
    pred_dir : str
        Directory containing prediction YOLO label files (.txt) with confidence.
    iou_threshold : float
        Minimum IoU for a valid match (default: 0.3 as in the manuscript).
    conf_threshold : float
        Minimum confidence score for predictions to be considered.
    img_w, img_h : int
        Image dimensions used for YOLO→xyxy conversion (default: 640x640).
    target_classes : list of int or None
        Class indices to include in evaluation. Defaults to primary + secondary.

    Returns
    -------
    dict with keys: tp, fn, fp, sensitivity, ppv, f1, ci_sensitivity, ci_ppv,
                    confusion_matrix, matched_details
    """
    if target_classes is None:
        target_classes = [PRIMARY_CARIES_IDX, SECONDARY_CARIES_IDX]

    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.txt")))

    total_tp = 0
    total_fn = 0
    total_fp = 0
    all_matched = []
    all_unmatched_gt = []
    all_unmatched_pred = []

    # Classification confusion matrix counters
    # confusion[gt_class][pred_class] = count
    confusion = defaultdict(lambda: defaultdict(int))

    for gt_file in gt_files:
        basename = os.path.basename(gt_file)
        pred_file = os.path.join(pred_dir, basename)

        gt_labels = load_yolo_labels(gt_file, has_confidence=False)
        pred_labels = load_yolo_labels(pred_file, has_confidence=True)

        # Filter by target classes
        gt_filtered = [g for g in gt_labels if g["class_idx"] in target_classes]
        pred_filtered = [p for p in pred_labels
                         if p["class_idx"] in target_classes and p["confidence"] >= conf_threshold]

        # Run matching
        matched, unmatched_gt, unmatched_pred = greedy_iou_matching(
            gt_filtered, pred_filtered, iou_threshold, img_w, img_h
        )

        # Count TP/FN/FP for secondary caries specifically
        for m in matched:
            gt_cls = m["gt"]["class_idx"]
            pred_cls = m["pred"]["class_idx"]
            confusion[gt_cls][pred_cls] += 1

            if gt_cls == SECONDARY_CARIES_IDX and pred_cls == SECONDARY_CARIES_IDX:
                total_tp += 1
            elif gt_cls == SECONDARY_CARIES_IDX and pred_cls != SECONDARY_CARIES_IDX:
                total_fn += 1  # GT is secondary but predicted as something else
            elif gt_cls != SECONDARY_CARIES_IDX and pred_cls == SECONDARY_CARIES_IDX:
                total_fp += 1  # GT is not secondary but predicted as secondary

        # Unmatched GT secondary caries → FN
        for g in unmatched_gt:
            if g["class_idx"] == SECONDARY_CARIES_IDX:
                total_fn += 1

        # Unmatched predictions for secondary caries → FP
        for p in unmatched_pred:
            if p["class_idx"] == SECONDARY_CARIES_IDX:
                total_fp += 1

        all_matched.extend(matched)
        all_unmatched_gt.extend(unmatched_gt)
        all_unmatched_pred.extend(unmatched_pred)

    # Compute metrics
    sensitivity = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    ppv = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    f1 = 2 * sensitivity * ppv / (sensitivity + ppv) if (sensitivity + ppv) > 0 else 0.0

    ci_sens = wilson_ci(sensitivity, total_tp + total_fn)
    ci_ppv = wilson_ci(ppv, total_tp + total_fp)

    return {
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "tp": total_tp,
        "fn": total_fn,
        "fp": total_fp,
        "sensitivity": round(sensitivity, 3),
        "ppv": round(ppv, 3),
        "f1": round(f1, 3),
        "ci_sensitivity": ci_sens,
        "ci_ppv": ci_ppv,
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
        "n_matched": len(all_matched),
        "n_unmatched_gt": len(all_unmatched_gt),
        "n_unmatched_pred": len(all_unmatched_pred),
    }


# ---------------------------------------------------------------------------
# Confidence calibration analysis
# ---------------------------------------------------------------------------
def confidence_calibration(
    gt_dir: str,
    pred_dir: str,
    iou_threshold: float = 0.3,
    bins: Optional[List[Tuple[float, float]]] = None,
    img_w: int = 640,
    img_h: int = 640,
    target_classes: Optional[List[int]] = None,
) -> List[dict]:
    """
    Compute confidence calibration as described in Table 6 of the manuscript.

    Groups all matched predictions into confidence bins and computes the
    observed classification accuracy within each bin.
    """
    if target_classes is None:
        target_classes = [PRIMARY_CARIES_IDX, SECONDARY_CARIES_IDX]

    if bins is None:
        bins = [
            (0.25, 0.35), (0.35, 0.45), (0.45, 0.55),
            (0.55, 0.65), (0.65, 0.75), (0.75, 0.85),
        ]

    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.txt")))

    # Collect all matched pairs with confidence
    all_pairs = []

    for gt_file in gt_files:
        basename = os.path.basename(gt_file)
        pred_file = os.path.join(pred_dir, basename)

        gt_labels = load_yolo_labels(gt_file, has_confidence=False)
        pred_labels = load_yolo_labels(pred_file, has_confidence=True)

        gt_filtered = [g for g in gt_labels if g["class_idx"] in target_classes]
        pred_filtered = [p for p in pred_labels
                         if p["class_idx"] in target_classes and p["confidence"] >= bins[0][0]]

        matched, _, _ = greedy_iou_matching(
            gt_filtered, pred_filtered, iou_threshold, img_w, img_h
        )

        for m in matched:
            all_pairs.append({
                "gt_class": m["gt"]["class_idx"],
                "pred_class": m["pred"]["class_idx"],
                "confidence": m["pred"]["confidence"],
                "correct": m["gt"]["class_idx"] == m["pred"]["class_idx"],
            })

    # Bin the results
    calibration_results = []
    for lo, hi in bins:
        bin_pairs = [p for p in all_pairs if lo <= p["confidence"] < hi]
        n = len(bin_pairs)
        if n == 0:
            calibration_results.append({
                "bin": f"[{lo:.2f}\u2013{hi:.2f})",
                "mean_confidence": None,
                "observed_accuracy": None,
                "n": 0,
            })
            continue
        mean_conf = np.mean([p["confidence"] for p in bin_pairs])
        obs_acc = np.mean([p["correct"] for p in bin_pairs])
        calibration_results.append({
            "bin": f"[{lo:.2f}\u2013{hi:.2f})",
            "mean_confidence": round(float(mean_conf), 3),
            "observed_accuracy": round(float(obs_acc), 3),
            "n": n,
        })

    return calibration_results


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def print_results(results: dict) -> None:
    """Pretty-print a single threshold's evaluation results."""
    print(f"\n{'='*65}")
    print(f"  Confidence Threshold: {results['conf_threshold']}")
    print(f"  IoU Threshold:        {results['iou_threshold']}")
    print(f"{'='*65}")
    print(f"  TP: {results['tp']}   FN: {results['fn']}   FP: {results['fp']}")
    print(f"  Sensitivity: {results['sensitivity']}  (95% CI: {results['ci_sensitivity'][0]}\u2013{results['ci_sensitivity'][1]})")
    print(f"  PPV:         {results['ppv']}  (95% CI: {results['ci_ppv'][0]}\u2013{results['ci_ppv'][1]})")
    print(f"  F1-score:    {results['f1']}")
    print(f"\n  Classification Confusion Matrix (matched detections):")
    cm = results["confusion_matrix"]
    for gt_cls, preds in sorted(cm.items()):
        gt_name = CLASS_NAMES.get(gt_cls, f"class_{gt_cls}")
        for pred_cls, count in sorted(preds.items()):
            pred_name = CLASS_NAMES.get(pred_cls, f"class_{pred_cls}")
            print(f"    GT: {gt_name:<20s} → Pred: {pred_name:<20s} : {count}")
    print(f"{'='*65}")


def save_results_csv(all_results: List[dict], output_path: str) -> None:
    """Save threshold sweep results to CSV."""
    fieldnames = ["conf_threshold", "iou_threshold", "tp", "fn", "fp",
                  "sensitivity", "ci_sensitivity_lo", "ci_sensitivity_hi",
                  "ppv", "ci_ppv_lo", "ci_ppv_hi", "f1"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "conf_threshold": r["conf_threshold"],
                "iou_threshold": r["iou_threshold"],
                "tp": r["tp"],
                "fn": r["fn"],
                "fp": r["fp"],
                "sensitivity": r["sensitivity"],
                "ci_sensitivity_lo": r["ci_sensitivity"][0],
                "ci_sensitivity_hi": r["ci_sensitivity"][1],
                "ppv": r["ppv"],
                "ci_ppv_lo": r["ci_ppv"][0],
                "ci_ppv_hi": r["ci_ppv"][1],
                "f1": r["f1"],
            })
    print(f"\nThreshold sweep results saved to: {output_path}")


def save_calibration_csv(calibration: List[dict], output_path: str) -> None:
    """Save calibration results to CSV."""
    fieldnames = ["bin", "mean_confidence", "observed_accuracy", "n"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in calibration:
            writer.writerow(row)
    print(f"Calibration results saved to: {output_path}")


def save_confusion_matrix_csv(results: dict, output_path: str) -> None:
    """Save classification confusion matrix to CSV."""
    cm = results["confusion_matrix"]
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gt_class", "gt_class_name", "pred_class", "pred_class_name", "count"])
        for gt_cls, preds in sorted(cm.items()):
            for pred_cls, count in sorted(preds.items()):
                writer.writerow([
                    gt_cls, CLASS_NAMES.get(gt_cls, f"class_{gt_cls}"),
                    pred_cls, CLASS_NAMES.get(pred_cls, f"class_{pred_cls}"),
                    count
                ])
    print(f"Confusion matrix saved to: {output_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Tooth/site-level diagnostic evaluation for secondary caries detection."
    )
    parser.add_argument("--gt-dir", required=True,
                        help="Directory with ground-truth YOLO label files (.txt)")
    parser.add_argument("--pred-dir", required=True,
                        help="Directory with prediction YOLO label files (.txt, with confidence)")
    parser.add_argument("--iou-threshold", type=float, default=0.3,
                        help="IoU matching threshold (default: 0.3)")
    parser.add_argument("--conf-thresholds", nargs="+", type=float,
                        default=[0.25, 0.30, 0.40, 0.50],
                        help="Confidence thresholds for threshold sweep")
    parser.add_argument("--img-w", type=int, default=640,
                        help="Image width for YOLO coordinate conversion")
    parser.add_argument("--img-h", type=int, default=640,
                        help="Image height for YOLO coordinate conversion")
    parser.add_argument("--output-dir", type=str, default="results",
                        help="Output directory for CSV results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Threshold sweep ----
    print("\n" + "=" * 65)
    print("  TOOTH/SITE-LEVEL EVALUATION — THRESHOLD SWEEP")
    print("=" * 65)

    all_results = []
    for conf_t in args.conf_thresholds:
        result = evaluate_tooth_site_level(
            gt_dir=args.gt_dir,
            pred_dir=args.pred_dir,
            iou_threshold=args.iou_threshold,
            conf_threshold=conf_t,
            img_w=args.img_w,
            img_h=args.img_h,
        )
        print_results(result)
        all_results.append(result)

    save_results_csv(all_results, os.path.join(args.output_dir, "threshold_sweep.csv"))

    # ---- Confusion matrix at default threshold ----
    default_result = all_results[0]  # conf = 0.25
    save_confusion_matrix_csv(default_result,
                              os.path.join(args.output_dir, "confusion_matrix.csv"))

    # ---- Confidence calibration ----
    print("\n" + "=" * 65)
    print("  CONFIDENCE CALIBRATION ANALYSIS")
    print("=" * 65)

    calibration = confidence_calibration(
        gt_dir=args.gt_dir,
        pred_dir=args.pred_dir,
        iou_threshold=args.iou_threshold,
        img_w=args.img_w,
        img_h=args.img_h,
    )
    for row in calibration:
        print(f"  {row['bin']}  mean_conf={row['mean_confidence']}  "
              f"obs_acc={row['observed_accuracy']}  n={row['n']}")

    save_calibration_csv(calibration,
                         os.path.join(args.output_dir, "calibration.csv"))

    # ---- Save full results as JSON ----
    json_output = {
        "threshold_sweep": all_results,
        "calibration": calibration,
    }
    json_path = os.path.join(args.output_dir, "evaluation_results.json")
    with open(json_path, "w") as f:
        json.dump(json_output, f, indent=2)
    print(f"\nFull results saved to: {json_path}")


if __name__ == "__main__":
    main()

"""
Tooth/Site-Level Diagnostic Evaluation for Secondary Caries Detection
=====================================================================

This script implements the tooth/site-level diagnostic evaluation described in:
    "Design and Performance Analysis of Deep Learning Models for the Preliminary
     Detection of Secondary Caries on Panoramic Radiographs"

The evaluation maps YOLO object-detection predictions to ground-truth bounding
boxes using a greedy IoU-based matching strategy, then computes:
    - Sensitivity, specificity, PPV, NPV, accuracy (95% Wilson score CIs) and
      F1-score (95% bootstrap CI) for secondary caries at the tooth/site level
    - Classification confusion matrix for matched detections (secondary vs. primary)
    - Confidence calibration analysis (observed accuracy per confidence bin)
    - Threshold sweep analysis

Label indices for the CROPPED dataset:
    0 = primary_caries
    1 = secondary_caries
    2 = healthy_teeth   (annotated in the test set only, used for TN/specificity)

Revision 2026-12-11 (bug fix):
    The previous version added `healthy_fp_secondary` to FP a second time.
    A secondary-caries prediction that overlaps a healthy tooth is never matched
    to a caries GT box, so it is already counted as FP in the unmatched-prediction
    loop. FP is now counted once per secondary-caries prediction, and a sanity
    check enforces TP + FP == number of secondary-caries predictions.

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
from typing import List, Tuple, Optional


# ---------------------------------------------------------------------------
# Class index mapping
# ---------------------------------------------------------------------------
CLASS_NAMES = {
    0: "primary_caries",
    1: "secondary_caries",
    2: "healthy_teeth",
}

PRIMARY_CARIES_IDX = 0
SECONDARY_CARIES_IDX = 1
HEALTHY_TEETH_IDX = 2


# ---------------------------------------------------------------------------
# Bounding-box utilities
# ---------------------------------------------------------------------------
def yolo_to_xyxy(cx, cy, w, h, img_w=1, img_h=1):
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return x1, y1, x2, y2


def compute_iou(box_a, box_b):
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
# File I/O
# ---------------------------------------------------------------------------
def load_yolo_labels(label_path, has_confidence=False):
    entries = []
    if not os.path.isfile(label_path):
        return entries
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls = int(parts[0])
            except ValueError:
                continue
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
def greedy_iou_matching(gt_boxes, pred_boxes, iou_threshold=0.3, img_w=640, img_h=640):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return [], gt_boxes[:], pred_boxes[:]

    gt_xyxy = [yolo_to_xyxy(*g["bbox_yolo"], img_w, img_h) for g in gt_boxes]
    pred_xyxy = [yolo_to_xyxy(*p["bbox_yolo"], img_w, img_h) for p in pred_boxes]

    iou_matrix = np.zeros((len(gt_boxes), len(pred_boxes)))
    for i in range(len(gt_boxes)):
        for j in range(len(pred_boxes)):
            iou_matrix[i, j] = compute_iou(gt_xyxy[i], pred_xyxy[j])

    matched = []
    matched_gt_indices = set()
    matched_pred_indices = set()

    gt_order = sorted(range(len(gt_boxes)),
                      key=lambda i: iou_matrix[i].max() if len(pred_boxes) > 0 else 0,
                      reverse=True)

    for gt_idx in gt_order:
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
# Check healthy GT overlap with predictions
# ---------------------------------------------------------------------------
def check_healthy_overlap(healthy_gt, pred_boxes, iou_threshold, img_w, img_h):
    fp_secondary = 0
    fp_primary = 0
    tn = 0

    for gt_box in healthy_gt:
        gt_xyxy = yolo_to_xyxy(*gt_box["bbox_yolo"], img_w, img_h)
        has_overlap = False
        best_iou = 0
        best_pred_cls = None

        for pred_box in pred_boxes:
            pred_xyxy = yolo_to_xyxy(*pred_box["bbox_yolo"], img_w, img_h)
            iou = compute_iou(gt_xyxy, pred_xyxy)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_pred_cls = pred_box["class_idx"]
                has_overlap = True

        if has_overlap:
            if best_pred_cls == SECONDARY_CARIES_IDX:
                fp_secondary += 1
            else:
                fp_primary += 1
        else:
            tn += 1

    return fp_secondary, fp_primary, tn


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------
def wilson_ci(p, n, z=1.96):
    """Wilson score 95% CI for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n) / denom
    lower = max(0.0, centre - margin)
    upper = min(1.0, centre + margin)
    return (round(lower, 3), round(upper, 3))


def f1_bootstrap_ci(tp, fn, fp, n_bootstrap=10000, seed=42, z=0.025):
    """
    Bootstrap 95% CI for F1-score.
    Resamples from the observed TP/FN/FP counts and computes F1 each time.
    """
    rng = np.random.RandomState(seed)

    # Create array of outcomes: 0=TP, 1=FN, 2=FP
    outcomes = np.array([0]*tp + [1]*fn + [2]*fp)
    n = len(outcomes)

    if n == 0:
        return (0.0, 0.0)

    f1_scores = []
    for _ in range(n_bootstrap):
        sample = rng.choice(outcomes, size=n, replace=True)
        s_tp = np.sum(sample == 0)
        s_fn = np.sum(sample == 1)
        s_fp = np.sum(sample == 2)
        sens = s_tp / (s_tp + s_fn) if (s_tp + s_fn) > 0 else 0.0
        prec = s_tp / (s_tp + s_fp) if (s_tp + s_fp) > 0 else 0.0
        f1 = 2 * sens * prec / (sens + prec) if (sens + prec) > 0 else 0.0
        f1_scores.append(f1)

    lower = np.percentile(f1_scores, 2.5)
    upper = np.percentile(f1_scores, 97.5)
    return (round(float(lower), 3), round(float(upper), 3))


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------
def evaluate_tooth_site_level(
    gt_dir, pred_dir, iou_threshold=0.3, conf_threshold=0.25,
    img_w=640, img_h=640,
):
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.txt")))

    tp = 0
    fn = 0
    fp = 0
    tn = 0

    fn_missed = 0
    fn_misclassified = 0

    confusion = defaultdict(lambda: defaultdict(int))

    total_healthy = 0
    total_primary_gt = 0
    n_secondary_preds = 0
    healthy_fp_secondary = 0
    healthy_fp_primary = 0
    healthy_tn = 0

    for gt_file in gt_files:
        basename = os.path.basename(gt_file)
        pred_file = os.path.join(pred_dir, basename)

        gt_labels = load_yolo_labels(gt_file, has_confidence=False)
        pred_labels = load_yolo_labels(pred_file, has_confidence=True)

        pred_filtered = [p for p in pred_labels if p["confidence"] >= conf_threshold]
        n_secondary_preds += sum(p["class_idx"] == SECONDARY_CARIES_IDX for p in pred_filtered)

        gt_caries = [g for g in gt_labels if g["class_idx"] in [PRIMARY_CARIES_IDX, SECONDARY_CARIES_IDX]]
        gt_healthy = [g for g in gt_labels if g["class_idx"] == HEALTHY_TEETH_IDX]
        total_healthy += len(gt_healthy)
        total_primary_gt += sum(g["class_idx"] == PRIMARY_CARIES_IDX for g in gt_caries)

        # STEP 1: Match caries GT with predictions
        matched, unmatched_gt, unmatched_pred = greedy_iou_matching(
            gt_caries, pred_filtered, iou_threshold, img_w, img_h
        )

        for m in matched:
            gt_cls = m["gt"]["class_idx"]
            pred_cls = m["pred"]["class_idx"]
            confusion[gt_cls][pred_cls] += 1

            if gt_cls == SECONDARY_CARIES_IDX:
                if pred_cls == SECONDARY_CARIES_IDX:
                    tp += 1
                else:
                    fn += 1
                    fn_misclassified += 1
            else:
                if pred_cls == SECONDARY_CARIES_IDX:
                    fp += 1

        for g in unmatched_gt:
            if g["class_idx"] == SECONDARY_CARIES_IDX:
                fn += 1
                fn_missed += 1

        for p in unmatched_pred:
            if p["class_idx"] == SECONDARY_CARIES_IDX:
                fp += 1

        # STEP 2: Check healthy GT boxes
        h_fp_sec, h_fp_pri, h_tn = check_healthy_overlap(
            gt_healthy, pred_filtered, iou_threshold, img_w, img_h
        )
        healthy_fp_secondary += h_fp_sec
        healthy_fp_primary += h_fp_pri
        healthy_tn += h_tn

    # Secondary predictions on healthy teeth are already in FP (unmatched predictions);
    # `healthy_fp_secondary` is reported as a breakdown only, not added again.
    tn += healthy_tn
    assert tp + fp == n_secondary_preds, (tp, fp, n_secondary_preds)

    # Compute metrics
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = 2 * sensitivity * ppv / (sensitivity + ppv) if (sensitivity + ppv) > 0 else 0.0
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0

    # 95% CIs
    ci_sens = wilson_ci(sensitivity, tp + fn)
    ci_spec = wilson_ci(specificity, tn + fp)
    ci_ppv = wilson_ci(ppv, tp + fp)
    ci_npv = wilson_ci(npv, tn + fn)
    ci_f1 = f1_bootstrap_ci(tp, fn, fp)
    ci_acc = wilson_ci(accuracy, total)

    return {
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "fn_missed": fn_missed,
        "fn_misclassified": fn_misclassified,
        "total_healthy_gt": total_healthy,
        "total_primary_gt": total_primary_gt,
        "n_secondary_predictions": n_secondary_preds,
        "healthy_fp_secondary": healthy_fp_secondary,
        "healthy_fp_primary": healthy_fp_primary,
        "healthy_tn": healthy_tn,
        "sensitivity": round(sensitivity, 3),
        "specificity": round(specificity, 3),
        "ppv": round(ppv, 3),
        "npv": round(npv, 3),
        "f1": round(f1, 3),
        "accuracy": round(accuracy, 3),
        "ci_sensitivity": ci_sens,
        "ci_specificity": ci_spec,
        "ci_ppv": ci_ppv,
        "ci_npv": ci_npv,
        "ci_f1": ci_f1,
        "ci_accuracy": ci_acc,
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
    }


# ---------------------------------------------------------------------------
# Confidence calibration
# ---------------------------------------------------------------------------
def confidence_calibration(gt_dir, pred_dir, iou_threshold=0.3,
                           bins=None, img_w=640, img_h=640):
    if bins is None:
        bins = [
            (0.25, 0.35), (0.35, 0.45), (0.45, 0.55),
            (0.55, 0.65), (0.65, 0.75), (0.75, 0.85),
        ]

    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.txt")))
    all_pairs = []

    for gt_file in gt_files:
        basename = os.path.basename(gt_file)
        pred_file = os.path.join(pred_dir, basename)

        gt_labels = load_yolo_labels(gt_file, has_confidence=False)
        gt_caries = [g for g in gt_labels if g["class_idx"] in [PRIMARY_CARIES_IDX, SECONDARY_CARIES_IDX]]
        pred_labels = load_yolo_labels(pred_file, has_confidence=True)
        pred_filtered = [p for p in pred_labels if p["confidence"] >= bins[0][0]]

        matched, _, _ = greedy_iou_matching(
            gt_caries, pred_filtered, iou_threshold, img_w, img_h
        )

        for m in matched:
            all_pairs.append({
                "gt_class": m["gt"]["class_idx"],
                "pred_class": m["pred"]["class_idx"],
                "confidence": m["pred"]["confidence"],
                "correct": m["gt"]["class_idx"] == m["pred"]["class_idx"],
            })

    calibration_results = []
    for lo, hi in bins:
        bin_pairs = [p for p in all_pairs if lo <= p["confidence"] < hi]
        n = len(bin_pairs)
        if n == 0:
            calibration_results.append({
                "bin": f"[{lo:.2f}-{hi:.2f})",
                "mean_confidence": None, "observed_accuracy": None, "n": 0,
            })
            continue
        mean_conf = np.mean([p["confidence"] for p in bin_pairs])
        obs_acc = np.mean([p["correct"] for p in bin_pairs])
        calibration_results.append({
            "bin": f"[{lo:.2f}-{hi:.2f})",
            "mean_confidence": round(float(mean_conf), 3),
            "observed_accuracy": round(float(obs_acc), 3),
            "n": n,
        })

    return calibration_results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def print_results(r):
    print(f"\n{'='*70}")
    print(f"  Confidence Threshold: {r['conf_threshold']}")
    print(f"  IoU Threshold:        {r['iou_threshold']}")
    print(f"{'='*70}")
    print(f"  TP: {r['tp']}   FN: {r['fn']}   FP: {r['fp']}   TN: {r['tn']}")
    print(f"  FN breakdown: {r['fn_missed']} missed, {r['fn_misclassified']} misclassified")
    print(f"  Healthy teeth: {r['total_healthy_gt']} total, "
          f"{r['healthy_tn']} TN, {r['healthy_fp_secondary']} FP(sec), "
          f"{r['healthy_fp_primary']} FP(pri)")
    print(f"{'_'*70}")
    print(f"  Sensitivity:  {r['sensitivity']}  (95% CI: {r['ci_sensitivity'][0]}-{r['ci_sensitivity'][1]})")
    print(f"  Specificity:  {r['specificity']}  (95% CI: {r['ci_specificity'][0]}-{r['ci_specificity'][1]})")
    print(f"  PPV:          {r['ppv']}  (95% CI: {r['ci_ppv'][0]}-{r['ci_ppv'][1]})")
    print(f"  NPV:          {r['npv']}  (95% CI: {r['ci_npv'][0]}-{r['ci_npv'][1]})")
    print(f"  F1-score:     {r['f1']}  (95% CI: {r['ci_f1'][0]}-{r['ci_f1'][1]})")
    print(f"  Accuracy:     {r['accuracy']}  (95% CI: {r['ci_accuracy'][0]}-{r['ci_accuracy'][1]})")
    print(f"\n  Caries Classification Confusion Matrix (matched detections):")
    print(f"  {'':20s} {'Pred Primary':>14s} {'Pred Secondary':>14s}")
    cm = r["confusion_matrix"]
    for gt_cls in [PRIMARY_CARIES_IDX, SECONDARY_CARIES_IDX]:
        gt_name = CLASS_NAMES[gt_cls]
        row = []
        for pred_cls in [PRIMARY_CARIES_IDX, SECONDARY_CARIES_IDX]:
            count = cm.get(gt_cls, {}).get(pred_cls, 0)
            row.append(f"{count:>14d}")
        print(f"  GT {gt_name:16s} {''.join(row)}")
    print(f"{'='*70}")


def save_results_csv(all_results, output_path):
    fieldnames = [
        "conf_threshold", "iou_threshold", "tp", "fn", "fp", "tn",
        "fn_missed", "fn_misclassified",
        "total_healthy_gt", "healthy_fp_secondary", "healthy_fp_primary", "healthy_tn",
        "sensitivity", "ci_sensitivity_lo", "ci_sensitivity_hi",
        "specificity", "ci_specificity_lo", "ci_specificity_hi",
        "ppv", "ci_ppv_lo", "ci_ppv_hi",
        "npv", "ci_npv_lo", "ci_npv_hi",
        "f1", "ci_f1_lo", "ci_f1_hi",
        "accuracy", "ci_accuracy_lo", "ci_accuracy_hi",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "conf_threshold": r["conf_threshold"],
                "iou_threshold": r["iou_threshold"],
                "tp": r["tp"], "fn": r["fn"], "fp": r["fp"], "tn": r["tn"],
                "fn_missed": r["fn_missed"], "fn_misclassified": r["fn_misclassified"],
                "total_healthy_gt": r["total_healthy_gt"],
                "healthy_fp_secondary": r["healthy_fp_secondary"],
                "healthy_fp_primary": r["healthy_fp_primary"],
                "healthy_tn": r["healthy_tn"],
                "sensitivity": r["sensitivity"],
                "ci_sensitivity_lo": r["ci_sensitivity"][0],
                "ci_sensitivity_hi": r["ci_sensitivity"][1],
                "specificity": r["specificity"],
                "ci_specificity_lo": r["ci_specificity"][0],
                "ci_specificity_hi": r["ci_specificity"][1],
                "ppv": r["ppv"],
                "ci_ppv_lo": r["ci_ppv"][0],
                "ci_ppv_hi": r["ci_ppv"][1],
                "npv": r["npv"],
                "ci_npv_lo": r["ci_npv"][0],
                "ci_npv_hi": r["ci_npv"][1],
                "f1": r["f1"],
                "ci_f1_lo": r["ci_f1"][0],
                "ci_f1_hi": r["ci_f1"][1],
                "accuracy": r["accuracy"],
                "ci_accuracy_lo": r["ci_accuracy"][0],
                "ci_accuracy_hi": r["ci_accuracy"][1],
            })
    print(f"\nThreshold sweep results saved to: {output_path}")


def save_calibration_csv(calibration, output_path):
    fieldnames = ["bin", "mean_confidence", "observed_accuracy", "n"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in calibration:
            writer.writerow(row)
    print(f"Calibration results saved to: {output_path}")


def save_confusion_matrix_csv(results, output_path):
    cm = results["confusion_matrix"]
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gt_class", "gt_class_name", "pred_class", "pred_class_name", "count"])
        for gt_cls in [PRIMARY_CARIES_IDX, SECONDARY_CARIES_IDX]:
            for pred_cls in [PRIMARY_CARIES_IDX, SECONDARY_CARIES_IDX]:
                count = cm.get(gt_cls, {}).get(pred_cls, 0)
                writer.writerow([gt_cls, CLASS_NAMES[gt_cls], pred_cls, CLASS_NAMES[pred_cls], count])
    print(f"Confusion matrix saved to: {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Tooth/site-level diagnostic evaluation for secondary caries detection."
    )
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument("--conf-thresholds", nargs="+", type=float, default=[0.25, 0.30, 0.40, 0.50])
    parser.add_argument("--img-w", type=int, default=640)
    parser.add_argument("--img-h", type=int, default=640)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("  TOOTH/SITE-LEVEL EVALUATION (with Specificity & NPV)")
    print("  95% CI for all metrics (Wilson score + Bootstrap for F1)")
    print("=" * 70)

    all_results = []
    for conf_t in args.conf_thresholds:
        result = evaluate_tooth_site_level(
            gt_dir=args.gt_dir, pred_dir=args.pred_dir,
            iou_threshold=args.iou_threshold, conf_threshold=conf_t,
            img_w=args.img_w, img_h=args.img_h,
        )
        print_results(result)
        all_results.append(result)

    save_results_csv(all_results, os.path.join(args.output_dir, "threshold_sweep.csv"))
    save_confusion_matrix_csv(all_results[0], os.path.join(args.output_dir, "confusion_matrix.csv"))

    print("\n" + "=" * 70)
    print("  CONFIDENCE CALIBRATION ANALYSIS")
    print("=" * 70)

    calibration = confidence_calibration(
        gt_dir=args.gt_dir, pred_dir=args.pred_dir,
        iou_threshold=args.iou_threshold,
        img_w=args.img_w, img_h=args.img_h,
    )
    for row in calibration:
        print(f"  {row['bin']}  mean_conf={row['mean_confidence']}  "
              f"obs_acc={row['observed_accuracy']}  n={row['n']}")

    save_calibration_csv(calibration, os.path.join(args.output_dir, "calibration.csv"))

    json_path = os.path.join(args.output_dir, "evaluation_results.json")
    with open(json_path, "w") as f:
        json.dump({"threshold_sweep": all_results, "calibration": calibration}, f, indent=2)
    print(f"\nFull results saved to: {json_path}")

    print("\n" + "=" * 70)
    print("  SUMMARY (Conf. Threshold = {})".format(all_results[0]["conf_threshold"]))
    print("=" * 70)
    r = all_results[0]
    print(f"  GT secondary caries: {r['tp'] + r['fn']}")
    print(f"  GT primary caries:   {r['total_primary_gt']}")
    print(f"  GT healthy teeth:    {r['total_healthy_gt']}")
    print(f"  Sensitivity: {r['sensitivity']} ({r['ci_sensitivity'][0]}-{r['ci_sensitivity'][1]})")
    print(f"  Specificity: {r['specificity']} ({r['ci_specificity'][0]}-{r['ci_specificity'][1]})")
    print(f"  PPV:         {r['ppv']} ({r['ci_ppv'][0]}-{r['ci_ppv'][1]})")
    print(f"  NPV:         {r['npv']} ({r['ci_npv'][0]}-{r['ci_npv'][1]})")
    print(f"  F1:          {r['f1']} ({r['ci_f1'][0]}-{r['ci_f1'][1]})")
    print(f"  Accuracy:    {r['accuracy']} ({r['ci_accuracy'][0]}-{r['ci_accuracy'][1]})")
    print("=" * 70)


if __name__ == "__main__":
    main()

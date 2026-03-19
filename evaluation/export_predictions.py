"""
Export YOLO Predictions to Label Files
=======================================

This script runs inference with a trained YOLO model (YOLOv8/YOLOv11)
and exports predictions as YOLO-format label files with confidence scores,
compatible with the tooth_site_level_evaluation.py script.

Output format per line:
    class_idx  cx  cy  w  h  confidence

Usage:
    python export_predictions.py \
        --model   path/to/best.pt \
        --img-dir path/to/test/images/ \
        --out-dir path/to/prediction/labels/ \
        --img-size 640 \
        --conf 0.01

Note: Use a very low confidence threshold (e.g., 0.01) during export so
that the evaluation script can apply different thresholds during analysis.
"""

import argparse
import os
import glob
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError(
        "ultralytics is required. Install with: pip install ultralytics"
    )


def export_predictions(
    model_path: str,
    img_dir: str,
    out_dir: str,
    img_size: int = 640,
    conf_threshold: float = 0.01,
    device: str = "",
) -> None:
    """
    Run YOLO inference and save predictions as label files.

    Parameters
    ----------
    model_path : str
        Path to the trained YOLO model (.pt file).
    img_dir : str
        Directory containing test images.
    out_dir : str
        Output directory for prediction label files.
    img_size : int
        Inference image size (default: 640).
    conf_threshold : float
        Minimum confidence to export (default: 0.01 to keep all detections).
    device : str
        Device for inference ('', 'cpu', '0', etc.).
    """
    os.makedirs(out_dir, exist_ok=True)

    model = YOLO(model_path)

    # Supported image extensions
    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    img_files = sorted([
        f for f in glob.glob(os.path.join(img_dir, "*"))
        if Path(f).suffix.lower() in img_extensions
    ])

    print(f"Found {len(img_files)} images in {img_dir}")
    print(f"Model: {model_path}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"Output directory: {out_dir}")

    for img_path in img_files:
        results = model.predict(
            source=img_path,
            imgsz=img_size,
            conf=conf_threshold,
            device=device,
            verbose=False,
        )

        # Get image stem for label filename
        stem = Path(img_path).stem
        label_path = os.path.join(out_dir, f"{stem}.txt")

        with open(label_path, "w") as f:
            for result in results:
                boxes = result.boxes
                if boxes is None or len(boxes) == 0:
                    continue
                for i in range(len(boxes)):
                    cls_idx = int(boxes.cls[i].item())
                    conf = float(boxes.conf[i].item())
                    # xywhn = normalised (cx, cy, w, h)
                    xywhn = boxes.xywhn[i].tolist()
                    cx, cy, w, h = xywhn
                    f.write(f"{cls_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {conf:.6f}\n")

    print(f"\nPredictions exported for {len(img_files)} images → {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Export YOLO predictions as label files with confidence scores."
    )
    parser.add_argument("--model", required=True,
                        help="Path to trained YOLO model (.pt)")
    parser.add_argument("--img-dir", required=True,
                        help="Directory containing test images")
    parser.add_argument("--out-dir", required=True,
                        help="Output directory for prediction label files")
    parser.add_argument("--img-size", type=int, default=640,
                        help="Inference image size (default: 640)")
    parser.add_argument("--conf", type=float, default=0.01,
                        help="Min confidence to export (default: 0.01)")
    parser.add_argument("--device", type=str, default="",
                        help="Inference device (default: auto)")
    args = parser.parse_args()

    export_predictions(
        model_path=args.model,
        img_dir=args.img_dir,
        out_dir=args.out_dir,
        img_size=args.img_size,
        conf_threshold=args.conf,
        device=args.device,
    )


if __name__ == "__main__":
    main()

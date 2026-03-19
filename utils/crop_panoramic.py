"""
Panoramic Radiograph Anatomical Cropping Tool
==============================================

This script implements the manual anatomical cropping strategy described in
the manuscript, which divides panoramic radiographs into four quadrant regions
(upper right, upper left, lower right, lower left) to remove non-dental
structures and enhance the model's learning capacity.

The tool uses OpenCV for interactive region selection.

Usage:
    python crop_panoramic.py \
        --input-dir  path/to/panoramic_images/ \
        --output-dir path/to/cropped_images/ \
        --mode manual

    # For batch processing with predefined crop ratios
    python crop_panoramic.py \
        --input-dir  path/to/panoramic_images/ \
        --output-dir path/to/cropped_images/ \
        --mode auto \
        --horizontal-split 0.5 \
        --vertical-split 0.5
"""

import argparse
import os
import glob
import json
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    raise ImportError(
        "opencv-python and numpy are required. Install with: "
        "pip install opencv-python numpy"
    )


# ---------------------------------------------------------------------------
# Interactive (manual) cropping
# ---------------------------------------------------------------------------
class ManualCropper:
    """Interactive tool for manual selection of four anatomical quadrants."""

    def __init__(self):
        self.points = []
        self.current_image = None

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            cv2.circle(self.current_image, (x, y), 5, (0, 0, 255), -1)
            if len(self.points) > 1:
                cv2.line(self.current_image, self.points[-2], self.points[-1],
                         (0, 255, 0), 2)
            cv2.imshow("Select Regions", self.current_image)

    def select_regions(self, image: np.ndarray) -> dict:
        """
        Interactive selection of the four anatomical regions.

        Instructions:
            1. Click the center point (horizontal + vertical split)
            2. Press 'q' to confirm
            3. The image is divided into four quadrants based on the click point.

        Returns dict with crop coordinates for each quadrant.
        """
        self.current_image = image.copy()
        self.points = []
        h, w = image.shape[:2]

        cv2.namedWindow("Select Regions", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Select Regions", min(1200, w), min(600, h))
        cv2.setMouseCallback("Select Regions", self.mouse_callback)

        print("Click the CENTER POINT to divide the image into 4 quadrants.")
        print("Press 'q' to confirm, 'r' to reset.")

        while True:
            cv2.imshow("Select Regions", self.current_image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") and len(self.points) >= 1:
                break
            elif key == ord("r"):
                self.points = []
                self.current_image = image.copy()

        cv2.destroyAllWindows()

        cx, cy = self.points[0]
        regions = {
            "upper_right": (cx, 0, w, cy),
            "upper_left":  (0, 0, cx, cy),
            "lower_right": (cx, cy, w, h),
            "lower_left":  (0, cy, cx, h),
        }
        return regions


# ---------------------------------------------------------------------------
# Automatic cropping (predefined ratios)
# ---------------------------------------------------------------------------
def auto_crop_regions(
    image: np.ndarray,
    h_split: float = 0.5,
    v_split: float = 0.5,
) -> dict:
    """
    Divide image into four quadrants based on split ratios.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    h_split : float
        Horizontal split ratio (0.5 = center).
    v_split : float
        Vertical split ratio (0.5 = center).

    Returns
    -------
    dict with crop coordinates (x1, y1, x2, y2) for each quadrant.
    """
    h, w = image.shape[:2]
    cx = int(w * h_split)
    cy = int(h * v_split)
    return {
        "upper_right": (cx, 0, w, cy),
        "upper_left":  (0, 0, cx, cy),
        "lower_right": (cx, cy, w, h),
        "lower_left":  (0, cy, cx, h),
    }


# ---------------------------------------------------------------------------
# Crop and save
# ---------------------------------------------------------------------------
def crop_and_save(
    image: np.ndarray,
    regions: dict,
    stem: str,
    output_dir: str,
    min_size: int = 50,
) -> list:
    """Crop image into regions and save each as a separate file."""
    saved = []
    for region_name, (x1, y1, x2, y2) in regions.items():
        crop = image[y1:y2, x1:x2]
        if crop.shape[0] < min_size or crop.shape[1] < min_size:
            print(f"  Skipping {region_name}: too small ({crop.shape})")
            continue
        out_name = f"{stem}_{region_name}.png"
        out_path = os.path.join(output_dir, out_name)
        cv2.imwrite(out_path, crop)
        saved.append({
            "filename": out_name,
            "region": region_name,
            "crop_coords": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "original_stem": stem,
        })
    return saved


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Crop panoramic radiographs into four anatomical quadrants."
    )
    parser.add_argument("--input-dir", required=True,
                        help="Directory with panoramic radiograph images")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for cropped images")
    parser.add_argument("--mode", choices=["manual", "auto"], default="auto",
                        help="Cropping mode: manual (interactive) or auto (ratio-based)")
    parser.add_argument("--horizontal-split", type=float, default=0.5,
                        help="Horizontal split ratio for auto mode (default: 0.5)")
    parser.add_argument("--vertical-split", type=float, default=0.5,
                        help="Vertical split ratio for auto mode (default: 0.5)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    img_files = sorted([
        f for f in glob.glob(os.path.join(args.input_dir, "*"))
        if Path(f).suffix.lower() in img_extensions
    ])

    print(f"Found {len(img_files)} images")
    print(f"Mode: {args.mode}")

    cropper = ManualCropper() if args.mode == "manual" else None
    all_metadata = []

    for img_path in img_files:
        stem = Path(img_path).stem
        image = cv2.imread(img_path)
        if image is None:
            print(f"Could not read: {img_path}")
            continue

        print(f"Processing: {stem}")

        if args.mode == "manual":
            regions = cropper.select_regions(image)
        else:
            regions = auto_crop_regions(
                image, args.horizontal_split, args.vertical_split
            )

        saved = crop_and_save(image, regions, stem, args.output_dir)
        all_metadata.extend(saved)

    # Save metadata for annotation mapping
    meta_path = os.path.join(args.output_dir, "crop_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(all_metadata, f, indent=2)
    print(f"\nMetadata saved to: {meta_path}")
    print(f"Total cropped images: {len(all_metadata)}")


if __name__ == "__main__":
    main()

"""Calibrate damage-detector thresholds from ROI-labelled training images.

The training data provides **belt-ROI polygon annotations** (class ``belt_roi``)
rather than explicit damage bounding boxes.  Direct supervised training of an
object detector is therefore not possible with this label format.

Instead, we treat the task as **anomaly detection** and calibrate per-channel
thresholds from the statistical distribution of feature responses *inside* the
labelled ROI regions.  A pixel whose response exceeds the calibrated quantile
is considered anomalous (potentially damaged).

The calibration procedure:

1. For each training image with a matching label file, extract the belt ROI
   polygon and compute a binary mask.
2. Compute four feature maps within the ROI:
   a. Multi-scale Difference-of-Gaussians (DoG) response.
   b. Sobel gradient magnitude.
   c. Local contrast inside the edge band.
   d. CIE-LAB colour deviation from the local mean.
   e. Local texture variance.
3. Pool feature values across the full training set (sub-sampled for memory
   efficiency) and compute high-quantile thresholds — values above these
   quantiles are treated as anomalies at inference time.
4. Save the resulting ``DetectorConfig`` to a JSON file.

Usage
-----
::

    python train.py \\
        --image_dir train/train/train/images \\
        --label_dir train/train/train/labels \\
        --weights_out model_weights/weights.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

from src.damage_detector import (
    DetectorConfig,
    _colour_deviation,
    _local_variance,
    _multi_scale_dog,
    parse_yolo_polygon,
    polygon_to_mask,
    save_config,
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the calibration script."""
    parser = argparse.ArgumentParser(
        description="Calibrate detector thresholds from ROI-labeled images."
    )
    parser.add_argument(
        "--image_dir", type=Path,
        default=Path("train/train/train/images"),
        help="Directory containing training images.",
    )
    parser.add_argument(
        "--label_dir", type=Path,
        default=Path("train/train/train/labels"),
        help="Directory containing ROI polygon labels in YOLO format.",
    )
    parser.add_argument(
        "--weights_out", type=Path,
        default=Path("model_weights/weights.json"),
        help="Path to output model weights/config JSON.",
    )
    parser.add_argument(
        "--edge_band_px", type=int, default=40,
        help="Width of edge band (px) for edge-damage calibration.",
    )
    return parser


def _sample(arr: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sub-sample *arr* to at most *n* elements."""
    if arr.size <= n:
        return arr.astype(np.float32)
    return arr[rng.choice(arr.size, n, replace=False)].astype(np.float32)


def main() -> None:
    args = build_parser().parse_args()

    image_paths = sorted([
        p for p in args.image_dir.glob("*.jpg")
        if (args.label_dir / f"{p.stem}.txt").exists()
    ])
    if not image_paths:
        raise FileNotFoundError(
            f"No matching images+labels in {args.image_dir} & {args.label_dir}"
        )

    rng = np.random.default_rng(42)
    dog_vals: List[np.ndarray] = []
    grad_vals: List[np.ndarray] = []
    contrast_vals: List[np.ndarray] = []
    colour_vals: List[np.ndarray] = []
    texture_vals: List[np.ndarray] = []
    roi_areas: List[int] = []

    dog_sigmas = [(1.2, 4.0), (1.6, 5.5), (2.5, 8.0)]

    print(f"Calibrating from {len(image_paths)} images …")

    for idx, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        polygon = parse_yolo_polygon(
            args.label_dir / f"{image_path.stem}.txt", image.shape
        )
        mask = polygon_to_mask((h, w), polygon)
        roi = mask > 0
        if not np.any(roi):
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # -- DoG -----------------------------------------------------------
        dog = _multi_scale_dog(enhanced, dog_sigmas)
        dog_vals.append(_sample(dog[roi], 12000, rng))

        # -- Gradient ------------------------------------------------------
        gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.convertScaleAbs(cv2.magnitude(gx, gy))
        grad_vals.append(_sample(grad[roi], 12000, rng))

        # -- Edge-band contrast --------------------------------------------
        local_bg = cv2.GaussianBlur(enhanced, (0, 0), 6.0)
        contrast = cv2.absdiff(enhanced, local_bg)
        dist = cv2.distanceTransform(roi.astype(np.uint8), cv2.DIST_L2, 3)
        edge_band = (dist > 0) & (dist <= float(args.edge_band_px))
        if np.any(edge_band):
            contrast_vals.append(_sample(contrast[edge_band], 8000, rng))

        # -- Colour deviation (LAB) ----------------------------------------
        col_dev = _colour_deviation(image, roi)
        colour_vals.append(_sample(col_dev[roi], 10000, rng))

        # -- Texture variance ----------------------------------------------
        tex = _local_variance(enhanced, ksize=15)
        texture_vals.append(_sample(tex[roi].ravel(), 10000, rng))

        roi_areas.append(int(np.count_nonzero(roi)))

        if (idx + 1) % 50 == 0:
            print(f"  processed {idx + 1}/{len(image_paths)}")

    # -- Aggregate ---------------------------------------------------------
    def _cat(arrs: List[np.ndarray]) -> np.ndarray:
        return np.concatenate(arrs).astype(np.float32) if arrs else np.array([0.0])

    hp = _cat(dog_vals)
    gm = _cat(grad_vals)
    ec = _cat(contrast_vals)
    cd = _cat(colour_vals)
    tv = _cat(texture_vals)

    if hp.size < 10:
        raise RuntimeError("Insufficient data for calibration.")

    # -- Build config with quantile-based thresholds -----------------------
    cfg = DetectorConfig(
        scratch_thresh=float(np.quantile(hp, 0.993)),
        gradient_thresh=float(np.quantile(gm, 0.993)),
        edge_contrast_thresh=float(np.quantile(ec, 0.990)),
        edge_band_px=args.edge_band_px,
        scratch_min_area=max(400, int(np.quantile(roi_areas, 0.05) * 0.00008)),
        edge_min_area=max(600, int(np.quantile(roi_areas, 0.05) * 0.00012)),
        colour_thresh=float(np.quantile(cd, 0.992)),
        colour_min_area=400,
        texture_var_thresh=float(np.quantile(tv, 0.993)),
        texture_min_area=350,
        scratch_min_aspect=1.5,
        max_box_fraction=0.04,
        merge_iou_thresh=0.20,
        nms_iou_thresh=0.45,
        min_confidence=0.15,
        dog_sigmas=dog_sigmas,
    )

    save_config(cfg, args.weights_out)

    print(f"\nCalibration complete — saved to: {args.weights_out}")
    print("Thresholds:")
    for k, v in cfg.to_dict().items():
        if isinstance(v, float):
            print(f"  {k:24s} = {v:.2f}")
        else:
            print(f"  {k:24s} = {v}")


if __name__ == "__main__":
    main()

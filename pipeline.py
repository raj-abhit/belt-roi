"""Conveyor belt damage detection — inference pipeline.

Usage
-----
::

    python pipeline.py --image_dir <path> --output_dir <path>

This produces, for every image in ``--image_dir``:

* An annotated JPEG with colour-coded bounding boxes.
* A JSON file with the same stem containing detection coordinates.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import cv2

from src.damage_detector import (
    Detection,
    draw_detections,
    find_label_path,
    infer_damage,
    load_config,
    parse_yolo_polygon,
    polygon_to_mask,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Conveyor belt damage inference pipeline."
    )
    parser.add_argument(
        "--image_dir", type=Path, required=True,
        help="Path to folder containing images.",
    )
    parser.add_argument(
        "--output_dir", type=Path, required=True,
        help="Path to save annotated images and JSON files.",
    )
    parser.add_argument(
        "--weights_path", type=Path,
        default=Path("model_weights/weights.json"),
        help="Path to model weights/config JSON.",
    )
    parser.add_argument(
        "--label_dir", type=Path, default=None,
        help="Optional label directory with ROI polygons.  "
             "Falls back to a sibling 'labels/' folder if absent.",
    )
    return parser


def _to_output_json(
    dets: List[Detection],
) -> Dict[str, Dict[str, object]]:
    """Convert detections to the assignment output format.

    Each detection entry contains ``bbox_coordinates`` (required) plus
    ``confidence`` and ``damage_type`` for richer analysis.
    """
    out: Dict[str, Dict[str, object]] = {}
    for i, d in enumerate(dets, start=1):
        out[str(i)] = {
            "bbox_coordinates": [d.x1, d.y1, d.x2, d.y2],
            "confidence": round(d.confidence, 4),
            "damage_type": d.label,
        }
    return out


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.weights_path)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths = sorted(
        p for p in args.image_dir.iterdir()
        if p.suffix.lower() in image_exts
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.image_dir}")

    total_dets = 0
    t_start = time.perf_counter()

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        label_path = find_label_path(image_path, args.label_dir)
        polygon = parse_yolo_polygon(label_path, image.shape) if label_path else None
        roi_mask = polygon_to_mask(image.shape[:2], polygon)

        dets = infer_damage(image, roi_mask, cfg)
        total_dets += len(dets)

        annotated = draw_detections(image, dets)
        out_img = args.output_dir / f"{image_path.stem}.jpg"
        out_json = args.output_dir / f"{image_path.stem}.json"

        cv2.imwrite(str(out_img), annotated)
        out_json.write_text(
            json.dumps(_to_output_json(dets), indent=2), encoding="utf-8"
        )

    elapsed = time.perf_counter() - t_start
    n = len(image_paths)
    print(f"Processed {n} images in {elapsed:.1f}s ({elapsed/max(n,1):.3f}s/img)")
    print(f"Total detections: {total_dets}  ({total_dets/max(n,1):.1f} avg/image)")
    print(f"Outputs → {args.output_dir}")


if __name__ == "__main__":
    main()

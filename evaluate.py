"""Evaluate detection quality using mF1@0.5:0.95 (COCO-style).

This script computes the **Mean F1 Score** at IoU thresholds from 0.50 to 0.95
(step 0.05), using greedy IoU matching between predicted and ground-truth boxes.

Usage
-----
::

    python evaluate.py --pred_dir outputs --gt_dir <ground_truth_labels>

Ground truth can be provided as YOLO-format ``.txt`` files (normalized coords)
or as ``.json`` files in the same format produced by ``pipeline.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


BBox = Tuple[float, float, float, float]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute mF1@0.5:0.95 with greedy IoU matching.")
    parser.add_argument(
        "--pred_dir",
        type=Path,
        required=True,
        help="Directory with prediction JSON files (<image_name>.json).",
    )
    parser.add_argument(
        "--gt_dir",
        type=Path,
        required=True,
        help="Directory with GT labels (.txt in YOLO bbox/polygon format, or JSON).",
    )
    parser.add_argument("--image_width", type=int, default=3840, help="Image width for YOLO normalized GT parsing.")
    parser.add_argument("--image_height", type=int, default=2160, help="Image height for YOLO normalized GT parsing.")
    return parser


def iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / max(union, 1e-9))


def greedy_match(preds: Sequence[BBox], gts: Sequence[BBox], thr: float) -> Tuple[int, int, int]:
    matched_gt = set()
    tp = 0
    fp = 0
    for p in preds:
        best_iou = -1.0
        best_j = -1
        for j, gt in enumerate(gts):
            if j in matched_gt:
                continue
            ov = iou(p, gt)
            if ov > best_iou:
                best_iou = ov
                best_j = j
        if best_j >= 0 and best_iou >= thr:
            tp += 1
            matched_gt.add(best_j)
        else:
            fp += 1
    fn = len(gts) - len(matched_gt)
    return tp, fp, fn


def f1(tp: int, fp: int, fn: int) -> float:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def load_pred_json(path: Path) -> List[BBox]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    boxes: List[BBox] = []
    for v in data.values():
        x1, y1, x2, y2 = v["bbox_coordinates"]
        boxes.append((float(x1), float(y1), float(x2), float(y2)))
    return boxes


def parse_yolo_line_to_bbox(line: str, w: int, h: int) -> BBox:
    parts = line.split()
    vals = [float(v) for v in parts[1:]]
    if len(vals) == 4:
        xc, yc, bw, bh = vals
        x1 = (xc - bw / 2.0) * w
        y1 = (yc - bh / 2.0) * h
        x2 = (xc + bw / 2.0) * w
        y2 = (yc + bh / 2.0) * h
        return (x1, y1, x2, y2)
    if len(vals) >= 6 and len(vals) % 2 == 0:
        xs = vals[0::2]
        ys = vals[1::2]
        return (min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h)
    raise ValueError(f"Unsupported YOLO label format in line: {line[:80]}")


def load_gt_file(path: Path, w: int, h: int) -> List[BBox]:
    if not path.exists():
        return []
    if path.suffix.lower() == ".json":
        return load_pred_json(path)
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    boxes = [parse_yolo_line_to_bbox(ln, w, h) for ln in lines]
    return boxes


def main() -> None:
    args = build_parser().parse_args()
    pred_files = sorted(args.pred_dir.glob("*.json"))
    if not pred_files:
        raise FileNotFoundError(f"No prediction JSON files found in {args.pred_dir}")

    thresholds = np.round(np.arange(0.50, 0.951, 0.05), 2).tolist()
    per_thr_f1: Dict[float, float] = {}

    for thr in thresholds:
        total_tp, total_fp, total_fn = 0, 0, 0
        for pred_file in pred_files:
            stem = pred_file.stem
            gt_txt = args.gt_dir / f"{stem}.txt"
            gt_json = args.gt_dir / f"{stem}.json"
            gt_file = gt_txt if gt_txt.exists() else gt_json
            preds = load_pred_json(pred_file)
            gts = load_gt_file(gt_file, args.image_width, args.image_height) if gt_file.exists() else []
            tp, fp, fn = greedy_match(preds, gts, thr)
            total_tp += tp
            total_fp += fp
            total_fn += fn
        per_thr_f1[thr] = f1(total_tp, total_fp, total_fn)

    mf1 = float(np.mean(list(per_thr_f1.values())))
    print("F1 by IoU threshold:")
    for thr in thresholds:
        print(f"  IoU {thr:.2f}: {per_thr_f1[thr]:.4f}")
    print(f"\nmF1@0.5:0.95 = {mf1:.4f}")


if __name__ == "__main__":
    main()


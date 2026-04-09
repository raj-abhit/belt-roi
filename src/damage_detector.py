"""Conveyor belt damage detector — multi-scale anomaly detection approach.

This module implements a classical computer-vision pipeline to detect surface
damage (scratches, edge wear, discoloration) on conveyor belts captured by
overhead cameras.  The pipeline is intentionally **model-free**: the training
data provides only belt-ROI polygon annotations, *not* explicit damage bounding
boxes, so a supervised object detector cannot be trained directly.  Instead we
treat damage as a *local anomaly* — a region whose texture, gradient, or colour
properties deviate significantly from the surrounding belt surface.

Algorithm overview
------------------
1. **Pre-processing** — CLAHE contrast enhancement on the luminance channel.
2. **Multi-scale Difference-of-Gaussians (DoG)** — highlights fine scratches at
   three scale pairs (σ = 1.2/4.0, 1.6/5.5, 2.5/8.0).  Maxima across scales
   form the scratch-response map.
3. **Gradient magnitude** — Sobel operator detects strong intensity transitions
   (cuts, cracks).
4. **Edge-band contrast** — local intensity deviation inside a narrow band near
   the ROI boundary catches edge damage / fraying.
5. **Colour anomaly** — per-channel deviation in the CIE-LAB space flags
   discoloration, rust, or foreign material.
6. **Local texture variance** — sliding-window variance detects rough / pitted
   surface patches that the other channels may miss.
7. **Connected-component analysis** — thresholded feature maps are segmented,
   tiny / oversized regions are discarded, and a confidence score is assigned
   to each remaining component based on feature intensity.
8. **IoU-based merge + NMS** — overlapping boxes from different channels are
   merged, then non-maximum suppression selects the strongest detections.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
BBox = Tuple[int, int, int, int]   # (x1, y1, x2, y2) – absolute pixels


class Detection(NamedTuple):
    """Single damage detection with confidence."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str          # "scratch" | "edge_damage" | "discoloration" | "texture"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class DetectorConfig:
    """Detector hyper-parameters.

    These values are calibrated from training data by ``train.py`` and stored
    as a lightweight JSON file in ``model_weights/``.

    Multi-scale DoG sigma pairs and colour thresholds were chosen empirically
    and can be overridden at inference time.
    """

    # --- scratch / crack channel -------------------------------------------
    scratch_thresh: float = 30.0         # DoG response threshold
    gradient_thresh: float = 140.0       # Sobel magnitude threshold
    scratch_min_area: int = 600          # min connected-component area (px²)
    scratch_min_aspect: float = 1.5      # min elongation (length / width)

    # --- edge-damage channel -----------------------------------------------
    edge_contrast_thresh: float = 55.0   # local contrast inside edge band
    edge_band_px: int = 40               # distance-from-boundary band width
    edge_min_area: int = 800             # min area for edge detections

    # --- colour anomaly channel --------------------------------------------
    colour_thresh: float = 18.0          # LAB deviation from local mean
    colour_min_area: int = 500

    # --- texture variance channel ------------------------------------------
    texture_var_thresh: float = 900.0    # local variance threshold
    texture_min_area: int = 400

    # --- general -----------------------------------------------------------
    max_box_fraction: float = 0.04       # max detection area / ROI area
    merge_iou_thresh: float = 0.20       # IoU for merging overlapping dets
    nms_iou_thresh: float = 0.45         # IoU for non-max suppression
    min_confidence: float = 0.15         # post-NMS confidence gate

    # --- multi-scale DoG sigmas (low, high) --------------------------------
    dog_sigmas: List[Tuple[float, float]] = field(
        default_factory=lambda: [(1.2, 4.0), (1.6, 5.5), (2.5, 8.0)]
    )

    # -------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Dict) -> "DetectorConfig":
        """Create a config from a JSON-compatible dict, ignoring unknown keys."""
        cfg = cls()
        dog = data.pop("dog_sigmas", None)
        for key in list(cfg.__dict__.keys()):
            if key in data and key != "dog_sigmas":
                setattr(cfg, key, data[key])
        if dog is not None:
            cfg.dog_sigmas = [tuple(pair) for pair in dog]
        return cfg

    def to_dict(self) -> Dict:
        d = dict(self.__dict__)
        d["dog_sigmas"] = [list(pair) for pair in self.dog_sigmas]
        return d


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def load_config(weights_path: Optional[Path]) -> DetectorConfig:
    """Load detector config from JSON; returns defaults if path is missing."""
    if weights_path is None or not weights_path.exists():
        return DetectorConfig()
    with weights_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return DetectorConfig.from_dict(data)


def save_config(cfg: DetectorConfig, weights_path: Path) -> None:
    """Persist detector config as a JSON file."""
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    with weights_path.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)


# ---------------------------------------------------------------------------
# Label / mask utilities
# ---------------------------------------------------------------------------
def parse_yolo_polygon(
    label_path: Path, image_shape: Tuple[int, ...]
) -> Optional[np.ndarray]:
    """Parse the first YOLO-format polygon from *label_path*.

    Returns an (N, 2) int32 array of absolute-pixel vertices, or ``None``
    if the file is empty or has fewer than 3 vertices.
    """
    if not label_path.exists():
        return None
    lines = [
        line.strip()
        for line in label_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        return None
    values = lines[0].split()
    if len(values) < 7:          # class_id + at least 3 (x, y) pairs
        return None
    pts = np.array([float(v) for v in values[1:]], dtype=np.float32).reshape(-1, 2)
    h, w = image_shape[:2]
    pts[:, 0] = np.clip(pts[:, 0] * w, 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1] * h, 0, h - 1)
    return pts.astype(np.int32)


def polygon_to_mask(
    shape: Tuple[int, int], polygon: Optional[np.ndarray]
) -> np.ndarray:
    """Convert polygon vertices to a binary mask (255 inside, 0 outside).

    If *polygon* is ``None`` or degenerate the full image is treated as ROI.
    """
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if polygon is None or len(polygon) < 3:
        mask.fill(255)
        return mask
    cv2.fillPoly(mask, [polygon], 255)
    return mask


# ---------------------------------------------------------------------------
# Feature extraction helpers
# ---------------------------------------------------------------------------
def _multi_scale_dog(
    enhanced: np.ndarray, sigmas: Sequence[Tuple[float, float]]
) -> np.ndarray:
    """Max-pooled multi-scale Difference-of-Gaussians response."""
    responses = []
    for s_lo, s_hi in sigmas:
        bl = cv2.GaussianBlur(enhanced, (0, 0), s_lo)
        bh = cv2.GaussianBlur(enhanced, (0, 0), s_hi)
        responses.append(cv2.absdiff(bl, bh))
    return np.max(np.stack(responses, axis=0), axis=0)


def _colour_deviation(image_bgr: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Per-pixel colour deviation from the local mean in CIE-LAB space.

    We compute the Euclidean distance of each pixel's (a*, b*) values from
    a heavily-blurred (local-mean) version, which highlights spots where
    colour diverges from the surrounding belt surface.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    local_mean = cv2.GaussianBlur(lab, (0, 0), 12.0)
    diff = lab - local_mean
    # Use a* and b* channels (indices 1, 2) — luminance handled separately
    dist = np.sqrt(diff[..., 1] ** 2 + diff[..., 2] ** 2)
    return dist.astype(np.float32)


def _local_variance(gray: np.ndarray, ksize: int = 15) -> np.ndarray:
    """Sliding-window variance — high values indicate rough / pitted texture."""
    gray_f = gray.astype(np.float32)
    mu = cv2.blur(gray_f, (ksize, ksize))
    mu2 = cv2.blur(gray_f ** 2, (ksize, ksize))
    var = mu2 - mu ** 2
    var = np.clip(var, 0, None)
    return var


# ---------------------------------------------------------------------------
# Connected-component → Detection
# ---------------------------------------------------------------------------
def _component_detections(
    mask: np.ndarray,
    score_map: np.ndarray,
    min_area: int,
    max_area: int,
    label: str,
    min_aspect: float = 1.0,
) -> List[Detection]:
    """Extract bounding boxes + confidence from a thresholded mask.

    Confidence is derived from the *mean feature intensity* inside each
    connected component, normalised to [0, 1].
    """
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    detections: List[Detection] = []
    # Normalise score map to [0, 1] for confidence
    smax = float(score_map.max()) if score_map.max() > 0 else 1.0
    for i in range(1, n_labels):
        x, y, w, h, area = stats[i]
        if area < min_area or area > max_area:
            continue
        aspect = max(w / max(h, 1), h / max(w, 1))
        if aspect < min_aspect:
            continue
        region = score_map[labels == i]
        conf = float(np.mean(region) / smax) if region.size > 0 else 0.0
        conf = min(conf * 1.5, 1.0)  # slight boost, cap at 1
        detections.append(
            Detection(int(x), int(y), int(x + w), int(y + h), conf, label)
        )
    return detections


# ---------------------------------------------------------------------------
# Merge & NMS
# ---------------------------------------------------------------------------
def _iou(a: BBox, b: BBox) -> float:
    """Intersection-over-union between two axis-aligned boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ab = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return float(inter / max(aa + ab - inter, 1))


def _merge_overlapping(dets: List[Detection], iou_thresh: float) -> List[Detection]:
    """Greedily merge detections that overlap above *iou_thresh*.

    When two detections merge, the resulting box is the union of both,
    the confidence is the max of the two, and the label of the higher-
    confidence detection is kept.
    """
    dets = list(dets)
    merged: List[Detection] = []
    while dets:
        base = dets.pop(0)
        bx1, by1, bx2, by2 = base.x1, base.y1, base.x2, base.y2
        best_conf = base.confidence
        best_label = base.label
        changed = True
        while changed:
            changed = False
            remaining: List[Detection] = []
            for d in dets:
                box_b = (d.x1, d.y1, d.x2, d.y2)
                if _iou((bx1, by1, bx2, by2), box_b) >= iou_thresh:
                    bx1, by1 = min(bx1, d.x1), min(by1, d.y1)
                    bx2, by2 = max(bx2, d.x2), max(by2, d.y2)
                    if d.confidence > best_conf:
                        best_conf = d.confidence
                        best_label = d.label
                    changed = True
                else:
                    remaining.append(d)
            dets = remaining
        merged.append(Detection(bx1, by1, bx2, by2, best_conf, best_label))
    return merged


def _nms(dets: List[Detection], iou_thresh: float) -> List[Detection]:
    """Standard greedy non-maximum suppression ordered by confidence."""
    dets = sorted(dets, key=lambda d: d.confidence, reverse=True)
    keep: List[Detection] = []
    while dets:
        best = dets.pop(0)
        keep.append(best)
        dets = [
            d for d in dets
            if _iou((best.x1, best.y1, best.x2, best.y2),
                     (d.x1, d.y1, d.x2, d.y2)) < iou_thresh
        ]
    return keep


# ---------------------------------------------------------------------------
# Main inference entry-point
# ---------------------------------------------------------------------------
def infer_damage(
    image_bgr: np.ndarray, roi_mask: np.ndarray, cfg: DetectorConfig
) -> List[Detection]:
    """Detect damage regions inside the belt ROI.

    Parameters
    ----------
    image_bgr : np.ndarray
        BGR image (H × W × 3).
    roi_mask : np.ndarray
        Binary mask (H × W) with 255 inside the belt ROI.
    cfg : DetectorConfig
        Detector hyper-parameters.

    Returns
    -------
    List[Detection]
        Damage detections sorted by descending confidence.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    roi = roi_mask > 0
    roi_area = int(np.count_nonzero(roi))
    if roi_area == 0:
        return []
    max_area = int(max(roi_area * cfg.max_box_fraction, 500))

    # ---- 1) Multi-scale DoG (scratch / crack) ----------------------------
    dog_response = _multi_scale_dog(enhanced, cfg.dog_sigmas)

    # ---- 2) Gradient magnitude -------------------------------------------
    gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.convertScaleAbs(cv2.magnitude(gx, gy))

    # ---- 3) Local contrast for edge band ---------------------------------
    local_bg = cv2.GaussianBlur(enhanced, (0, 0), 6.0)
    local_contrast = cv2.absdiff(enhanced, local_bg)

    # ---- 4) Colour anomaly (LAB) -----------------------------------------
    colour_dev = _colour_deviation(image_bgr, roi)

    # ---- 5) Local texture variance ---------------------------------------
    tex_var = _local_variance(enhanced, ksize=15)

    # ---- Distance transform for edge band --------------------------------
    dist = cv2.distanceTransform(roi.astype(np.uint8), cv2.DIST_L2, 3)
    edge_band = (dist > 0) & (dist <= float(cfg.edge_band_px))

    # ---- Adaptive threshold adjustment -----------------------------------
    # Scale thresholds relative to within-ROI statistics to handle varying
    # illumination and belt textures across images.
    roi_dog_mean = float(np.mean(dog_response[roi])) if roi_area > 0 else 1.0
    adapt_factor = max(0.85, min(1.15, 8.0 / max(roi_dog_mean, 1e-6)))

    scratch_t = cfg.scratch_thresh * adapt_factor
    grad_t = cfg.gradient_thresh * adapt_factor

    # ---- Scratch mask ----------------------------------------------------
    scratch_score = np.maximum(
        dog_response.astype(np.float32),
        grad_mag.astype(np.float32) * 0.3,
    )
    scratch_mask = (
        ((dog_response >= scratch_t) | (grad_mag >= grad_t))
        & roi
    ).astype(np.uint8) * 255
    scratch_mask = cv2.morphologyEx(
        scratch_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    scratch_mask = cv2.morphologyEx(
        scratch_mask, cv2.MORPH_CLOSE, np.ones((7, 5), np.uint8)
    )

    # ---- Edge-damage mask ------------------------------------------------
    edge_mask = (
        (local_contrast >= cfg.edge_contrast_thresh) & edge_band
    ).astype(np.uint8) * 255
    edge_mask = cv2.morphologyEx(
        edge_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    edge_mask = cv2.morphologyEx(
        edge_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )

    # ---- Colour anomaly mask ---------------------------------------------
    colour_mask = (
        (colour_dev >= cfg.colour_thresh) & roi
    ).astype(np.uint8) * 255
    colour_mask = cv2.morphologyEx(
        colour_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )
    colour_mask = cv2.morphologyEx(
        colour_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )

    # ---- Texture variance mask -------------------------------------------
    texture_mask = (
        (tex_var >= cfg.texture_var_thresh) & roi
    ).astype(np.uint8) * 255
    texture_mask = cv2.morphologyEx(
        texture_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )

    # ---- Extract detections per channel ----------------------------------
    all_dets: List[Detection] = []

    all_dets.extend(_component_detections(
        scratch_mask, scratch_score, cfg.scratch_min_area, max_area,
        "scratch", min_aspect=cfg.scratch_min_aspect,
    ))

    all_dets.extend(_component_detections(
        edge_mask, local_contrast.astype(np.float32), cfg.edge_min_area,
        max_area, "edge_damage", min_aspect=1.0,
    ))

    all_dets.extend(_component_detections(
        colour_mask, colour_dev, cfg.colour_min_area, max_area,
        "discoloration", min_aspect=1.0,
    ))

    all_dets.extend(_component_detections(
        texture_mask, tex_var.astype(np.float32), cfg.texture_min_area,
        max_area, "texture", min_aspect=1.0,
    ))

    if not all_dets:
        return []

    # ---- Merge & NMS -----------------------------------------------------
    merged = _merge_overlapping(all_dets, cfg.merge_iou_thresh)
    final = _nms(merged, cfg.nms_iou_thresh)

    # ---- Confidence gate -------------------------------------------------
    final = [d for d in final if d.confidence >= cfg.min_confidence]

    # Sort by confidence descending
    final.sort(key=lambda d: d.confidence, reverse=True)
    # Cap at 15 detections per image to avoid excessive false positives
    final = final[:15]
    return final


# ---------------------------------------------------------------------------
# Backward-compatible wrapper (returns plain BBox list)
# ---------------------------------------------------------------------------
def infer_damage_boxes(
    image_bgr: np.ndarray, roi_mask: np.ndarray, cfg: DetectorConfig
) -> List[BBox]:
    """Legacy wrapper — returns only ``(x1, y1, x2, y2)`` tuples."""
    dets = infer_damage(image_bgr, roi_mask, cfg)
    return [(d.x1, d.y1, d.x2, d.y2) for d in dets]


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
_COLOURS = {
    "scratch": (0, 0, 255),        # red
    "edge_damage": (0, 165, 255),  # orange
    "discoloration": (0, 255, 255),# yellow
    "texture": (255, 0, 255),      # magenta
}


def draw_detections(
    image_bgr: np.ndarray, dets: Sequence[Detection]
) -> np.ndarray:
    """Draw colour-coded bounding boxes with labels and confidence."""
    out = image_bgr.copy()
    for i, d in enumerate(dets, start=1):
        colour = _COLOURS.get(d.label, (0, 0, 255))
        cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), colour, 3)
        tag = f"{d.label} {d.confidence:.0%}"
        cv2.putText(
            out, tag, (d.x1, max(d.y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2,
        )
    return out


def draw_boxes(
    image_bgr: np.ndarray, boxes: Sequence[BBox]
) -> np.ndarray:
    """Legacy drawing — plain red boxes labelled ``damage_N``."""
    out = image_bgr.copy()
    for i, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(
            out, f"damage_{i}", (x1, max(y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
        )
    return out


# ---------------------------------------------------------------------------
# Label-file discovery
# ---------------------------------------------------------------------------
def find_label_path(
    image_path: Path, label_dir: Optional[Path]
) -> Optional[Path]:
    """Locate the YOLO label file matching *image_path*.

    Searches *label_dir* first, then falls back to a sibling ``labels/``
    directory relative to the image folder.
    """
    stem = image_path.stem
    if label_dir is not None:
        candidate = label_dir / f"{stem}.txt"
        if candidate.exists():
            return candidate
    sibling_labels = image_path.parent.parent / "labels"
    candidate = sibling_labels / f"{stem}.txt"
    if candidate.exists():
        return candidate
    return None

# Conveyor Belt Damage Detection — Ripik AI Take-Home

## Overview

This project implements an end-to-end pipeline for **detecting surface damage** on conveyor belts from overhead camera images. The system identifies four categories of damage — **scratches/cracks**, **edge wear**, **discoloration**, and **texture anomalies** — and outputs bounding boxes with confidence scores.

### Approach: Multi-Channel Anomaly Detection

The provided training labels annotate only the **belt Region-of-Interest (ROI)** as polygons — they do *not* contain explicit damage bounding boxes. A supervised object detector (e.g. YOLO, Faster R-CNN) therefore cannot be trained directly on this data.

Instead, I treat damage detection as an **anomaly detection** problem: a damaged region is one whose visual properties deviate significantly from the normal belt surface. The training script (`train.py`) learns what "normal" looks like by computing feature distributions *inside* the labelled ROI, then setting anomaly thresholds at high quantiles (99th+ percentile).

## Algorithm Pipeline

```
Input Image
    │
    ▼
┌──────────────┐     ┌──────────────────────┐
│ CLAHE enhance │────▶│ Multi-scale DoG       │──▶ Scratch / crack mask
│ (luminance)   │     │ (σ = 1.2/4, 1.6/5.5, │
└──────────────┘     │  2.5/8.0)             │
    │                 └──────────────────────┘
    │
    ├──────────────────▶ Sobel gradient mag.    ──▶ (merged with scratch)
    │                       ▲
    │                 ┌─────┘
    ├──────────────────▶ Edge-band contrast     ──▶ Edge damage mask
    │
    ├──[ BGR→LAB ]────▶ Colour deviation       ──▶ Discoloration mask
    │
    └──────────────────▶ Local texture variance ──▶ Texture anomaly mask
                                                        │
                            ┌───────────────────────────┘
                            ▼
                    Connected Components
                    + Confidence Scoring
                            │
                            ▼
                    IoU Merge + NMS
                            │
                            ▼
                    Final Detections
                    (bbox + confidence + type)
```

### Feature Channels

| Channel | What it detects | Method |
|---------|----------------|--------|
| **Multi-scale DoG** | Fine scratches, cracks | Difference-of-Gaussians at 3 scale pairs, max-pooled |
| **Gradient magnitude** | Sharp intensity transitions | Sobel operator on CLAHE-enhanced luminance |
| **Edge-band contrast** | Edge fraying, wear | Local intensity deviation within a distance band from the ROI boundary |
| **Colour deviation** | Rust, stains, foreign material | Euclidean distance from local mean in CIE-LAB (a\*, b\*) channels |
| **Texture variance** | Pitting, roughness | Sliding-window variance on luminance |

### Adaptive Thresholding

To handle varying illumination and belt textures across images, thresholds are dynamically scaled by a factor derived from the within-ROI mean DoG response. This prevents over-detection on noisy images and under-detection on clean ones.

## Project Structure

```
├── pipeline.py              # Inference CLI (main entry-point)
├── train.py                 # Threshold calibration from training data
├── evaluate.py              # mF1@0.5:0.95 evaluation script
├── requirements.txt         # Dependencies
├── src/
│   ├── __init__.py
│   └── damage_detector.py   # Core detection logic (multi-channel)
├── model_weights/
│   └── weights.json         # Calibrated thresholds
├── outputs/                 # Annotated images + detection JSONs
└── train/                   # Training data
```

## Setup

```bash
python -m pip install -r requirements.txt
```

**Requirements:** Python 3.9+, NumPy ≥ 1.24, OpenCV ≥ 4.8.

## Training (Threshold Calibration)

```bash
python train.py \
    --image_dir train/train/train/images \
    --label_dir train/train/train/labels \
    --weights_out model_weights/weights.json
```

The script processes all 359 training images:
1. Parses each YOLO-format ROI polygon → binary mask.
2. Extracts five feature maps within the ROI.
3. Pools feature values across all images and computes quantile thresholds.
4. Saves the resulting configuration to `model_weights/weights.json`.

## Inference

Required CLI interface:

```bash
python pipeline.py --image_dir <path_to_images> --output_dir <output_folder>
```

Full example:

```bash
python pipeline.py \
    --image_dir train/train/train/images \
    --output_dir outputs \
    --weights_path model_weights/weights.json \
    --label_dir train/train/train/labels
```

## Output Format

For each input image the pipeline produces:

1. **Annotated image** — `<image_stem>.jpg` with colour-coded bounding boxes.
2. **Detection JSON** — `<image_stem>.json`:

```json
{
  "1": {
    "bbox_coordinates": [x_min, y_min, x_max, y_max],
    "confidence": 0.82,
    "damage_type": "scratch"
  },
  "2": {
    "bbox_coordinates": [x_min, y_min, x_max, y_max],
    "confidence": 0.65,
    "damage_type": "edge_damage"
  }
}
```

Coordinates are absolute pixel values.  `confidence` ∈ [0, 1] is derived from the mean feature intensity inside the detected region.  `damage_type` is one of: `scratch`, `edge_damage`, `discoloration`, `texture`.

## Evaluation

```bash
python evaluate.py \
    --pred_dir outputs \
    --gt_dir <ground_truth_labels>
```

Computes **mF1@0.5:0.95** using greedy IoU matching at 10 thresholds from 0.50 to 0.95, consistent with COCO-style evaluation.

## Design Decisions & Rationale

1. **Why not a deep-learning detector (YOLO, Faster R-CNN)?**
   The provided labels only mark the *belt surface polygon*, not damage locations. Training a supervised detector requires labelled damage bounding boxes. A DL model trained on polygon ROIs alone would learn to detect the belt itself, not damage on it.

2. **Why anomaly detection?**
   Given only "where the belt is", the most principled approach is to model what normal belt surface looks like and flag deviations. This is exactly what our threshold-calibration training does — quantile analysis learns the boundary of normal-range feature responses.

3. **Why multiple feature channels?**
   Different damage types have different visual signatures:
   - Scratches are high-frequency texture features → DoG + gradients.
   - Edge wear is localised near the belt boundary → distance-transform band.
   - Rust/stains change colour without strong texture edges → LAB space.
   - Surface roughness/pitting has high local variance → texture channel.

4. **Why adaptive thresholds?**
   Belt images vary significantly in brightness and texture.  A single global threshold leads to vastly different detection counts per image.  The per-image adaptation factor normalises sensitivity.

## Limitations

- **No supervised training** — detector accuracy is inherently limited by the absence of explicit damage annotations.  With labelled damage boxes, a fine-tuned YOLO or Faster R-CNN would substantially outperform this approach.
- **Domain-specific tuning** — thresholds are calibrated on this specific dataset.  Generalising to different camera angles, belt materials, or lighting conditions would require recalibration.
- **No temporal reasoning** — each frame is processed independently.  In a production system, tracking detections across consecutive frames would reduce false positives.

## Future Work

With additional resources, the following improvements would be prioritised:

1. **Semi-supervised learning:** Use the current detector's outputs as pseudo-labels to bootstrap a YOLOv8 detector, then iteratively refine.
2. **Self-supervised pre-training:** Train a feature extractor (e.g. masked autoencoder) on the unlabelled belt images, then fine-tune for anomaly detection.
3. **Temporal consistency:** Leverage video-level information — a detection that persists across multiple frames is more likely to be real damage.
4. **Active learning:** Present the most uncertain detections to a human annotator, progressively building a ground-truth dataset.

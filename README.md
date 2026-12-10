# Traffic Sign Recognition

Classical computer vision and hierarchical Support Vector Machine (SVM) pipeline for 5-class traffic sign classification—built for **CMPG431: Image Processing** (Cairo University, Faculty of Engineering, Computer Engineering Department).

> **100% Classical:** No deep learning or pretrained neural networks. Runs deterministically on CPU-only Python 3.13.

---

## Traffic Sign Classes

| Class ID | Sign | Training Images |
| :---: | :--- | :---: |
| `0` | Speed Limit 20 | 210 |
| `1` | Speed Limit 30 | 2,220 |
| `2` | No Heavy Trucks | 2,010 |
| `3` | Priority at Intersection | 1,320 |
| `4` | Go Straight | 1,200 |
| **Total** | **232 physical video tracks** | **6,960** |

---

## Quick Start (Inference)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Predictions
```bash
python predict.py --input-dir <path_to_images> --output-csv <path_to_output.csv>
```

- Reads only `.png` files from `--input-dir` (ignores non-PNG files, hidden files, and subdirectories).
- Loads the pre-trained classical model from `model.zip` at the repository root.
- Writes a deterministic CSV with header `file_name,class` and integer predictions in `{0, 1, 2, 3, 4}`.

---

## Pipeline Overview

Every `.png` image is resized to `48×48` (CLAHE disabled) and converted into a **10,153-dimensional `float32`** descriptor split into two views:

- **Global Features (`4,802` dims):** Concentric grayscale HOG (`2,916`), `4×4` HSV color grid + hue histogram (`86`), and coarse `6×6` HOGs on brightness-invariant redness and blueness ratio maps (`900` each).
- **Ring-Crop Center Features (`5,351` dims):** Automatic red-ring localization (`find_ring`) with safe central fallback, `3×3` morphological opening to remove rain streaks/glare, unsigned (`1,764`) and signed `0°–360°` (`1,800`) digit HOGs, redness digit HOG (`1,764`), and a `23`-dim exposure-invariant inner-disc block.

### Three-Stage Hierarchical SVM Cascade

| Stage | Target | Classifier | Impact |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Global 5-class router | `AdditiveChi2Sampler` (`24,010`) + balanced `LinearSVC` (`C=0.01`) | Outputs Classes `3` & `4` directly at `>99.4%` F1 |
| **Stage 2** | `0` ("20") vs. `1` ("30") | `RBF-SVC` (`C=10`) with bias `b2 = 0.25` on unsigned + signed digit HOGs | Lifts Class 0 recall from `35.0%` to `93.9%` |
| **Stage 3** | `1` ("30") vs. `2` (Trucks) | `StandardScaler` + `RBF-SVC` (`C=10`, `12×` disc weight) + `25%` Stage 1 margin blend | Cuts Class `1 → 2` errors from `27` to `7` |

---

## Training & Evaluation

All validation uses strict track-grouped 5-fold cross-validation (`StratifiedGroupKFold(5)`) on **197 development tracks** (`5,910` images), keeping **35 hold-out tracks** (`1,050` images) untouched in `holdout_tracks.json`. Training augments each image with 2 copies using 7 classical defect operators (occlusion, rain streaks, glare, darkening, overexposure, blur, pixelation).

```bash
# Run 3-seed track-grouped CV, hold-out evaluation, and stress tests
python train.py --cv --seeds 3 --eval-holdout --stress

# Fit the final production model on all 232 tracks and save model.zip
python train.py --fit
```

---

## Results Summary (Weighted F1)

| Pipeline Stage | DEV CV Clean (3-seed) | DEV CV Stressed | Hold-Out Clean | Hold-Out Stressed | `Test_orig` | `Test_mod` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (with CLAHE) | `0.9802` | `0.8549` | — | — | — | — |
| Phase 0 (No CLAHE) | `0.9834` | `0.8591` | — | — | — | — |
| Phase 0 v2 (Signed HOG) | `0.9839 ± 0.0010` | `0.8599 ± 0.0023` | `0.9904` | `0.8820` | `0.9987` | `0.9768` |
| **Phase 1 Final** | **`0.9946 ± 0.0009`** | **`0.9273 ± 0.0032`** | **`0.9962`** | **`0.9439`** | **`0.9991`** | **`0.9911`** |

---

## Repository Structure

```text
.
├── predict.py              # CLI inference script (--input-dir, --output-csv)
├── train.py                # Track-grouped CV, stress evaluation, and model fitting
├── features.py             # Classical color, ring-crop, morphology, and HOG extraction
├── model.py                # Three-stage hierarchical SVM cascade
├── defect_aug.py           # 7-operator classical defect augmentation & stress suite
├── holdout_tracks.json     # Frozen 35-track unseen hold-out split
├── model.zip               # Committed pre-trained model (52.87 MB)
├── requirements.txt        # Pinned CPU-only Python 3.13 dependencies
└── README.md               # Project overview and usage guide
```

---

## Team 11

| Student ID | Name |
| :---: | :--- |
| `91241299` | Anne Omer |
| `91240931` | Ahmed Wagih |
| `91240162` | Alaa Tarek |
| `91241342` | Mohammed Ashraf |

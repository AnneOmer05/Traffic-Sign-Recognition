# Traffic Sign Recognition

Classical computer vision and hierarchical Support Vector Machine (SVM) pipeline for 7-class traffic sign classification, built for **CMPG431: Image Processing** (Cairo University, Faculty of Engineering, Computer Engineering Department).

> **100% Classical:** No deep learning or pretrained neural networks. Runs deterministically on CPU-only Python 3.13.

## Traffic Sign Classes

| Class ID  | Sign                     | Training Images |
| :-------: | :----------------------- | :-------------: |
|    `0`    | Speed Limit 20           |      TODO       |
|    `1`    | Speed Limit 30           |      TODO       |
|    `2`    | No Heavy Trucks          |      TODO       |
|    `3`    | Priority at Intersection |      TODO       |
|    `4`    | Go Straight              |      TODO       |
|    `5`    | TODO                     |      TODO       |
|    `6`    | Uneven Road              |      TODO       |
| **Total** |                          |    **TODO**     |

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
- Writes a deterministic CSV with header `file_name,class` and integer predictions in `{0, 1, 2, 3, 4, 5, 6}`.

## Pipeline Overview

### Features

Each image is converted into a **13,717-dimensional `float32`** descriptor (CLAHE disabled), split into three groups:

- **Global features (`4,802` dims):** computed on the `48×48` image: grayscale HOG (`2,916`), `4×4` color-mask grid + hue histogram (`86`), and coarse `6×6` HOGs on brightness-invariant redness and blueness maps (`900` each).
- **Center features (`5,351` dims):** automatic red-ring localization (`find_ring`) with a safe central fallback, unsigned (`1,764`) and signed `0°–360°` (`1,800`) digit HOGs with `3×3` morphological opening to remove rain streaks, redness digit HOG (`1,764`), and a `23`-dim exposure-invariant inner-disc block.
- **Triangle features (`3,564` dims):** unsigned (`1,764`) and signed (`1,800`) HOGs of a fixed triangle-interior crop, also with morphological opening.

### Four-Stage Hierarchical SVM Cascade

| Stage       | Target                               | Classifier                                                                                  | Features                             |
| :---------- | :----------------------------------- | :------------------------------------------------------------------------------------------ | :----------------------------------- |
| **Stage 1** | 7-class router                       | `AdditiveChi2Sampler` + balanced `LinearSVC` (`C=0.01`)                                     | Global                               |
| **Stage 2** | `0` ("20") vs. `1` ("30")            | Balanced `RBF-SVC` (`C=10`), threshold `b2 = 0.25`                                          | Unsigned + signed digit HOGs         |
| **Stage 3** | `1` ("30") vs. `2` (Trucks)          | `StandardScaler` + balanced `RBF-SVC` (`C=10`, `12×` disc weight) + `0.25 ×` Stage 1 margin | Digit HOG + redness digit HOG + disc |
| **Stage 4** | `3` (Priority) vs. `6` (Uneven Road) | Balanced `RBF-SVC` (`C=10`) + `0.25 ×` Stage 1 margin, threshold `b4 = -0.10`               | Triangle HOGs                        |

```mermaid
flowchart TD
    IMG(["🖼️ Input image"]):::io --> FE["<b>Feature extraction</b><br/>13,717-dim vector"]:::feat
    FE --> S1{{"<b>Stage 1 · Router</b><br/>χ² map + LinearSVC<br/>7 classes"}}:::router

    S1 -->|"0 / 1"| S2
    S1 -->|"2"| S3
    S1 -->|"3 / 6"| S4
    S1 -->|"4 / 5"| DIRECT

    subgraph SPEED["🔴 Red ring signs"]
        direction TB
        S2["<b>Stage 2</b><br/>20 vs 30<br/>RBF-SVC"]:::red
        S3["<b>Stage 3</b><br/>30 vs Trucks<br/>RBF-SVC + Stage 1"]:::red
        S2 -->|"1"| S3
    end

    subgraph TRI["🔺 Stage 4 group"]
        S4["<b>Stage 4</b><br/>Priority vs Uneven Road<br/>RBF-SVC + Stage 1"]:::amber
    end

    subgraph DIRECT["✅ Decided by Stage 1"]
        C4(["4 · Go Straight"]):::out
        C5(["5 · Class 5"]):::out
    end

    S2 -->|"0"| C0(["0 · Speed Limit 20"]):::out
    S3 --> C1(["1 · Speed Limit 30"]):::out
    S3 --> C2(["2 · No Heavy Trucks"]):::out
    S4 --> C3(["3 · Priority"]):::out
    S4 --> C6(["6 · Uneven Road"]):::out

    classDef io fill:#1e293b,stroke:#0f172a,color:#ffffff,stroke-width:2px
    classDef feat fill:#e0e7ff,stroke:#4f46e5,color:#1e1b4b,stroke-width:2px
    classDef router fill:#4f46e5,stroke:#312e81,color:#ffffff,stroke-width:2px
    classDef red fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:2px
    classDef amber fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px
    classDef out fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px

    style SPEED fill:none,stroke:#dc2626,stroke-dasharray:5 5
    style TRI fill:none,stroke:#d97706,stroke-dasharray:5 5
    style DIRECT fill:none,stroke:#16a34a,stroke-dasharray:5 5
```

## Training & Evaluation

All validation uses track-grouped 5-fold cross-validation (`StratifiedGroupKFold(5)`) on the development tracks, keeping the hold-out tracks listed in `holdout_tracks.json` untouched. Training augments each image with 2 copies using 7 classical defect operators (occlusion, rain streaks, glare, darkening, overexposure, blur, pixelation).

```bash
# Run 3-seed track-grouped CV, hold-out evaluation, and stress tests
python train.py --cv --seeds 3 --eval-holdout --stress

# Fit the final production model on all tracks and save model.zip
python train.py --fit
```

## Results Summary (Weighted F1)

| Model                       | DEV CV Clean (3-seed) | DEV CV Stressed | Hold-Out Clean | Hold-Out Stressed |
| :-------------------------- | :-------------------: | :-------------: | :------------: | :---------------: |
| Final (7 classes, 4 stages) |         TODO          |      TODO       |      TODO      |       TODO        |

## Repository Structure

```text
.
├── predict.py              # CLI inference script (--input-dir, --output-csv)
├── train.py                # Track-grouped CV, stress evaluation, and model fitting
├── features.py             # Color, ring-crop, triangle-crop, morphology, and HOG extraction
├── model.py                # Four-stage hierarchical SVM cascade
├── defect_aug.py           # 7-operator classical defect augmentation & stress suite
├── holdout_tracks.json     # Frozen unseen hold-out split
├── model.zip               # Committed pre-trained model
├── requirements.txt        # Pinned CPU-only Python 3.13 dependencies
└── README.md               # Project overview and usage guide
```

## Team 11

| Student ID | Name            |
| :--------: | :-------------- |
| `91241299` | Anne Omer       |
| `91240931` | Ahmed Wagih     |
| `91240162` | Alaa Tarek      |
| `91241342` | Mohammed Ashraf |

# Traffic Sign Recognition

A classical computer vision pipeline for **7-class traffic sign classification**, using hand-crafted features and a hierarchical Support Vector Machine (SVM) cascade.

Developed as a course project for **CMPG431: Image Processing**, Faculty of Engineering, Cairo University.

> **100% Classical Computer Vision.** No deep learning and no pretrained neural networks. Inference is deterministic and runs on CPU only (Python 3.13).

## Supported Classes

| Class ID | Sign                     |
| :------: | ------------------------ |
|   `0`    | Speed Limit 20           |
|   `1`    | Speed Limit 30           |
|   `2`    | No Heavy Trucks          |
|   `3`    | Priority at Intersection |
|   `4`    | Go Straight              |
|   `5`    | STOP                     |
|   `6`    | Uneven Road              |

## Quick Start

### 1. Install Dependencies

Requires Python 3.13.

```bash
pip install -r requirements.txt
```

### 2. Run Predictions

```bash
python predict.py --input-dir <path_to_images> --output-csv <path_to_output.csv>
```

- Reads only `.png` files from `--input-dir` (non-PNG files, hidden files, and subdirectories are ignored).
- Loads the pre-trained model from `model.zip` at the repository root.
- Writes a CSV with the header `file_name,class` and one integer prediction in `{0, 1, 2, 3, 4, 5, 6}` per image.
- Output is deterministic: the same input always produces the same CSV.

## How It Works

The system uses a **four-stage hierarchical SVM cascade**. Instead of relying on a single classifier to distinguish all seven classes, it first routes images into visually similar groups and then applies specialized classifiers to resolve difficult class pairs.

### Feature Extraction

Each image is converted into a **13,717-dimensional `float32` descriptor**, consisting of three feature groups:

**1. Global Features (4,802 dimensions)**

Computed on the 48×48 image:

- Grayscale HOG (2,916).
- 4×4 color-mask grid plus hue histogram (86).
- Coarse 6×6 HOGs on brightness-invariant redness and blueness maps (900 each).

**2. Center Features (5,351 dimensions)**

- Automatic red-ring localization (`find_ring`) with a safe central fallback.
- Unsigned (1,764) and signed 0°–360° (1,800) digit HOGs.
- 3×3 morphological opening to suppress rain streaks.
- Redness digit HOG (1,764).
- A 23-dimensional exposure-invariant inner-disc block.

**3. Triangle Features (3,564 dimensions)**

- Unsigned (1,764) and signed (1,800) HOGs.
- Extracted from a fixed triangle-interior crop.
- Morphological opening to reduce noise.

### Hierarchical SVM Cascade

| Stage | Task                               | Classifier                                                                            | Features                             |
| :---: | ---------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------ |
| **1** | 7-class router                     | `AdditiveChi2Sampler` + balanced `LinearSVC` (`C=0.01`)                               | Global                               |
| **2** | Speed Limit 20 vs. Speed Limit 30  | Balanced RBF-SVC (`C=10`), threshold `b2 = 0.25`                                      | Unsigned + signed digit HOGs         |
| **3** | Speed Limit 30 vs. No Heavy Trucks | `StandardScaler` + balanced RBF-SVC (`C=10`, 12× disc weight) + 0.25 × Stage 1 margin | Digit HOG + redness digit HOG + disc |
| **4** | Priority vs. Uneven Road           | Balanced RBF-SVC (`C=10`) + 0.25 × Stage 1 margin, threshold `b4 = -0.10`             | Triangle HOGs                        |

### Pipeline Architecture

```mermaid
flowchart TB
    A(["🖼️ Input Image"])
    B["⚙️ Feature Extraction<br/>13,717-dimensional Descriptor<br/>Global · Center · Triangle"]
    C{{"Stage 1 · 7-Class Router<br/>Additive Chi² + LinearSVC"}}

    A --> B --> C

    subgraph RED["🔴 RED SIGN BRANCH"]
        direction TB
        D["Stage 2 · Speed Classification<br/>20 vs 30<br/>RBF-SVC"]
        E["Stage 3 · Truck Classification<br/>30 vs No Heavy Trucks<br/>RBF-SVC + Stage 1 Margin"]

        C0(["0 · Speed Limit 20"])
        C1(["1 · Speed Limit 30"])
        C2(["2 · No Heavy Trucks"])

        D -->|"0"| C0
        D -->|"1"| E
        E -->|"1"| C1
        E -->|"2"| C2
    end

    subgraph TRI["🔺 TRIANGLE SIGN BRANCH"]
        direction TB
        F["Stage 4 · Triangle Classification<br/>Priority vs Uneven Road<br/>RBF-SVC + Stage 1 Margin"]

        C3(["3 · Priority at Intersection"])
        C6(["6 · Uneven Road"])

        F -->|"3"| C3
        F -->|"6"| C6
    end

    subgraph DIRECT["✅ DIRECT CLASSIFICATION"]
        direction TB
        C4(["4 · Go Straight"])
        C5(["5 · STOP"])
    end

    C -->|"0 / 1"| D
    C -->|"2"| E
    C -->|"3 / 6"| F
    C -->|"4"| C4
    C -->|"5"| C5

    classDef input fill:#172554,stroke:#3b82f6,color:#fff,stroke-width:2px
    classDef feature fill:#e0e7ff,stroke:#6366f1,color:#312e81,stroke-width:2px
    classDef router fill:#4338ca,stroke:#312e81,color:#fff,stroke-width:3px
    classDef red fill:#fee2e2,stroke:#ef4444,color:#991b1b,stroke-width:2px
    classDef amber fill:#fef3c7,stroke:#f59e0b,color:#92400e,stroke-width:2px
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px

    class A input
    class B feature
    class C router
    class D,E red
    class F amber
    class C0,C1,C2,C3,C4,C5,C6 output

    style RED fill:#fff7f7,stroke:#ef4444,stroke-width:2px
    style TRI fill:#fffbeb,stroke:#f59e0b,stroke-width:2px
    style DIRECT fill:#f0fdf4,stroke:#16a34a,stroke-width:2px

    linkStyle default stroke:#64748b,stroke-width:2px
```

## Training and Evaluation

### Validation Strategy

Validation uses **track-grouped 5-fold cross-validation** (`StratifiedGroupKFold(5)`) on the development tracks.

This ensures that frames from the same track never appear in both training and validation folds, preventing data leakage.

A separate hold-out set of tracks, listed in `holdout_tracks.json`, is never used for training or tuning.

### Defect Augmentation

Training augments each image with two additional copies produced using seven classical defect operators:

1. Occlusion
2. Rain streaks
3. Glare
4. Darkening
5. Overexposure
6. Blur
7. Pixelation

### Training Commands

**Run 3-seed track-grouped CV, hold-out evaluation, and stress tests:**

```bash
python train.py --cv --seeds 3 --eval-holdout --stress
```

**Fit the final model on all tracks and save `model.zip`:**

```bash
python train.py --fit
```

> The training dataset is not included in this repository.

## Repository Structure

```text
.
├── predict.py              # CLI inference (--input-dir, --output-csv)
├── train.py                # Track-grouped CV, stress evaluation, model fitting
├── features.py             # Color, ring/triangle crops, morphology and HOG extraction
├── model.py                # Four-stage hierarchical SVM cascade
├── _model.py
├── defect_aug.py           # 7-operator defect augmentation and stress suite
├── holdout_tracks.json     # Frozen unseen hold-out split
├── holdout_log.txt
├── model.zip               # Pre-trained model
├── requirements.txt        # Pinned CPU-only Python 3.13 dependencies
├── .gitignore
└── README.md
```

## Team

- Anne Omer
- Ahmed Wagih
- Alaa Tarek
- Mohammed Ashraf

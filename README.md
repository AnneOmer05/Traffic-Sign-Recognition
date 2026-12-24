<p align="center">
  <img src="assets/banner.svg" alt="Traffic Sign Recognition: seven signs, hand-crafted features and a four-stage SVM cascade" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-1259a8?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/OpenCV-image_processing-1259a8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/scikit--learn-SVM-f3b61f?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Classical-ML-c8191f?style=for-the-badge" alt="Classical ML">
</p>

<p align="center">
  Recognizes seven traffic signs in small, often damaged photos, using only classical image processing and SVMs.<br>
  Runs on CPU, needs no network, and gives the same output every time.<br>
  <sub>Course project for <b>CMPG431: Image Processing</b>, Faculty of Engineering, Cairo University.</sub>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#training">Training</a> ·
  <a href="#the-traffic-team-">Team</a>
</p>

## The seven signs

<table align="center">
  <tr>
    <td align="center"><img src="assets/signs/0.svg" width="84" alt="Speed Limit 20"></td>
    <td align="center"><img src="assets/signs/1.svg" width="84" alt="Speed Limit 30"></td>
    <td align="center"><img src="assets/signs/2.svg" width="84" alt="No Heavy Trucks"></td>
    <td align="center"><img src="assets/signs/3.svg" width="84" alt="Priority at Intersection"></td>
    <td align="center"><img src="assets/signs/4.svg" width="84" alt="Go Straight"></td>
    <td align="center"><img src="assets/signs/5.svg" width="84" alt="STOP"></td>
    <td align="center"><img src="assets/signs/6.svg" width="84" alt="Uneven Road"></td>
  </tr>
  <tr>
    <td align="center"><b>0</b><br>Speed Limit 20</td>
    <td align="center"><b>1</b><br>Speed Limit 30</td>
    <td align="center"><b>2</b><br>No Heavy Trucks</td>
    <td align="center"><b>3</b><br>Priority at Intersection</td>
    <td align="center"><b>4</b><br>Go Straight</td>
    <td align="center"><b>5</b><br>STOP</td>
    <td align="center"><b>6</b><br>Uneven Road</td>
  </tr>
</table>

## Quick start

```bash
pip install -r requirements.txt
python predict.py --input-dir <path_to_images> --output-csv predictions.csv
```

The trained model (`model.zip`) is included, so there is nothing to train first. The script reads every `.png` in the folder, ignores everything else, and writes one row per image:

```csv
file_name,class
00001.png,4
00002.png,1
```

## How it works

Some signs are easy to tell apart, and some are nearly twins: 20 and 30 differ by one digit. So a first classifier sorts the image into a group, and a specialist then settles each lookalike pair.

<p align="center">
  <img src="assets/pipeline.svg" alt="Pipeline: three feature groups feed a 7-class router; stage 2 separates 20 from 30, stage 3 separates 30 from trucks, stage 4 separates the two triangles; Go Straight and STOP are decided by stage 1" width="100%">
</p>

### What the features see

Each image becomes 13,717 numbers. These are real training images passed through the project's own feature code:

<p align="center">
  <img src="assets/features.svg" alt="Four real signs shown as input, grey HOG, redness map, blueness map, located symbol, symbol crop and crop HOG" width="100%">
</p>

- **Color as a ratio.** Redness and blueness are measured relative to brightness, so a darkened sign still shows its red ring.
- **Find the ring, then crop.** The crop follows the detected ring (green), which keeps the digits in the same place in every image. Triangles use a fixed box.
- **Remove the rain.** A 3×3 morphological opening on the crop wipes out thin white streaks and keeps the dark symbol.

<details>
<summary><b>Full feature list</b></summary>

<br>

| Group | Size | Contents |
| --- | ---: | --- |
| **Global** | 4,802 | Grayscale HOG (2,916), 4×4 color-mask grid and hue histogram (86), redness HOG (900), blueness HOG (900) |
| **Center** | 5,351 | Digit HOG (1,764), signed digit HOG (1,800), redness digit HOG (1,764), inner-disc block (23) |
| **Triangle** | 3,564 | Triangle HOG (1,764), signed triangle HOG (1,800) |

</details>

<details>
<summary><b>Full classifier settings</b></summary>

<br>

| Stage | Decides | Classifier | Features |
| :---: | --- | --- | --- |
| **1** | All 7 classes | `AdditiveChi2Sampler` + balanced `LinearSVC` (`C=0.01`) | Global |
| **2** | 20 or 30 | Balanced RBF-SVC (`C=10`), threshold `b2 = 0.25` | Digit HOG + signed digit HOG |
| **3** | 30 or No Heavy Trucks | `StandardScaler` + balanced RBF-SVC (`C=10`, disc weight 12) + 0.25 × stage 1 margin | Digit HOG + redness digit HOG + disc |
| **4** | Priority or Uneven Road | Balanced RBF-SVC (`C=10`) + 0.25 × stage 1 margin, threshold `b4 = -0.10` | Triangle HOGs |

</details>

## Results

Weighted F1 from 5-fold cross-validation. The *stressed* column adds two extra synthetic defects to every validation image.

| Setup | Clean | Stressed |
| --- | :---: | :---: |
| Original 5 classes, with augmentation, 3 seeds | **0.9943** ± 0.0007 | **0.927** |
| All 7 classes, no augmentation, 1 seed | **0.9906** | **0.863** |

<sub>Development scores, measured before the last stage 4 threshold tuning.</sub>

The dataset photographs each physical sign about 30 times. Folds are therefore split **by sign, not by image**, so near-identical frames never land in both training and validation.

## Training

Every training image also gets two damaged copies, made with these seven defects:

<p align="center">
  <img src="assets/defects.svg" alt="One sign shown clean and with occlusion, rain streaks, glare, darkening, overexposure, blur and pixelation" width="100%">
</p>

```bash
# 3-seed cross-validation with the stress test
python train.py --root "Training Set" --cv --seeds 3 --stress

# Fit the final model on all tracks and save model.zip
python train.py --root "Training Set" --fit
```

The training dataset is not included in this repository.

<details>
<summary><b>Repository structure</b></summary>

```text
.
├── predict.py              # Command-line prediction
├── train.py                # Cross-validation, stress test, final fit
├── features.py             # Color maps, crops, morphology and HOG
├── model.py                # Four-stage SVM cascade
├── _model.py
├── defect_aug.py           # The seven synthetic defects
├── holdout_tracks.json     # Fixed hold-out split
├── holdout_log.txt
├── model.zip               # Trained model
├── requirements.txt        # Pinned dependencies
├── assets/                 # README images
└── README.md
```

</details>

## The Traffic Team 🚦

The four people who kept the signs in line.

<table align="center">
  <tr>
    <td align="center"><a href="https://github.com/AnneOmer05"><img src="https://github.com/AnneOmer05.png?size=240" width="180" alt="Anne Omer"></a></td>
    <td align="center"><a href="https://github.com/Ahmed-WaGiiH"><img src="https://github.com/Ahmed-WaGiiH.png?size=240" width="180" alt="Ahmed Wagih"></a></td>
    <td align="center"><a href="https://github.com/alaatarek319"><img src="https://github.com/alaatarek319.png?size=240" width="180" alt="Alaa Tarek"></a></td>
    <td align="center"><a href="https://github.com/mahamad-elgohary"><img src="https://github.com/mahamad-elgohary.png?size=240" width="180" alt="Mohammed Ashraf"></a></td>
  </tr>
  <tr>
    <td align="center"><b>Anne Omer</b></td>
    <td align="center"><b>Ahmed Wagih</b></td>
    <td align="center"><b>Alaa Tarek</b></td>
    <td align="center"><b>Mohammed Ashraf</b></td>
  </tr>
  <tr>
    <td align="center"><a href="https://github.com/AnneOmer05">@AnneOmer05</a></td>
    <td align="center"><a href="https://github.com/Ahmed-WaGiiH">@Ahmed-WaGiiH</a></td>
    <td align="center"><a href="https://github.com/alaatarek319">@alaatarek319</a></td>
    <td align="center"><a href="https://github.com/mahamad-elgohary">@mahamad-elgohary</a></td>
  </tr>
</table>

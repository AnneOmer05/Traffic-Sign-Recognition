"""
predict.py -- TEAM PREDICTION SCRIPT

    python predict.py --input-dir <test images folder> --output-csv predictions.csv

Output: predictions.csv with exactly two columns  file_name,class
  file_name : image file name exactly as in --input-dir
  class     : predicted label (0..4, written as plain text)

Deliberate difference: the template ASSERTS on an unreadable image (the whole run would crash and score 0);
we instead predict FALLBACK_CLASS for that one image so the CSV is always complete.
"""
import argparse
import pathlib
import sys
import tempfile
import zipfile

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import cv2
import joblib
import numpy as np
import features     # Feature extracion module


# The brief says the test images are .png; the template accepts more extensions. Accept the template's
# list (case-insensitive) so no test image can be silently skipped. If the TA confirms .png only, shrink it.


#EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
EXTS = (".png",)
FALLBACK_CLASS = 1          # majority class in the training data


def load_model():
    zipped = SCRIPT_DIR / "model.zip"
    assert zipped.is_file(), "model.zip not found in the repo root"
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zipped) as zf:
            zf.extractall(tmp)
        root = pathlib.Path(tmp)
        cands = [p for p in root.rglob("*")
                 if p.is_file() and p.suffix in (".joblib", ".pkl", ".pickle")
                 and "__MACOSX" not in p.parts]
        assert cands, "no model file (.joblib/.pkl/.pickle) inside model.zip"
        cands.sort(key=lambda p: (len(p.parts), p.name))
        return joblib.load(str(cands[0]))


def main():
    ap = argparse.ArgumentParser(
        description="predict images -> predictions.csv")
    ap.add_argument("--input-dir", required=True,
                    help="folder with the test images to classify")
    ap.add_argument("--output-csv", required=True,
                    help="path of the predictions.csv to write (file_name,class)")
    args = ap.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    assert in_dir.is_dir(), f"input dir not found: {in_dir}"
    model = load_model()

    files = sorted(p for p in in_dir.iterdir() if p.is_file()
                   and p.suffix.lower() in EXTS)
    preds, X, ok = {}, [], []
    for p in files:
        try:
            im = features.read_image(p)
            if im is None:
                raise ValueError("unreadable image")
            X.append(features.extract(im))
            ok.append(p.name)
        except Exception as e:
            print(
                f"warning: {p.name}: {e} -> fallback class {FALLBACK_CLASS}", file=sys.stderr)
            preds[p.name] = FALLBACK_CLASS
    if X:
        try:
            for n, lbl in zip(ok, model.predict(np.vstack(X))):
                preds[n] = int(lbl)
        except Exception as e:                      # never lose the whole CSV
            print(
                f"warning: batch predict failed ({e}); predicting one by one", file=sys.stderr)
            for n, x in zip(ok, X):
                try:
                    preds[n] = int(model.predict(x.reshape(1, -1))[0])
                except Exception:
                    preds[n] = FALLBACK_CLASS

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for p in files:
            f.write(f"{p.name},{preds.get(p.name, FALLBACK_CLASS)}\n")
    print(
        f"predict.py wrote predictions for {len(files)} images -> {args.output_csv}")


if __name__ == "__main__":
    main()

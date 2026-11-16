# """Train / validate the traffic-sign pipeline.

# Typical workflow (see the data-handling document):
#   python train.py --root "Training Set" --make-split            # ONCE: fixes the internal hold-out tracks -> holdout_tracks.json (commit it)
#   python train.py --root "Training Set" --cv --seeds 3 --stress # development: grouped CV on the DEV tracks only
#   python train.py --root "Training Set" --eval-holdout          # CHECKPOINTS ONLY: fit on dev, score the hidden-from-us hold-out
#   python train.py --root "Training Set" --fit                   # FINAL: fit on ALL tracks -> model.zip

# Layout expected: ROOT/<class>/<cls>_<track>_<frame>.png (track = 2nd underscore field).
# Everything is split BY TRACK (frames of one track are near-duplicates)."""
# import argparse, datetime, json, pathlib, zipfile
# import numpy as np, joblib
# from sklearn.model_selection import StratifiedGroupKFold
# from sklearn.metrics import f1_score, confusion_matrix, classification_report
# import features, defect_aug
# from model import TwoStage

# SEED = 0
# N_AUG = 2            # synthetic-defect copies per training image (training only)
# HOLDOUT_FRAC = 0.15  # share of tracks per class kept as the internal test set
# SPLIT_SEED = 42
# STRESS_SEED0 = 900_000   # different seeds than training augmentation


# def make_model():
#     """Create a new two-stage classifier."""
#     return TwoStage(seed=SEED)


# def load(root):
#     """Load all images and their labels from the given root directory.
#     This function returns three aligned collections:
#         - ims: the decoded images.
#         - y: the ground-truth labels.
#         - g: the group ID associated with each image.
#     """
#     ims, y, g = [], [], []
#     for p in sorted(pathlib.Path(root).rglob("*.png")):
#         if not p.parent.name.isdigit():
#             continue
#         im = features.read_image(p)
#         if im is None:
#             continue
#         ims.append(im); y.append(int(p.parent.name)); g.append(f"{p.parent.name}_{p.stem.split('_')[1]}")
#     return ims, np.array(y), np.array(g)


# def feats(ims, kind, k=0):
#     """Extract features from a list of images.`"""
#     if kind == "clean":
#         return np.vstack([features.extract(im) for im in ims])
#     if kind == "aug":       # training-time augmentation
#         return np.vstack([features.extract(defect_aug.augment(im, 1000 * k + i, defects=True, geometry=False)) for i, im in enumerate(ims)])
#     if kind == "stress":    # evaluation-time stress: always 2 defects, seeds disjoint from training
#         return np.vstack([features.extract(defect_aug.augment(im, STRESS_SEED0 + i, defects=True, geometry=False, n_defects=2)) for i, im in enumerate(ims)])
#     raise ValueError(kind)


# def make_split(y, g, path):
#     """Create a hold-out split of the dataset by track, and save it to a JSON file."""
#     path = pathlib.Path(path)
#     if path.exists():
#         raise SystemExit(f"{path} already exists. Delete it ONLY if the whole team agrees to re-draw the hold-out.")
#     rng = np.random.RandomState(SPLIT_SEED); hold = []
#     for c in sorted(set(y)):
#         tr = sorted(set(g[y == c])); n = max(1, round(HOLDOUT_FRAC * len(tr)))
#         hold += [str(t) for t in rng.choice(tr, n, replace=False)]
#     path.write_text(json.dumps({"seed": SPLIT_SEED, "fraction": HOLDOUT_FRAC, "tracks": sorted(hold)}, indent=1))
#     m = np.isin(g, hold)
#     print(f"hold-out: {len(hold)} tracks, {m.sum()} images, per class {np.bincount(y[m], minlength=5).tolist()} -> {path}")


# def load_split(path, g):
#     """Load a hold-out split from a JSON file, and return a boolean mask of the samples that are in the hold-out."""
#     path = pathlib.Path(path)
#     if not path.exists():
#         return None
#     hold = set(json.loads(path.read_text())["tracks"])
#     return np.isin(g, list(hold))


# def wf1(y, p): 
#     """Compute the weighted F1 score for the given true and predicted labels."""
#     return f1_score(y, p, average="weighted")


# def report(tag, y, p):
#     """Print a summary of the F1 scores for the given true and predicted labels."""
#     print(f"{tag}: weighted F1 = {wf1(y, p):.4f}   macro F1 = {f1_score(y, p, average='macro'):.4f}   per-class F1 = {np.round(f1_score(y, p, average=None), 3).tolist()}")


# def main():
#     """Main function to run the training pipeline."""
#     # Add command-line arguments for the training script
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--root", required=True)
#     ap.add_argument("--split-file", default="holdout_tracks.json")
#     ap.add_argument("--make-split", action="store_true"); ap.add_argument("--cv", action="store_true")
#     ap.add_argument("--eval-holdout", action="store_true"); ap.add_argument("--fit", action="store_true")
#     ap.add_argument("--stress", action="store_true", help="also score validation images with 2 extra synthetic defects")
#     ap.add_argument("--seeds", type=int, default=1, help="number of grouped-CV repetitions")
#     ap.add_argument("--no-aug", action="store_true")
    
#     # Parse the command-line arguments
#     a = ap.parse_args()

#     # Load images, labels, and track IDs
#     ims, y, g = load(a.root)
#     print(f"{len(ims)} images, {len(set(g))} tracks, classes {np.bincount(y).tolist()}")

#     # Create the hold-out split, if requested
#     if a.make_split:
#         make_split(y, g, a.split_file)
#         if not (a.cv or a.eval_holdout or a.fit): return

#     # Determine which tracks belong to development and hold-out
#     hold = load_split(a.split_file, g)
#     dev = np.ones(len(y), bool) if hold is None else ~hold
#     if hold is None and (a.cv or a.eval_holdout):
#         print("WARNING: no split file found; using ALL tracks (run --make-split first for an honest internal test set)")

#     # Extract the features
#     X = feats(ims, "clean")     # clean features for all images
#     XA = [] if a.no_aug else [feats(ims, "aug", k) for k in range(N_AUG)]   # augmented features for training images only
#     XS = feats(ims, "stress") if (a.stress and (a.cv or a.eval_holdout)) else None  # stress features for validation images only
#     di = np.where(dev)[0]

#     def fit_on(idx):
#         """Fit a new model on the given indices, including augmented data if available."""
#         Xt = np.vstack([X[idx]] + [A[idx] for A in XA])
#         yt = np.concatenate([y[idx]] * (1 + len(XA)))
#         return make_model().fit(Xt, yt)

#     # Cross-validation on the development set, if requested
#     if a.cv:
#         print(f"--- grouped {5}-fold CV on {len(di)} DEV images ({len(set(g[di]))} tracks), {a.seeds} seed(s) ---")
#         scores, sscores, pooled = [], [], None
#         for s in range(a.seeds):
#             pred = np.zeros(len(y), int); spred = np.zeros(len(y), int)
#             for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + s).split(X[di], y[di], g[di]):
#                 tr, te = di[tr], di[te]
#                 m = fit_on(tr)
#                 pred[te] = m.predict(X[te])
#                 if XS is not None: spred[te] = m.predict(XS[te])
            
#             scores.append(wf1(y[di], pred[di]))
#             if XS is not None: sscores.append(wf1(y[di], spred[di]))
#             if s == 0: pooled = (pred, spred)
#             print(f"seed {s}: weighted F1 = {scores[-1]:.4f}" + (f"   stressed = {sscores[-1]:.4f}" if XS is not None else ""))
#         print(f"CV weighted F1: {np.mean(scores):.4f} +- {np.std(scores):.4f}" + (f"   | stressed: {np.mean(sscores):.4f} +- {np.std(sscores):.4f}" if XS is not None else ""))
#         print(classification_report(y[di], pooled[0][di], digits=3)); print(confusion_matrix(y[di], pooled[0][di]))
#         if XS is not None: report("stressed (seed 0)", y[di], pooled[1][di])
        
#     # Evaluate on the hold-out set, if requested
#     if a.eval_holdout:
#         if hold is None: raise SystemExit("Run --make-split first.")
#         log = pathlib.Path("holdout_log.txt"); n = len(log.read_text().splitlines()) if log.exists() else 0
#         if n >= 3: print(f"WARNING: the hold-out was already used {n} times; its score is no longer an unbiased estimate.")
#         hi = np.where(hold)[0]; m = fit_on(di); p = m.predict(X[hi])
#         report(f"HOLD-OUT ({len(set(g[hi]))} tracks, {len(hi)} images)", y[hi], p)
#         print(classification_report(y[hi], p, digits=3)); print(confusion_matrix(y[hi], p))
#         line = f"{datetime.datetime.now():%Y-%m-%d %H:%M} holdout wF1={wf1(y[hi], p):.4f}"
#         if XS is not None:
#             sp = m.predict(XS[hi]); report("HOLD-OUT stressed", y[hi], sp); line += f" stressed={wf1(y[hi], sp):.4f}"
#         with open(log, "a") as f: f.write(line + "\n")
#         print(f"(use #{n + 1} logged in {log})")
        
#     # Fit on all tracks and save the model, if requested
#     if a.fit:
#         m = fit_on(np.arange(len(y)))
#         joblib.dump(m, "model.joblib", compress=3)
#         with zipfile.ZipFile("model.zip", "w", zipfile.ZIP_DEFLATED) as z:
#             z.write("model.joblib")
#         pathlib.Path("model.joblib").unlink()
#         print("saved model.zip (fit on ALL tracks)")


# if __name__ == "__main__":
#     main()
"""Train / validate the traffic-sign pipeline.

Typical workflow (see the data-handling document):
  python train.py --root "Training Set" --make-split            # ONCE: fixes the internal hold-out tracks -> holdout_tracks.json (commit it)
  python train.py --root "Training Set" --cv --seeds 3 --stress # development: grouped CV on the DEV tracks only
  python train.py --root "Training Set" --eval-holdout          # CHECKPOINTS ONLY: fit on dev, score the hidden-from-us hold-out
  python train.py --root "Training Set" --fit                   # FINAL: fit on ALL tracks -> model.zip

Layout expected: ROOT/<class>/<cls>_<track>_<frame>.png (track = 2nd underscore field).
Everything is split BY TRACK (frames of one track are near-duplicates)."""
import argparse
import datetime
import json
import pathlib
import shutil
import zipfile
import numpy as np
import joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import features
import defect_aug
from model import TwoStage

SEED = 0
# synthetic-defect copies per training image (training only)
N_AUG = 2
HOLDOUT_FRAC = 0.15  # share of tracks per class kept as the internal test set
SPLIT_SEED = 42
STRESS_SEED0 = 900_000   # different seeds than training augmentation


def make_model():
    """Create a new two-stage classifier."""
    return TwoStage(seed=SEED)


def load(root, return_paths=False):
    """Load all images and their labels from the given root directory.
    This function returns three aligned collections (plus paths if return_paths=True):
        - ims: the decoded images.
        - y: the ground-truth labels.
        - g: the group ID associated with each image.
    """
    ims, y, g, paths = [], [], [], []
    for p in sorted(pathlib.Path(root).rglob("*.png")):
        if not p.parent.name.isdigit():
            continue
        im = features.read_image(p)
        if im is None:
            continue
        ims.append(im)
        y.append(int(p.parent.name))
        g.append(f"{p.parent.name}_{p.stem.split('_')[1]}")
        paths.append(p)
    if return_paths:
        return ims, np.array(y), np.array(g), paths
    return ims, np.array(y), np.array(g)


def feats(ims, kind, k=0):
    """Extract features from a list of images.`"""
    if kind == "clean":
        return np.vstack([features.extract(im) for im in ims])
    if kind == "aug":       # training-time augmentation
        return np.vstack([features.extract(defect_aug.augment(im, 1000 * k + i, defects=True, geometry=False)) for i, im in enumerate(ims)])
    if kind == "stress":    # evaluation-time stress: always 2 defects, seeds disjoint from training
        return np.vstack([features.extract(defect_aug.augment(im, STRESS_SEED0 + i, defects=True, geometry=False, n_defects=2)) for i, im in enumerate(ims)])
    raise ValueError(kind)


def make_split(y, g, path):
    """Create a hold-out split of the dataset by track, and save it to a JSON file."""
    path = pathlib.Path(path)
    if path.exists():
        raise SystemExit(
            f"{path} already exists. Delete it ONLY if the whole team agrees to re-draw the hold-out.")
    rng = np.random.RandomState(SPLIT_SEED)
    hold = []
    for c in sorted(set(y)):
        tr = sorted(set(g[y == c]))
        n = max(1, round(HOLDOUT_FRAC * len(tr)))
        hold += [str(t) for t in rng.choice(tr, n, replace=False)]
    path.write_text(json.dumps(
        {"seed": SPLIT_SEED, "fraction": HOLDOUT_FRAC, "tracks": sorted(hold)}, indent=1))
    m = np.isin(g, hold)
    print(
        f"hold-out: {len(hold)} tracks, {m.sum()} images, per class {np.bincount(y[m], minlength=5).tolist()} -> {path}")


def load_split(path, g):
    """Load a hold-out split from a JSON file, and return a boolean mask of the samples that are in the hold-out."""
    path = pathlib.Path(path)
    if not path.exists():
        return None
    hold = set(json.loads(path.read_text())["tracks"])
    return np.isin(g, list(hold))


def wf1(y, p):
    """Compute the weighted F1 score for the given true and predicted labels."""
    return f1_score(y, p, average="weighted")


def report(tag, y, p):
    """Print a summary of the F1 scores for the given true and predicted labels."""
    print(f"{tag}: weighted F1 = {wf1(y, p):.4f}   macro F1 = {f1_score(y, p, average='macro'):.4f}   per-class F1 = {np.round(f1_score(y, p, average=None), 3).tolist()}")


def dump_misclassified(out_dir, indices, y, pred, g, paths):
    """Copy misclassified images into <out_dir>/true_<t>_pred_<p>/ and write summary.csv."""
    out = pathlib.Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = ["file_name,true,pred,track\n"]
    n_err = 0
    for i in indices:
        if pred[i] != y[i]:
            sub = out / f"true_{y[i]}_pred_{pred[i]}"
            sub.mkdir(exist_ok=True)
            shutil.copy2(paths[i], sub / paths[i].name)
            rows.append(f"{paths[i].name},{y[i]},{pred[i]},{g[i]}\n")
            n_err += 1
    (out / "summary.csv").write_text("".join(rows), encoding="utf-8")
    print(f"extracted {n_err} misclassified images -> {out}/")


def main():
    """Main function to run the training pipeline."""
    # Add command-line arguments for the training script
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split-file", default="holdout_tracks.json")
    ap.add_argument("--make-split", action="store_true")
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--eval-holdout", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--stress", action="store_true",
                    help="also score validation images with 2 extra synthetic defects")
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of grouped-CV repetitions")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--dump-errors", default="misclassified",
                    help="folder to copy misclassified CV images into (empty string to disable)")

    # Parse the command-line arguments
    a = ap.parse_args()

    # Load images, labels, track IDs, and file paths
    ims, y, g, paths = load(a.root, return_paths=True)
    print(f"{len(ims)} images, {len(set(g))} tracks, classes {np.bincount(y).tolist()}")

    # Create the hold-out split, if requested
    if a.make_split:
        make_split(y, g, a.split_file)
        if not (a.cv or a.eval_holdout or a.fit):
            return

    # Determine which tracks belong to development and hold-out
    hold = load_split(a.split_file, g)
    dev = np.ones(len(y), bool) if hold is None else ~hold
    if hold is None and (a.cv or a.eval_holdout):
        print("WARNING: no split file found; using ALL tracks (run --make-split first for an honest internal test set)")

    # Extract the features
    X = feats(ims, "clean")     # clean features for all images
    XA = [] if a.no_aug else [feats(ims, "aug", k) for k in range(
        N_AUG)]   # augmented features for training images only
    XS = feats(ims, "stress") if (a.stress and (a.cv or a.eval_holdout)
                                  ) else None  # stress features for validation images only
    di = np.where(dev)[0]

    def fit_on(idx):
        """Fit a new model on the given indices, including augmented data if available."""
        Xt = np.vstack([X[idx]] + [A[idx] for A in XA])
        yt = np.concatenate([y[idx]] * (1 + len(XA)))
        return make_model().fit(Xt, yt)

    # Cross-validation on the development set, if requested
    if a.cv:
        print(
            f"--- grouped {5}-fold CV on {len(di)} DEV images ({len(set(g[di]))} tracks), {a.seeds} seed(s) ---")
        scores, sscores, pooled = [], [], None
        for s in range(a.seeds):
            pred = np.zeros(len(y), int)
            spred = np.zeros(len(y), int)
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + s).split(X[di], y[di], g[di]):
                tr, te = di[tr], di[te]
                m = fit_on(tr)
                pred[te] = m.predict(X[te])
                if XS is not None:
                    spred[te] = m.predict(XS[te])

            scores.append(wf1(y[di], pred[di]))
            if XS is not None:
                sscores.append(wf1(y[di], spred[di]))
            if s == 0:
                pooled = (pred, spred)
            print(f"seed {s}: weighted F1 = {scores[-1]:.4f}" + (
                f"   stressed = {sscores[-1]:.4f}" if XS is not None else ""))
        print(f"CV weighted F1: {np.mean(scores):.4f} +- {np.std(scores):.4f}" + (
            f"   | stressed: {np.mean(sscores):.4f} +- {np.std(sscores):.4f}" if XS is not None else ""))
        print(classification_report(y[di], pooled[0][di], digits=3))
        print(confusion_matrix(y[di], pooled[0][di]))
        if a.dump_errors:
            dump_misclassified(a.dump_errors, di, y, pooled[0], g, paths)
        if XS is not None:
            report("stressed (seed 0)", y[di], pooled[1][di])

    # Evaluate on the hold-out set, if requested
    if a.eval_holdout:
        if hold is None:
            raise SystemExit("Run --make-split first.")
        log = pathlib.Path("holdout_log.txt")
        n = len(log.read_text().splitlines()) if log.exists() else 0
        if n >= 3:
            print(
                f"WARNING: the hold-out was already used {n} times; its score is no longer an unbiased estimate.")
        hi = np.where(hold)[0]
        m = fit_on(di)
        p = m.predict(X[hi])
        report(
            f"HOLD-OUT ({len(set(g[hi]))} tracks, {len(hi)} images)", y[hi], p)
        print(classification_report(y[hi], p, digits=3))
        print(confusion_matrix(y[hi], p))
        line = f"{datetime.datetime.now():%Y-%m-%d %H:%M} holdout wF1={wf1(y[hi], p):.4f}"
        if XS is not None:
            sp = m.predict(XS[hi])
            report("HOLD-OUT stressed", y[hi], sp)
            line += f" stressed={wf1(y[hi], sp):.4f}"
        with open(log, "a") as f:
            f.write(line + "\n")
        print(f"(use #{n + 1} logged in {log})")

    # Fit on all tracks and save the model, if requested
    if a.fit:
        m = fit_on(np.arange(len(y)))
        joblib.dump(m, "model.joblib", compress=3)
        with zipfile.ZipFile("model.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.write("model.joblib")
        pathlib.Path("model.joblib").unlink()
        print("saved model.zip (fit on ALL tracks)")


if __name__ == "__main__":
    main()

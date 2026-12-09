"""Feature extraction shared by train.py and predict.py (single source of truth).

Pipeline per image (all classical, deterministic):
  BGR image -> resize to SIZE x SIZE (INTER_AREA down / INTER_CUBIC up)
            -> CLAHE on the L channel of Lab (illumination normalisation)
            -> HOG on grey (hand-written, NumPy only: no dependency on OpenCV's HOG)
            -> colour descriptor in HSV (red / blue / white / dark masks on a 4x4 grid + hue histogram)
            -> HOG of the REDNESS map (edges of red shapes: ring, triangle border, red truck; brightness-invariant)
            -> inner-disc redness/darkness descriptor (separates class 1 '30' from class 2 'No Heavy Trucks')
            -> redness HOG of the digit crop (used by stage 3, 30 vs trucks)
(CLAHE exists below but is currently switched off everywhere.)
"""
import cv2
import numpy as np

SIZE = 48
CELLS = 10
cv2.setNumThreads(1)  # deterministic, avoids oversubscription


def resize(im, s=SIZE):
    h, w = im.shape[:2]
    # Use INTER_AREA for downscaling, INTER_CUBIC for upscaling (better quality)
    inter = cv2.INTER_AREA if s < min(h, w) else cv2.INTER_CUBIC
    return cv2.resize(im, (s, s), interpolation=inter)

# CLAHE -> Contrast Limited Adaptive Histogram Equalization


def clahe_lab(im):
    # Convert to Lab, apply CLAHE on the L channel, convert back to BGR
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (4, 4)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

# HOG -> Histogram of Oriented Gradients


def hog(gray, cells=CELLS, nb=9, signed=False):
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    period = 2 * np.pi if signed else np.pi
    ang = (np.arctan2(gy, gx) % period) / period * nb
    b0 = np.floor(ang).astype(int) % nb
    fr = ang - np.floor(ang)
    b1 = (b0 + 1) % nb
    s = gray.shape[0]
    cs = s // cells
    n = cells * cs
    H = np.zeros((cells, cells, nb), np.float32)
    mc = mag[:n, :n].reshape(cells, cs, cells, cs)
    for b, wt in ((b0, 1 - fr), (b1, fr)):
        bb = b[:n, :n].reshape(cells, cs, cells, cs)
        ww = mc * wt[:n, :n].reshape(cells, cs, cells, cs)
        for k in range(nb):
            H[..., k] += (ww * (bb == k)).sum((1, 3))
    out = []
    for i in range(cells - 1):
        for j in range(cells - 1):
            v = H[i:i + 2, j:j + 2].ravel()
            v = v / np.sqrt((v * v).sum() + 1e-6)
            v = np.minimum(v, 0.2)
            out.append(v / np.sqrt((v * v).sum() + 1e-6))
    return np.concatenate(out)

# Colour descriptor: 4x4 grid of red / blue / white / dark masks + hue histogram


def colour(im, grid=4):
    s = im.shape[0]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    H, Sa, V = [hsv[..., i].astype(np.int32) for i in range(3)]
    m = Sa > 70  # m: saturation threshold used to suppress weakly saturated colours in the red and blue masks
    masks = (m & ((H < 10) | (H > 165)),            # red
             m & (H > 95) & (H < 135),              # blue
             (Sa < 50) & (V > 150),                 # white
             V < 60)                                # dark
    cs = s // grid  # cell size
    out = [mk[:cs * grid, :cs *
              grid].reshape(grid, cs, grid, cs).mean((1, 3)).ravel() for mk in masks]
    hh = np.bincount((H[m] // 10).clip(0, 17), minlength=18).astype(np.float32)
    hh /= max(hh.sum(), 1)
    return np.concatenate(out + [hh, [mk.mean() for mk in masks]])

# Digit HOG: HOG of the central crop where the digits (20 / 30) live, at higher resolution


def digit_hog(im, s=48):
    """HOG of the central crop where the digits (20 / 30) live, at higher resolution."""
    h, w = im.shape[:2]
    crop = im[int(.22 * h):int(.78 * h), int(.2 * w):int(.8 * w)]
    #r = clahe_lab(resize(crop, s))
    r = resize(crop, s)
    return hog(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), cells=8)


def digit_hog_signed(im, s=48):
    """Signed (0..360 deg) HOG of the symmetric central crop for Stage 2 (20 vs 30)."""
    h, w = im.shape[:2]
    crop = im[int(.22 * h):int(.78 * h), int(.2 * w):int(.8 * w)]
    r = resize(crop, s)
    return hog(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), cells=6, nb=18, signed=True)


# ---------------------------------------------------------------------------------------------
# Inner-disc descriptor for class 1 (Speed Limit 30) vs class 2 (No Heavy Trucks).
# Both signs have the same red ring; they differ INSIDE it: "30" = black strokes only, symmetric left/right;
# "no heavy trucks" = a RED truck on the left + a BLACK car on the right. The fixed-threshold colour masks in
# colour() fail on dark class-2 images (red fraction ~0.001), so everything here is brightness-invariant:
# redness = (R - (G+B)/2) / (R+G+B)  (a ratio, so a global darkening cancels) and "dark" is relative to the
# disc's own white level instead of an absolute V < 60.
# ---------------------------------------------------------------------------------------------
NDISC = 23


def disc_block(im, grid=3):
    """im: HxWx3 uint8 BGR -> float32 vector of length NDISC (inner-disc redness / darkness grid + ring redness)."""
    #r = clahe_lab(resize(im)).astype(np.float32)
    r = resize(im).astype(np.float32)
    s = r.shape[0]
    B, G, R = r[..., 0], r[..., 1], r[..., 2]
    tot = R + G + B + 1.0
    red = (R - 0.5 * (G + B)) / tot
    L = tot / 3.0
    yy, xx = np.mgrid[:s, :s]
    c = (s - 1) / 2.0
    rad = np.hypot(yy - c, xx - c) / (s / 2.0)
    inner = rad < 0.65                      # inside the ring
    ring = (rad > 0.80) & (rad < 0.97)      # the red ring itself
    # the disc's own "white" level (robust to the pictogram)
    white = np.percentile(L[inner], 90)
    dark = (L < 0.55 * white).astype(np.float32)
    lo = int(round(0.19 * s))
    hi = s - lo
    cs = (hi - lo) // grid
    out = []
    for m in (red, dark):
        for i in range(grid):
            for j in range(grid):
                sl = (slice(lo + i * cs, lo + (i + 1) * cs),
                      slice(lo + j * cs, lo + (j + 1) * cs))
                w = inner[sl]
                out.append(float((m[sl] * w).sum() / max(w.sum(), 1)))
    out.append(float(red[ring].mean()))
    out.append(float(red[inner].mean()))
    out.append(float(dark[inner].mean()))
    left, right = inner & (xx < c), inner & (xx >= c)
    out.append(float(dark[left].mean() - dark[right].mean()))
    out.append(float(red[left].mean() - red[right].mean()))
    return np.asarray(out, np.float32)


# ---------------------------------------------------------------------------------------------
# Redness HOG. HOG on grey only sees brightness edges; after darkening or glare a red truck and the black strokes of
# a "30" look alike in grey. The redness map r = (R - (G+B)/2) / (R+G+B) is bright where the sign is red and dark
# elsewhere; it is a ratio, so a global darkening cancels. Its HOG describes the SHAPE of the red parts.
# (Idea from the literature: HOG on colour channels beats grey HOG; dev CV clean 0.9864 -> 0.9905.)
# ---------------------------------------------------------------------------------------------
def redmap(img):
    """BGR uint8 -> uint8 redness map (0 = not red, 255 = pure red)."""
    f = img.astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    red = (R - 0.5 * (G + B)) / (R + G + B + 1.0)
    return (np.clip(red, 0, 1) * 255).astype(np.uint8)


def red_digit_hog(im):
    """Redness HOG of the same central crop as digit_hog (for stage 3: red truck vs black '30')."""
    h, w = im.shape[:2]
    crop = im[int(.22 * h):int(.78 * h), int(.2 * w):int(.8 * w)]
    return hog(redmap(resize(crop, 48)), cells=8)


# Extract features from a single image
def extract(im):
    """im: HxWx3 uint8 BGR  ->  1-D float32 vector =
    [global: grey HOG + colour + redness HOG | digit-crop HOG | disc_block | signed digit HOG | redness digit HOG]."""
    #r = clahe_lab(resize(im))
    r = resize(im)
    g = np.concatenate([hog(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)), colour(r), hog(redmap(r))])
    return np.concatenate([g, digit_hog(im), disc_block(im), digit_hog_signed(im),
                           red_digit_hog(im)]).astype(np.float32)


N_HOG = (CELLS - 1) ** 2 * 4 * 9                          # = 2916 (one HOG of the 48x48 image)
N_GLOBAL = N_HOG + (4 * 16 + 18 + 4) + N_HOG              # = 5918 (grey HOG + colour + redness HOG)
N_DIGIT = 49 * 4 * 9                                      # = 1764
N_DIGIT_S = 25 * 4 * 18                                   # = 1800
N_RED_DIGIT = 49 * 4 * 9                                  # = 1764


def read_image(path):
    """Robust reader: returns 3-channel uint8 BGR or None (never raises)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        im = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return im
    except Exception:
        return None

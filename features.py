"""Feature extraction shared by train.py and predict.py (single source of truth).

Pipeline per image (all classical, deterministic):
  BGR image -> resize to SIZE x SIZE (INTER_AREA down / INTER_CUBIC up)
            -> CLAHE on the L channel of Lab (illumination normalisation)
            -> HOG on grey (hand-written, NumPy only: no dependency on OpenCV's HOG)
            -> colour descriptor in HSV (red / blue / white / dark masks on a 4x4 grid + hue histogram)
"""
import cv2
import numpy as np

SIZE = 48
CELLS = 10
HOG_EPS_FRAC = 0.1
cv2.setNumThreads(1)  # deterministic, avoids oversubscription


def resize(im, s=SIZE):
    h, w = im.shape[:2]
    # Use INTER_AREA for downscaling, INTER_CUBIC for upscaling (better quality)
    inter = cv2.INTER_AREA if s < min(h, w) else cv2.INTER_CUBIC
    return cv2.resize(im, (s, s), interpolation=inter)

# CLAHE -> Contrast Limited Adaptive Histogram Equalization
def clahe_lab(im, clip=2.0, tiles=4):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clip, (tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

# HOG -> Histogram of Oriented Gradients
def hog(gray, cells=CELLS, nb=9):
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * nb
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
       # raw 2x2-cell blocks
    blocks = [H[i:i + 2, j:j + 2].ravel() for i in range(cells - 1) for j in range(cells - 1)]
    norms = np.array([np.sqrt((b * b).sum()) for b in blocks])
    eps = HOG_EPS_FRAC * norms.mean() + 1e-3      # relative to THIS image's overall edge strength
    out = []
    for v in blocks:
        v = v / np.sqrt((v * v).sum() + eps * eps)   # weak blocks stay weak instead of being inflated
        v = np.minimum(v, 0.2)
        v = v / max(np.sqrt((v * v).sum()), 1.0)     # was: +1e-6 renorm, which re-inflates weak blocks
        out.append(v)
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
    out = [mk[:cs * grid, :cs * grid].reshape(grid, cs, grid, cs).mean((1, 3)).ravel() for mk in masks]
    hh = np.bincount((H[m] // 10).clip(0, 17), minlength=18).astype(np.float32)
    hh /= max(hh.sum(), 1)
    return np.concatenate(out + [hh, [mk.mean() for mk in masks]])

def ring_colour(im, bins=(0.0, 0.35, 0.7, 0.9, 1.01)):
    """Red / white / dark fraction in 4 concentric zones (centre to edge): 12 numbers."""
    s = im.shape[0]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    H, Sa, V = [hsv[..., i].astype(np.int32) for i in range(3)]
    V = np.clip(V * (200.0 / max(np.percentile(V, 90), 1.0)), 0, 255)   # brightness-normalised
    yy, xx = np.mgrid[:s, :s]
    rr = np.hypot(yy - (s - 1) / 2, xx - (s - 1) / 2) / (s / 2)
    red = (Sa > 70) & ((H < 10) | (H > 165))
    white = (Sa < 50) & (V > 150)
    dark = V < 60
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        zone = (rr >= lo) & (rr < hi)
        n = max(zone.sum(), 1)
        out += [red[zone].sum() / n, white[zone].sum() / n, dark[zone].sum() / n]
    return np.array(out, np.float32)


# Digit HOG: HOG of the central crop where the digits (20 / 30) live, at higher resolution
def digit_hog(im, s=48):
    """HOG of the central crop where the digits (20 / 30) live, at higher resolution."""
    h, w = im.shape[:2]
    crop = im[int(.22 * h):int(.78 * h), int(.2 * w):int(.8 * w)]
    r = clahe_lab(resize(crop, s))
    return hog(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), cells=6)

# Extract features from a single image
def extract(im):
    """im: HxWx3 uint8 BGR  ->  1-D float32 vector = [global HOG+colour | digit-crop HOG]."""
    # r = clahe_lab(resize(im), clip=12.0, tiles=4)
    r=resize(im)
    g = np.concatenate([hog(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)), colour(r),ring_colour(r)])
    return np.concatenate([g, digit_hog(im)]).astype(np.float32)

# Global feature vector length: 49 HOG + 4x4x4 colour + 18 hue histogram + 4 mask means = 1764 + 86 = 1850
N_GLOBAL = (CELLS-1)**2  * 4 * 9 + (4 * 16 + 18 + 4)   + 12 # = 1764 + 86

def read_image(path):
    """Robust reader: returns 3-channel uint8 BGR or None (never raises)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        im = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return im
    except Exception:
        return None

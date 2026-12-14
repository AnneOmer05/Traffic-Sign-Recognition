"""Feature extraction shared by train.py and predict.py (single source of truth).

All steps are classical and deterministic. For each BGR image, extract()
concatenates:

  1. Global features of the image resized to SIZE x SIZE:
       - HOG of the grey image (hand-written in NumPy, not OpenCV's HOG)
       - colour descriptor: red / blue / white / dark masks + hue histogram
       - HOG of the redness map (ring, triangle border, red truck)
       - HOG of the blueness map (blue disc and white arrow of class 4)
  2. HOG of the digit crop, placed relative to the detected red ring
  3. Inner-disc redness / darkness descriptor (class 1 "30" vs class 2 "No Heavy Trucks")
  4. Signed HOG of the digit crop (20 vs 30)
  5. Redness HOG of the digit crop (30 vs trucks)
  6. Unsigned and signed HOG of a fixed triangle-interior crop
"""

import cv2
import numpy as np

cv2.setNumThreads(1)  # deterministic, avoids oversubscription

SIZE = 48  # side of the resized image
CELLS = 10  # HOG cells per side for the global grey HOG
COLOUR_CELLS = 6  # coarser cells for the redness / blueness HOGs (big, simple shapes)
NDISC = 23  # length of the inner-disc descriptor
K_OPEN = np.ones((3, 3), np.uint8)  # kernel of the morphological opening

# Ring search (in RING_S x RING_S coordinates)
RING_S = 48
RING_OFFS = range(-4, 5, 2)  # candidate centre offsets from the image centre
RING_RADII = np.arange(12, 24)  # candidate radii
# Half-width / half-height of the digit crop as multiples of the ring radius R.
# Chosen so that a typical ring (R = 15 px) gives the same box as the fallback crop.
KX, KY = 0.30 * RING_S / 15, 0.28 * RING_S / 15

# Feature block lengths
N_HOG = (CELLS - 1) ** 2 * 4 * 9  # 2916: grey HOG
N_HOG_COL = (COLOUR_CELLS - 1) ** 2 * 4 * 9  # 900: redness / blueness HOG
N_GLOBAL = (
    N_HOG + (4 * 16 + 18 + 4) + 2 * N_HOG_COL
)  # 4802: grey HOG + colour + redness + blueness
N_DIGIT = 49 * 4 * 9  # 1764: unsigned HOG, 8 x 8 cells
N_DIGIT_S = 25 * 4 * 18  # 1800: signed HOG, 6 x 6 cells
N_RED_DIGIT = 49 * 4 * 9  # 1764: redness HOG of the digit crop
N_TRI = N_DIGIT + N_DIGIT_S  # 3564: both triangle-crop HOGs


# Basic helpers
def read_image(path):
    """Robust reader: returns 3-channel uint8 BGR or None (never raises)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def resize(im, s=SIZE):
    """Resize to s x s (INTER_AREA when downscaling, INTER_CUBIC otherwise)."""
    h, w = im.shape[:2]
    inter = cv2.INTER_AREA if s < min(h, w) else cv2.INTER_CUBIC
    return cv2.resize(im, (s, s), interpolation=inter)


def redmap(img):
    """BGR uint8 -> uint8 redness map (0 = not red, 255 = pure red).

    A ratio of channels, so a global darkening cancels out.
    """
    f = img.astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    red = (R - 0.5 * (G + B)) / (R + G + B + 1.0)
    return (np.clip(red, 0, 1) * 255).astype(np.uint8)


def bluemap(img):
    """BGR uint8 -> uint8 blueness map (0 = not blue, 255 = pure blue).

    Works on dark blue signs, where fixed-threshold colour masks fail.
    """
    f = img.astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    blue = (B - 0.5 * (R + G)) / (R + G + B + 1.0)
    return (np.clip(blue, 0, 1) * 255).astype(np.uint8)


# HOG (Histogram of Oriented Gradients)
def hog(gray, cells=CELLS, nb=9, signed=False):
    """HOG of a square single-channel image, with 2 x 2 block normalisation.

    cells: cells per side; nb: orientation bins;
    signed: use 0..360 degrees instead of 0..180.
    """
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)

    # Split each pixel's magnitude between its two nearest orientation bins
    period = 2 * np.pi if signed else np.pi
    ang = (np.arctan2(gy, gx) % period) / period * nb
    b0 = np.floor(ang).astype(int) % nb
    fr = ang - np.floor(ang)
    b1 = (b0 + 1) % nb

    s = gray.shape[0]
    cs = s // cells  # cell size in pixels
    n = cells * cs  # side of the area covered by the cells
    o = (s - n) // 2  # offset that centres this area in the image
    H = np.zeros((cells, cells, nb), np.float32)
    mc = mag[o : o + n, o : o + n].reshape(cells, cs, cells, cs)
    for b, wt in ((b0, 1 - fr), (b1, fr)):
        bb = b[o : o + n, o : o + n].reshape(cells, cs, cells, cs)
        ww = mc * wt[o : o + n, o : o + n].reshape(cells, cs, cells, cs)
        for k in range(nb):
            H[..., k] += (ww * (bb == k)).sum((1, 3))

    # Block normalisation: normalise, clip at 0.2, normalise again
    out = []
    for i in range(cells - 1):
        for j in range(cells - 1):
            v = H[i : i + 2, j : j + 2].ravel()
            v = v / np.sqrt((v * v).sum() + 1e-6)
            v = np.minimum(v, 0.2)
            out.append(v / np.sqrt((v * v).sum() + 1e-6))
    return np.concatenate(out)


# Colour descriptor
def colour(im, grid=4):
    """Red / blue / white / dark fractions on a grid x grid layout,
    followed by a hue histogram and the overall fraction of each mask."""
    s = im.shape[0]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    H, Sa, V = [hsv[..., i].astype(np.int32) for i in range(3)]
    m = Sa > 70  # ignore weakly saturated pixels in red / blue / hue
    masks = (
        m & ((H < 10) | (H > 165)),  # red
        m & (H > 95) & (H < 135),  # blue
        (Sa < 50) & (V > 150),  # white
        V < 60,
    )  # dark
    cs = s // grid  # cell size
    out = [
        mk[: cs * grid, : cs * grid].reshape(grid, cs, grid, cs).mean((1, 3)).ravel()
        for mk in masks
    ]
    hh = np.bincount((H[m] // 10).clip(0, 17), minlength=18).astype(np.float32)
    hh /= max(hh.sum(), 1)
    return np.concatenate(out + [hh, [mk.mean() for mk in masks]])


# Digit crop placed relative to the red ring
#
# The ring's size varies by about +-15 % between images, so with a fixed box the
# digit lands at a different place and scale each time. Cropping around the
# detected ring fixes that (dev CV clean 0.9905 -> 0.9925, class-0 recall
# 0.869 -> 0.915).
def find_ring(im):
    """Return (cx, cy, R) of the red ring in RING_S coordinates, or None.

    Small Hough-style search: the (centre, radius) whose 3 px wide ring has the
    highest mean redness wins. It is rejected if that score is below
    max(2 x the image's mean redness, 20).
    """
    S = RING_S
    r = redmap(resize(im, S)).astype(np.float64)
    yy, xx = np.mgrid[:S, :S]
    best = (-1, None)
    for dy in RING_OFFS:
        for dx in RING_OFFS:
            cy, cx = (S - 1) / 2 + dy, (S - 1) / 2 + dx
            d = (
                np.rint(np.hypot(yy - cy, xx - cx)).astype(int).ravel()
            )  # distance to centre
            tot = np.bincount(d, r.ravel(), minlength=40)[:40]  # redness per distance
            cnt = np.bincount(d, minlength=40)[:40]  # pixels per distance
            for R in RING_RADII:  # radii R-1, R, R+1
                sc = tot[R - 1 : R + 2].sum() / max(cnt[R - 1 : R + 2].sum(), 1)
                if sc > best[0]:
                    best = (sc, (cx, cy, R))
    if best[0] < max(2 * r.mean(), 20):
        return None
    return best[1]


def digit_crop(im):
    """Crop of the digits (20 / 30) or truck / car, taken from the original image."""
    h, w = im.shape[:2]
    ring = find_ring(im)
    if ring is None:  # no clear ring: fixed central box
        return im[int(0.22 * h) : int(0.78 * h), int(0.2 * w) : int(0.8 * w)]
    cx, cy, R = ring
    sx, sy = w / RING_S, h / RING_S  # ring coordinates -> original coordinates
    x0, x1 = int(max(0, (cx + 0.5 - KX * R) * sx)), int(
        min(w, (cx + 0.5 + KX * R) * sx)
    )
    y0, y1 = int(max(0, (cy + 0.5 - KY * R) * sy)), int(
        min(h, (cy + 0.5 + KY * R) * sy)
    )
    return im[y0:y1, x0:x1]


# Digit-crop HOGs
def digit_gray(im, s=48):
    """Grey digit crop resized to s x s, with a 3x3 morphological opening.

    The opening removes thin bright streaks (e.g. rain) and keeps the dark digits.
    """
    r = resize(digit_crop(im), s)
    return cv2.morphologyEx(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), cv2.MORPH_OPEN, K_OPEN)


def digit_hog(im, s=48):
    """Unsigned HOG of the grey digit crop."""
    return hog(digit_gray(im, s), cells=8)


def digit_hog_signed(im, s=48):
    """Signed (0..360 degrees) HOG of the grey digit crop, for stage 2 (20 vs 30)."""
    return hog(digit_gray(im, s), cells=6, nb=18, signed=True)


def red_digit_hog(im):
    """Redness HOG of the digit crop, for stage 3 (red truck vs black "30")."""
    return hog(redmap(resize(digit_crop(im), 48)), cells=8)


# Triangle-crop HOGs
def tri_gray(im, s=48):
    """Fixed triangle-interior grey crop (rows 25-88 %, cols 18-82 %), resized and opened."""
    h, w = im.shape[:2]
    crop = im[int(0.25 * h) : int(0.88 * h), int(0.18 * w) : int(0.82 * w)]
    r = resize(crop, s)
    return cv2.morphologyEx(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), cv2.MORPH_OPEN, K_OPEN)


def tri_hog(im, s=48):
    """Unsigned HOG of the triangle crop."""
    return hog(tri_gray(im, s), cells=8)


def tri_hog_signed(im, s=48):
    """Signed HOG of the triangle crop."""
    return hog(tri_gray(im, s), cells=6, nb=18, signed=True)


# Inner-disc descriptor: class 1 (Speed Limit 30) vs class 2 (No Heavy Trucks)
#
# Both have the same red ring and differ inside it: "30" is black strokes only,
# "no heavy trucks" is a red truck (left) and a black car (right). Everything
# here is brightness-invariant: redness is a ratio and "dark" is relative to the
# disc's own white level.
def disc_block(im, grid=3):
    """BGR uint8 -> float32 vector of length NDISC.

    Layout: redness grid, darkness grid, then ring redness, inner redness,
    inner darkness, left-right darkness and left-right redness.
    """
    r = resize(im).astype(np.float32)
    s = r.shape[0]
    B, G, R = r[..., 0], r[..., 1], r[..., 2]
    tot = R + G + B + 1.0
    red = (R - 0.5 * (G + B)) / tot
    L = tot / 3.0

    yy, xx = np.mgrid[:s, :s]
    c = (s - 1) / 2.0
    rad = np.hypot(yy - c, xx - c) / (s / 2.0)
    inner = rad < 0.65  # inside the ring
    ring = (rad > 0.80) & (rad < 0.97)  # the red ring itself

    white = np.percentile(L[inner], 90)  # robust to the pictogram
    dark = (L < 0.55 * white).astype(np.float32)

    lo = int(round(0.19 * s))
    hi = s - lo
    cs = (hi - lo) // grid
    out = []
    for m in (red, dark):
        for i in range(grid):
            for j in range(grid):
                sl = (
                    slice(lo + i * cs, lo + (i + 1) * cs),
                    slice(lo + j * cs, lo + (j + 1) * cs),
                )
                w = inner[sl]
                out.append(float((m[sl] * w).sum() / max(w.sum(), 1)))
    out.append(float(red[ring].mean()))
    out.append(float(red[inner].mean()))
    out.append(float(dark[inner].mean()))
    left, right = inner & (xx < c), inner & (xx >= c)
    out.append(float(dark[left].mean() - dark[right].mean()))
    out.append(float(red[left].mean() - red[right].mean()))
    return np.asarray(out, np.float32)


# Full feature vector
def extract(im):
    """HxWx3 uint8 BGR -> 1-D float32 feature vector.

    Order: global (N_GLOBAL) | digit HOG (N_DIGIT) | disc (NDISC) |
    signed digit HOG (N_DIGIT_S) | redness digit HOG (N_RED_DIGIT) |
    triangle HOGs (N_TRI).
    """
    r = resize(im)
    global_features = np.concatenate(
        [
            hog(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)),
            colour(r),
            hog(redmap(r), cells=COLOUR_CELLS),
            hog(bluemap(r), cells=COLOUR_CELLS),
        ]
    )
    return np.concatenate(
        [
            global_features,
            digit_hog(im),
            disc_block(im),
            digit_hog_signed(im),
            red_digit_hog(im),
            tri_hog(im),
            tri_hog_signed(im),
        ]
    ).astype(np.float32)

"""Feature extraction shared by train.py and predict.py (single source of truth).

Pipeline per image (all classical, deterministic):
  BGR image -> resize to SIZE x SIZE (INTER_AREA down / INTER_CUBIC up)
            -> CLAHE on the L channel of Lab (illumination normalisation)
            -> HOG on grey (hand-written, NumPy only: no dependency on OpenCV's HOG)
            -> colour descriptor in HSV (red / blue / white / dark masks on a 4x4 grid + hue histogram)
            -> HOG of the REDNESS map (edges of red shapes: ring, triangle border, red truck; brightness-invariant)
            -> HOG of the BLUENESS map (blue disc + white arrow of class 4; brightness-invariant)
            -> 3x3 morphological opening on the grey digit crop (removes thin white streaks)
            -> digit crop placed relative to the detected red ring (find_ring), for the digit HOGs below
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
    o = (s - n) // 2                         # NEW: offset so the n x n window is centred (4 px for 48 / 10 cells)
    H = np.zeros((cells, cells, nb), np.float32)
    mc = mag[o:o + n, o:o + n].reshape(cells, cs, cells, cs)                  # was mag[:n, :n]
    for b, wt in ((b0, 1 - fr), (b1, fr)):
        bb = b[o:o + n, o:o + n].reshape(cells, cs, cells, cs)                # was b[:n, :n]
        ww = mc * wt[o:o + n, o:o + n].reshape(cells, cs, cells, cs)          # was wt[:n, :n]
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

# ---------------------------------------------------------------------------------------------
# Digit crop RELATIVE TO THE RED RING. The ring's size varies by about +-15 % between images, so in a fixed box of the
# image the "2" / "3" sits at a different place and scale every time. We find the ring (a small Hough-style search for
# circles near the centre, on the redness map) and cut the crop around it. Dev CV clean 0.9905 -> 0.9925,
# class-0 recall 0.869 -> 0.915.
#   - for each candidate centre (offsets -4..4 px, step 2, around the centre of the 48x48 image) and radius 12..23 px,
#     score = mean redness on a ring 3 px wide; the best (centre, radius) wins;
#   - if even the best ring is hardly red (score < 2 x the image's mean redness, or < 20/255) -> no ring found ->
#     the old fixed box (rows 22-78 %, cols 20-80 %);
#   - crop = centre +- KX * R (columns), +- KY * R (rows), cut from the ORIGINAL image (full resolution).
#     KX, KY are chosen so that a ring of typical size (R = 15 px) gives exactly the old fixed box.
# ---------------------------------------------------------------------------------------------
RING_S = 48
KX, KY = 0.30 * RING_S / 15, 0.28 * RING_S / 15
RING_OFFS = range(-4, 5, 2)
RING_RADII = np.arange(12, 24)


def find_ring(im):
    """-> (cx, cy, R) of the red ring in 48x48 coordinates, or None if there is no clear ring."""
    S = RING_S
    r = redmap(resize(im, S)).astype(np.float64)
    yy, xx = np.mgrid[:S, :S]
    best = (-1, None)
    for dy in RING_OFFS:
        for dx in RING_OFFS:
            cy, cx = (S - 1) / 2 + dy, (S - 1) / 2 + dx
            d = np.rint(np.hypot(yy - cy, xx - cx)).astype(int).ravel()   # distance of each pixel to the centre
            tot = np.bincount(d, r.ravel(), minlength=40)[:40]            # redness summed per distance
            cnt = np.bincount(d, minlength=40)[:40]                       # pixels per distance
            for R in RING_RADII:                                         # ring 3 px wide: radii R-1, R, R+1
                sc = tot[R - 1:R + 2].sum() / max(cnt[R - 1:R + 2].sum(), 1)
                if sc > best[0]:
                    best = (sc, (cx, cy, R))
    if best[0] < max(2 * r.mean(), 20):
        return None
    return best[1]


def digit_crop(im):
    """Central crop where the digits (20 / 30) or the truck/car live, placed relative to the detected ring."""
    h, w = im.shape[:2]
    ring = find_ring(im)
    if ring is None:                                         # no ring found: old fixed box
        return im[int(.22 * h):int(.78 * h), int(.2 * w):int(.8 * w)]
    cx, cy, R = ring
    sx, sy = w / RING_S, h / RING_S                          # 48x48 coordinates -> original coordinates
    x0, x1 = int(max(0, (cx + 0.5 - KX * R) * sx)), int(min(w, (cx + 0.5 + KX * R) * sx))
    y0, y1 = int(max(0, (cy + 0.5 - KY * R) * sy)), int(min(h, (cy + 0.5 + KY * R) * sy))
    return im[y0:y1, x0:x1]


# Digit HOG: HOG of the central crop where the digits (20 / 30) live, at higher resolution.
# The grey crop first gets a 3x3 morphological OPENING (erosion then dilation): it removes BRIGHT structures thinner
# than the kernel (white rain dashes, thin streaks) and keeps the DARK digits. Dev CV: fewer 20 <-> 30 errors.
K_OPEN = np.ones((3, 3), np.uint8)


def digit_gray(im, s=48):
    """Grey digit crop (ring-relative), resized to s x s, with the 3x3 opening applied."""
    #r = clahe_lab(resize(digit_crop(im), s))
    r = resize(digit_crop(im), s)
    return cv2.morphologyEx(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), cv2.MORPH_OPEN, K_OPEN)


def digit_hog(im, s=48):
    """HOG of the central crop where the digits (20 / 30) live, at higher resolution."""
    return hog(digit_gray(im, s), cells=8)


def digit_hog_signed(im, s=48):
    """Signed (0..360 deg) HOG of the symmetric central crop for Stage 2 (20 vs 30)."""
    return hog(digit_gray(im, s), cells=6, nb=18, signed=True)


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


# Blueness map: the same idea for the BLUE sign (class 4, Go Straight). The fixed-threshold blue mask in colour()
# fails on dark blue signs; the ratio b = (B - (R+G)/2) / (R+G+B) does not. Its HOG describes the blue disc and the
# white arrow cut out of it. The coloured parts are big, simple shapes, so the redness and blueness HOGs of the whole
# sign use coarse cells (6 x 6 cells of 8 px = 900 numbers each); the fine detail is in the grey HOG.
# (Dev CV clean 0.9925 -> 0.9940, stressed 0.893 -> 0.904, together with the digit opening above.)
COLOUR_CELLS = 6


def bluemap(img):
    """BGR uint8 -> uint8 blueness map (0 = not blue, 255 = pure blue)."""
    f = img.astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    blue = (B - 0.5 * (R + G)) / (R + G + B + 1.0)
    return (np.clip(blue, 0, 1) * 255).astype(np.uint8)


def red_digit_hog(im):
    """Redness HOG of the same central crop as digit_hog (for stage 3: red truck vs black '30')."""
    return hog(redmap(resize(digit_crop(im), 48)), cells=8)


def tri_gray(im, s=48):
    """Fixed triangle-interior grey crop (rows 25-88%, cols 18-82%), resized to s x s, 3x3 opening."""
    h, w = im.shape[:2]
    crop = im[int(0.25 * h):int(0.88 * h), int(0.18 * w):int(0.82 * w)]
    r = resize(crop, s)
    return cv2.morphologyEx(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), cv2.MORPH_OPEN, K_OPEN)


def tri_hog(im, s=48):
    return hog(tri_gray(im, s), cells=8)


def tri_hog_signed(im, s=48):
    return hog(tri_gray(im, s), cells=6, nb=18, signed=True)


# Extract features from a single image
def extract(im):
    """im: HxWx3 uint8 BGR  ->  1-D float32 vector =
    [global: grey HOG + colour + redness HOG + blueness HOG | digit-crop HOG | disc_block | signed digit HOG |
     redness digit HOG]."""
    #r = clahe_lab(resize(im))
    r = resize(im)
    g = np.concatenate([hog(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)), colour(r),
                        hog(redmap(r), cells=COLOUR_CELLS), hog(bluemap(r), cells=COLOUR_CELLS)])
    return np.concatenate([g, digit_hog(im), disc_block(im), digit_hog_signed(im),
                           red_digit_hog(im), tri_hog(im), tri_hog_signed(im)]).astype(np.float32)


N_HOG = (CELLS - 1) ** 2 * 4 * 9                          # = 2916 (grey HOG of the 48x48 image)
N_HOG_COL = (COLOUR_CELLS - 1) ** 2 * 4 * 9               # = 900  (redness / blueness HOG, coarse cells)
N_GLOBAL = N_HOG + (4 * 16 + 18 + 4) + 2 * N_HOG_COL      # = 4802 (grey HOG + colour + redness HOG + blueness HOG)
N_DIGIT = 49 * 4 * 9                                      # = 1764
N_DIGIT_S = 25 * 4 * 18                                   # = 1800
N_RED_DIGIT = 49 * 4 * 9                                  # = 1764
N_TRI = N_DIGIT + N_DIGIT_S                               # = 3564


def read_image(path):
    """Robust reader: returns 3-channel uint8 BGR or None (never raises)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        im = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return im
    except Exception:
        return None

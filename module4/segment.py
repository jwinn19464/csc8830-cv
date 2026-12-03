"""Module 4 - exact human boundary with classical CV only (no deep learning / ML).

Q1 RGB (default, "graphcut"): box around the person (or whole image) -> cv2.grabCut min-cut
            -> opening -> largest component -> hole filling -> contour
Q1 RGB ("histogram"): Lab colour -> background colour histogram (border band, or outside the box)
            -> per-pixel person score (back-projection) -> Otsu + hysteresis threshold
            -> morphology -> largest component -> watershed refinement -> contour
Q2 Thermal: CLAHE -> polarity (people are usually brighter / hotter) -> Otsu -> morphology
            -> largest component -> watershed refinement -> contour

    python -m module4.segment --image person.jpg --mode rgb [--box X Y W H] [--method histogram]
    python -m module4.segment --image thermal.png --mode thermal
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
from skimage.filters import apply_hysteresis_threshold


def largest_component(mask: np.ndarray, seed=None) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return mask
    if seed is not None and lab[seed[1], seed[0]] > 0:
        k = lab[seed[1], seed[0]]
    else:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return np.uint8(lab == k) * 255


def big_components(mask: np.ndarray, frac=0.05) -> np.ndarray:
    """Keep every blob at least `frac` of the biggest one. A dark collar or a belt can cut a person
    into pieces (head and body), so keeping only the single biggest blob would drop the head."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return mask
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= frac * areas.max())
    return np.uint8(np.isin(lab, keep)) * 255


def fill_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    ff = mask.copy()
    m = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, m, (0, 0), 255)
    return mask | cv2.bitwise_not(ff)


def watershed_refine(img_bgr, mask, band=None):
    """Grow/shrink the coarse mask to the strongest nearby edges with marker watershed."""
    h, w = mask.shape
    band = band or max(5, int(0.015 * max(h, w)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    sure_fg = cv2.erode(mask, k)
    sure_bg = cv2.dilate(mask, k) == 0
    markers = np.zeros((h, w), np.int32)
    markers[sure_bg] = 1
    markers[sure_fg > 0] = 2
    img = img_bgr if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    cv2.watershed(cv2.GaussianBlur(img, (3, 3), 0), markers)
    out = np.uint8(markers == 2) * 255
    return fill_holes(cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))


def boundary(mask):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea).reshape(-1, 2) if cs else np.zeros((0, 2), int)


def color_histogram(lab8, where, bins=16):
    """3D colour histogram (L, a, b) of the pixels in `where`, scaled so the biggest bin is 1.

    This is plain counting, nothing is trained: we just ask "how often does this colour show up
    in the background?". A little blur on the histogram lets nearby colours share their counts,
    so a background colour that is slightly lighter in one spot still counts as background.
    """
    h = cv2.calcHist([lab8], [0, 1, 2], np.uint8(where) * 255, [bins] * 3, [0, 256] * 3)
    h = cv2.GaussianBlur(h.reshape(bins, bins * bins), (3, 3), 0).reshape(bins, bins, bins)  # smooth over L and a
    return h / (h.max() + 1e-9)


def back_project(lab8, hist, bins=16):
    """Look up every pixel's colour in a histogram (like cv2.calcBackProject, but float)."""
    q = (lab8.astype(np.int32) * bins) // 256
    return hist[q[..., 0], q[..., 1], q[..., 2]]


def segment_rgb_histogram(img_bgr, box=None, lo_frac=0.5, smooth=7):
    """Return (mask 0/255, steps dict). box = (x, y, w, h) around the person, optional.

    1. Lab colour, so distances between colours act more like what our eyes see.
    2. Background colour histogram from a band around the image border (or everything outside the box).
    3. If there is a box, also a histogram of the colours inside it; the person score of a pixel is
       p_in / (p_in + p_bg). With no box it is just 1 - p_bg ("how unusual is this colour for the background").
    4. Blur the score, then hysteresis threshold: Otsu picks the high threshold, pixels above it are seeds,
       and pixels above lo_frac * high only count if they touch a seed.
    5. Close/open, keep the biggest blob (or the one under the box centre), fill holes -> coarse mask.
    6. Marker watershed pulls the coarse outline onto the nearest strong edges -> exact boundary.
    """
    h, w = img_bgr.shape[:2]
    lab8 = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB)

    # where to learn "background" from
    bgm = np.zeros((h, w), bool)
    if box is not None:
        x, y, bw, bh = [int(v) for v in box]
        bgm[:] = True
        bgm[max(0, y):y + bh, max(0, x):x + bw] = False
    else:
        b = max(4, int(0.06 * min(h, w)))
        bgm[:b], bgm[:, :b], bgm[:, -b:] = True, True, True
        # people usually touch the bottom edge, so only use the bottom corners there
        bgm[-b:, :b] = bgm[-b:, -b:] = True

    p_bg = back_project(lab8, color_histogram(lab8, bgm))
    if box is not None:
        p_in = back_project(lab8, color_histogram(lab8, ~bgm))
        score = p_in / (p_in + p_bg + 1e-6)
    else:
        score = 1.0 - p_bg
    score = cv2.GaussianBlur(score.astype(np.float32), (0, 0), smooth / 3)

    s8 = np.uint8(np.clip(score, 0, 1) * 255)
    roi = ~bgm if box is not None else np.ones((h, w), bool)
    hi, _ = cv2.threshold(s8[roi].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw = apply_hysteresis_threshold(s8.astype(float), lo_frac * hi, hi) & roi

    m = np.uint8(raw) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    seed = (int(box[0] + box[2] / 2), int(box[1] + box[3] / 2)) if box is not None else None
    coarse = fill_holes(largest_component(m, seed))
    final = largest_component(watershed_refine(img_bgr, coarse), seed)
    if box is not None:
        final[~roi] = 0
    return final, {"person score": s8, "hysteresis": np.uint8(raw) * 255, "coarse mask": coarse, "final mask": final}


def segment_rgb_graphcut(img_bgr, box=None, iters=8):
    """Graph cut (cv2.grabCut) inside a box, then clean-up. Returns (mask 0/255, steps dict).

    Every pixel gets a cost for being "person" and a cost for being "background" (from colour
    statistics of this one image: inside the box vs outside it), plus a cost for cutting between two
    similar-looking neighbours. A min-cut finds the cheapest split, so the boundary lands on real
    colour edges. Nothing is trained on other images and there is no pretrained model.
    With no box, the box is the whole image minus a thin border.
    """
    h, w = img_bgr.shape[:2]
    if box is None:
        b = max(4, int(0.04 * min(h, w)))
        box = (b, b, w - 2 * b, h - b)  # people usually reach the bottom edge, so no margin there
    x, y, bw, bh = [int(v) for v in box]
    x, y = max(0, x), max(0, y)
    bw, bh = max(2, min(bw, w - x)), max(2, min(bh, h - y))
    gc = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, gc, (x, y, bw, bh), bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    raw = np.uint8((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)) * 255
    m = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    final = fill_holes(big_components(m))
    labels = np.uint8(np.choose(gc, [0, 255, 70, 170]))  # sure bg, sure fg, probable bg, probable fg
    return final, {"graph-cut labels (dark = background, light = person)": labels, "raw cut": raw, "final mask": final}


def segment_rgb(img_bgr, box=None, method="graphcut"):
    if method == "graphcut":
        return segment_rgb_graphcut(img_bgr, box)
    return segment_rgb_histogram(img_bgr, box)


def segment_thermal(img, hot_is_bright=True):
    """Thermal: a person is usually warmer (brighter) than what is around them.

    1. Light blur, then CLAHE so a cold room and a warm room both get usable contrast.
    2. Otsu picks the warm/cool cut-off from the histogram on its own.
    3. Small opening (removes speckle) and a small closing (joins little cracks) - kept small on
       purpose so the gap between legs, or between an arm and the body, is not glued shut.
    4. Keep the biggest warm blob, fill holes inside it (cooler clothing patches), then the same
       watershed step as the RGB case pulls the outline onto the strongest nearby edges.
    """
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if not hot_is_bright:
        g = 255 - g
    eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.GaussianBlur(g, (5, 5), 0))
    _, th = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    coarse = fill_holes(largest_component(m))
    final = largest_component(watershed_refine(cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR), coarse, band=3))
    return final, {"CLAHE": eq, "Otsu": th, "coarse mask": coarse, "final mask": final}


def overlay(img_bgr, mask, color=(0, 255, 0), other=None, other_color=(255, 0, 255)):
    out = img_bgr.copy() if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    tint = out.copy()
    tint[mask > 0] = (0.55 * tint[mask > 0] + 0.45 * np.array(color)).astype(np.uint8)
    t = max(2, out.shape[1] // 300)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(tint, cs, -1, color, t)
    if other is not None:
        cs2, _ = cv2.findContours(other, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(tint, cs2, -1, other_color, t)
    return tint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--mode", choices=["rgb", "thermal"], default="rgb")
    ap.add_argument("--box", nargs=4, type=int)
    ap.add_argument("--method", choices=["graphcut", "histogram"], default="graphcut")
    ap.add_argument("--out", default="mask.png")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    mask, _ = segment_rgb(img, a.box, a.method) if a.mode == "rgb" else segment_thermal(img)
    cv2.imwrite(a.out, mask)
    print(f"wrote {a.out}: {int((mask > 0).sum())} person pixels")


if __name__ == "__main__":
    main()

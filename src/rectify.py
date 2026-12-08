"""Iteration 1: find the receipt and warp it flat (DECISIONS.md D12).

    python src/rectify.py   # scores detection on SRD vs labelled corners, saves figures/rectify/

Method: downscale -> blur -> three candidate masks, tried in order:
  1. "paper": bright (Otsu on HSV value) AND low saturation pixels, i.e. white paper,
  2. "otsu": Otsu threshold on grayscale (bright receipt on a darker background),
  3. "edges": Canny edges thickened with a dilation,
-> 5 largest contours -> convex hull -> polygon approximation -> first convex 4-point polygon
covering 15-97% of the image. The quad must then pass a plausibility check (every corner angle within
85-95 deg, opposite sides within 10% in length), otherwise a wrong corner would shear the receipt and
push prices onto the wrong text row; an implausible quad is replaced by its axis-aligned bounding box
(a plain crop, no shear). The quad is expanded outward by 6% first so no text is clipped.
If no quad is found at all we fall back to the original image.
Mask order and hull: src/dev/rectify_variants.py (SRD validation). Check and margin:
src/dev/rectify_margin.py (SRD validation CER and CORD validation item F1).
"""
import json

import cv2
import numpy as np
from shapely.geometry import Polygon

from common import FIGURES, RESULTS

WORK_H = 800          # detection runs on a downscaled copy
MIN_AREA, MAX_AREA = 0.15, 0.97
EPS = [0.02, 0.03, 0.05]
MIN_ANGLE, MIN_SIDE_RATIO = 85, 0.9   # plausibility check, see plausible_quad
MARGIN = 0.06                          # expand the detected quad outward before warping


def order_corners(pts):
    """Return 4x2 float32 in TL, TR, BR, BL order."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def _candidate_masks(small):
    hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
    _, bright = cv2.threshold(hsv[..., 2], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = cv2.bitwise_and(bright, (hsv[..., 1] < 60).astype(np.uint8) * 255)
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    blur = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return [("paper", paper), ("otsu", otsu), ("edges", edges)]


def detect_quad(img):
    """Return (quad 4x2 in original pixel coords or None, method name)."""
    h, w = img.shape[:2]
    scale = WORK_H / h
    small = cv2.resize(img, (int(round(w * scale)), WORK_H), interpolation=cv2.INTER_AREA)
    area = small.shape[0] * small.shape[1]
    for name, mask in _candidate_masks(small):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
            c = cv2.convexHull(c)
            peri = cv2.arcLength(c, True)
            for eps in EPS:
                approx = cv2.approxPolyDP(c, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    frac = cv2.contourArea(approx) / area
                    if MIN_AREA <= frac <= MAX_AREA:
                        return order_corners(approx) / scale, name
    return None, "fallback"


def plausible_quad(quad, min_angle=MIN_ANGLE, min_side_ratio=MIN_SIDE_RATIO):
    """Reject quads that would shear the receipt: every corner angle within [min_angle, 180 - min_angle]
    and each pair of opposite sides with length ratio >= min_side_ratio."""
    q = np.asarray(quad, dtype=np.float64)
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        ang = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))
        if not (min_angle <= ang <= 180 - min_angle):
            return False
    side = [np.linalg.norm(q[(i + 1) % 4] - q[i]) + 1e-9 for i in range(4)]
    return min(side[0], side[2]) / max(side[0], side[2]) >= min_side_ratio and \
        min(side[1], side[3]) / max(side[1], side[3]) >= min_side_ratio


def expand_quad(quad, margin, shape, clip=True):
    """Push each corner away from the centroid by `margin` x (corner-centroid distance), clipped to the image
    unless clip=False. Clipping text off the receipt costs far more than keeping a little background (D12)."""
    c = quad.mean(axis=0)
    q = c + (quad - c) * (1 + margin)
    if clip:
        h, w = shape[:2]
        q[:, 0] = np.clip(q[:, 0], 0, w - 1)
        q[:, 1] = np.clip(q[:, 1], 0, h - 1)
    return q.astype(np.float32)


def warp(img, quad):
    """Perspective-warp the quadrilateral (TL, TR, BR, BL) to an upright rectangle."""
    tl, tr, br, bl = quad
    W = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    H = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------ v2: Hough fallback + looser check
# Iteration 11 (DECISIONS.md D27). Developed on SRD validation corners (raw IoU vs the labels, 30 images):
#  - v1 finds no quad on 15 of 198 SRD photos (receipt fills or runs off the frame). v2 then builds quads
#    from Hough lines, with the image borders as extra lines, and keeps the best-scoring one
#    (raw IoU 0.788 -> 0.864). Scoring EVERY candidate (contours from all masks + Hough) instead of taking
#    v1's first quad was worse in every scoring variant tried (0.44-0.77), so v1's quad is kept when found.
#  - v1's plausibility check (angles 85-95 deg, opposite sides within 10%) crops 73% of SRD test photos.
#    v2 allows opposite sides within 20% (perspective shortens the far side) and takes the angle threshold
#    from the mode, 'v2@75' = 75-105 deg. On SRD val, 85 deg + sides 0.8 warps 12 photos instead of 7
#    (warped IoU 0.93); 75 deg warps 18 (IoU 0.89). The choice is made on downstream F1, in
#    src/dev/iterations_dev.py.
#  - When warping, the expanded quad is not clipped to the frame (clipping a corner shears the warp).

V2_MIN_ANGLE = 85        # default plausibility threshold for mode 'v2' (same as v1)
V2_SIDE_RATIO = 0.8      # opposite sides within 20%
V2_OUTSIDE = 0.25        # Hough corners may lie up to 25% of the image size outside the frame
V2_MAX_LINES = 6         # strongest merged lines kept per orientation
V2_SANE_ANGLE = 45       # Hough candidates with a corner angle outside 45-135 deg are never considered
V2_BORDER_SUPPORT = 0.25  # edge support credited to a side lying on the image border (no evidence)


def _line_params(x1, y1, x2, y2):
    """(theta, rho) of the infinite line through two points, theta in [0, pi) = direction of the normal."""
    theta = np.arctan2(x2 - x1, -(y2 - y1)) % np.pi
    return theta, x1 * np.cos(theta) + y1 * np.sin(theta)


def _merged_lines(edges, shape):
    """Hough segments merged into infinite lines, split into near-horizontal and near-vertical, strongest
    first. Each line is (theta, rho, total segment length)."""
    h, w = shape
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=int(0.12 * min(h, w)), maxLineGap=15)
    horiz, vert = [], []
    for x1, y1, x2, y2 in ([] if segs is None else segs.reshape(-1, 4)):  # (N, 1, 4) or (N, 4)
        theta, rho = _line_params(float(x1), float(y1), float(x2), float(y2))
        length = float(np.hypot(x2 - x1, y2 - y1))
        deg = np.degrees(theta)
        group = horiz if abs(deg - 90) < 30 else vert if (deg < 30 or deg > 150) else None
        if group is None:
            continue
        for ln in group:  # merge with a line of similar angle and offset
            dth = abs(ln[0] - theta)
            if min(dth, np.pi - dth) < np.radians(5) and abs(abs(ln[1]) - abs(rho)) < 0.02 * np.hypot(h, w):
                ln[2] += length
                break
        else:
            group.append([theta, rho, length])
    pick = lambda g: [tuple(x) for x in sorted(g, key=lambda x: -x[2])[:V2_MAX_LINES]]
    return pick(horiz), pick(vert)


def _intersect(l1, l2):
    a = np.array([[np.cos(l1[0]), np.sin(l1[0])], [np.cos(l2[0]), np.sin(l2[0])]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    return np.linalg.solve(a, np.array([l1[1], l2[1]]))


def _hough_quads(edges, shape):
    """Quads from two near-horizontal and two near-vertical lines; the image borders count as lines."""
    h, w = shape
    horiz, vert = _merged_lines(edges, shape)
    horiz += [(np.pi / 2, 0.0, 0.0), (np.pi / 2, h - 1.0, 0.0)]       # top and bottom border
    vert += [(0.0, 0.0, 0.0), (0.0, w - 1.0, 0.0)]                     # left and right border
    quads = []
    for i, t in enumerate(horiz):
        for b in horiz[i + 1:]:
            for j, lft in enumerate(vert):
                for r in vert[j + 1:]:
                    pts = [_intersect(t, lft), _intersect(t, r), _intersect(b, r), _intersect(b, lft)]
                    if any(p is None for p in pts):
                        continue
                    q = np.array(pts, dtype=np.float32)
                    if (q[:, 0].min() < -V2_OUTSIDE * w or q[:, 0].max() > (1 + V2_OUTSIDE) * w or
                            q[:, 1].min() < -V2_OUTSIDE * h or q[:, 1].max() > (1 + V2_OUTSIDE) * h):
                        continue
                    quads.append(order_corners(q))
    return quads


def score_quad(quad, edges, edge_near, shape):
    """Hough candidate score in [0, 2]: edge support (mean over the four sides of the share of points sampled
    along the side that lie near an edge pixel; a side on or beyond the image border gets V2_BORDER_SUPPORT)
    plus text concentration (share of all edge pixels that lie inside the quad: printed text is dense in
    edges, tables mostly are not). A paper-colour term was tried first and dropped: on SRD 1001 the paper
    mask is the white table, not the receipt. None for an unusable quad."""
    h, w = shape
    q = np.asarray(quad, dtype=np.float32)
    if not plausible_quad(q, V2_SANE_ANGLE, 0.0):
        return None
    inside = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(inside, np.round(q).astype(np.int32), 1)
    if not MIN_AREA <= inside.mean() <= MAX_AREA:
        return None
    support = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        pts = a + np.linspace(0, 1, 60)[:, None] * (b - a)
        ok = (pts[:, 0] >= 2) & (pts[:, 0] <= w - 3) & (pts[:, 1] >= 2) & (pts[:, 1] <= h - 3)
        if ok.mean() < 0.5:
            support.append(V2_BORDER_SUPPORT)
            continue
        p = np.round(pts[ok]).astype(int)
        support.append(float(edge_near[p[:, 1], p[:, 0]].mean()))
    concentration = np.count_nonzero(edges[inside.astype(bool)]) / max(1, int(np.count_nonzero(edges)))
    return float(np.mean(support)) + float(concentration)


def detect_quad_v2(img):
    """Return (quad in original pixel coords or None, method). v1's quad when it finds one, else the
    best-scoring Hough quad (method 'hough'), else (None, 'fallback')."""
    quad, method = detect_quad(img)
    if quad is not None:
        return quad, method
    h, w = img.shape[:2]
    scale = WORK_H / h
    small = cv2.resize(img, (int(round(w * scale)), WORK_H), interpolation=cv2.INTER_AREA)
    shape = small.shape[:2]
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 150)
    edge_near = cv2.dilate(edges, np.ones((7, 7), np.uint8)) > 0
    scored = [(score_quad(q, edges, edge_near, shape), q) for q in _hough_quads(edges, shape)]
    scored = [(sc, q) for sc, q in scored if sc is not None]
    if not scored:
        return None, "fallback"
    return max(scored, key=lambda x: x[0])[1] / scale, "hough"


def _parse_mode(mode):
    """'v2' -> V2_MIN_ANGLE; 'v2@75' -> 75."""
    return float(mode.split("@", 1)[1]) if "@" in mode else V2_MIN_ANGLE


def find_receipt_v2(img, min_angle=V2_MIN_ANGLE):
    """Like find_receipt, with v2 detection. The quad is expanded without clipping (corners may lie outside
    the frame; the warp replicates the border), and only the bounding-box crop is clipped to the image."""
    quad, method = detect_quad_v2(img)
    if quad is None:
        return None, method
    plausible = plausible_quad(quad, min_angle, V2_SIDE_RATIO)
    quad = expand_quad(quad, MARGIN, img.shape, clip=not plausible)
    if plausible:
        return quad, method
    (x0, y0), (x1, y1) = quad.min(0), quad.max(0)
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32), method + "+crop"


def find_receipt(img, mode="ours"):
    """Full detection used by the pipeline: detect -> expand by MARGIN -> plausibility check.
    Returns (quad or None, method). method is the mask name ('paper'/'otsu'/'edges', or 'hough' in v2)
    for a perspective warp, '<mask>+crop' when the quad was implausible and replaced by its bounding box,
    or 'fallback'. mode 'ours' is v1 (D12); 'v2' or 'v2@<min angle>' is v2 (D27)."""
    if mode.startswith("v2"):
        return find_receipt_v2(img, _parse_mode(mode))
    quad, method = detect_quad(img)
    if quad is None:
        return None, method
    plausible = plausible_quad(quad)
    quad = expand_quad(quad, MARGIN, img.shape)
    if plausible:
        return quad, method
    (x0, y0), (x1, y1) = quad.min(0), quad.max(0)
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32), method + "+crop"


def rectify_image(img, mode="ours", oracle_quad=None):
    """mode 'ours' (v1) or 'v2[@angle]' detects the receipt; 'oracle' uses the labelled corners (if available).
    Returns (image, info) where info records the quad and whether we fell back."""
    if mode == "oracle":
        quad = order_corners(oracle_quad) if oracle_quad is not None else None
        method = "oracle" if quad is not None else "fallback"
    else:
        quad, method = find_receipt(img, mode)
    if quad is None:
        return img, {"fallback": True, "quad": None, "method": method}
    return warp(img, quad), {"fallback": False, "quad": quad.tolist(), "method": method}


# ------------------------------------------------------------------ scoring on SRD

def full_quad(img):
    h, w = img.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)


def quad_iou(a, b):
    pa, pb = Polygon(a), Polygon(b)
    if not pa.is_valid or not pb.is_valid:
        pa, pb = pa.buffer(0), pb.buffer(0)
    inter = pa.intersection(pb).area
    return inter / (pa.union(pb).area + 1e-9)


def corner_error(a, b, img):
    h, w = img.shape[:2]
    return float(np.linalg.norm(a - b, axis=1).mean() / np.hypot(w, h))


def _score_one(args):
    r, mode = args
    from data import load_image
    img = load_image(r["path"])
    gt = order_corners(r["corners"])
    raw = detect_quad_v2(img)[0] if mode.startswith("v2") else detect_quad(img)[0]
    raw_pred = raw if raw is not None else full_quad(img)
    quad, method = find_receipt(img, mode)
    pred = quad if quad is not None else full_quad(img)
    return {"id": r["id"], "detected": quad is not None, "method": method,
            "iou": quad_iou(pred, gt), "corner_err": corner_error(pred, gt, img),
            "raw_detected": raw is not None, "raw_iou": quad_iou(raw_pred, gt),
            "raw_corner_err": corner_error(raw_pred, gt, img),
            "iou_fullframe": quad_iou(full_quad(img), gt)}


def score_rectification(recs, mode="ours", workers=1):
    """Per image: detected?, IoU and normalized corner error vs the labelled corners, for the quad the
    pipeline actually uses (after check and margin) and for the raw detector output ('raw_' keys).
    When we fall back, the 'prediction' is the full image frame. mode: 'ours' (v1) or 'v2[@angle]'."""
    jobs = [(r, mode) for r in recs if r["corners"] is not None]
    if workers <= 1:
        return [_score_one(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_score_one, jobs, chunksize=2))


def summarize(rows):
    det = [r for r in rows if r["detected"]]
    return {
        "n": len(rows),
        "detection_rate": len(det) / len(rows),
        "iou_mean_all": float(np.mean([r["iou"] for r in rows])),
        "iou_mean_detected": float(np.mean([r["iou"] for r in det])) if det else float("nan"),
        "corner_err_mean_all": float(np.mean([r["corner_err"] for r in rows])),
        "corner_err_mean_detected": float(np.mean([r["corner_err"] for r in det])) if det else float("nan"),
        "good_rate_iou90": float(np.mean([r["iou"] >= 0.9 for r in rows])),
        "iou_mean_fullframe": float(np.mean([r["iou_fullframe"] for r in rows])),
        "raw_detection_rate": float(np.mean([r["raw_detected"] for r in rows])),
        "raw_iou_mean_all": float(np.mean([r["raw_iou"] for r in rows])),
        "raw_corner_err_mean_all": float(np.mean([r["raw_corner_err"] for r in rows])),
        "raw_good_rate_iou90": float(np.mean([r["raw_iou"] >= 0.9 for r in rows])),
        "implausible_cropped": int(sum(r["method"].endswith("+crop") for r in rows)),
    }


def draw_figure(r, row, path):
    """Original with labelled (green) and predicted (red) corners | our warp | oracle warp."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data import load_image
    img = load_image(r["path"])
    gt = order_corners(r["corners"])
    quad, method = find_receipt(img)
    raw, _ = detect_quad(img)
    ours = warp(img, quad) if quad is not None else img
    oracle = warp(img, gt)
    fig, ax = plt.subplots(1, 3, figsize=(12, 5.5))
    ax[0].imshow(img[..., ::-1])
    ax[0].plot(*np.vstack([gt, gt[:1]]).T, "g-o", lw=2, ms=5, label="labelled")
    if raw is not None:
        ax[0].plot(*np.vstack([raw, raw[:1]]).T, "r--o", lw=2, ms=5, label="detected" +
                   (" (implausible)" if method.endswith("+crop") else ""))
    if quad is not None:
        ax[0].plot(*np.vstack([quad, quad[:1]]).T, ":", color="orange", lw=2,
                   label="used: " + ("bounding-box crop" if method.endswith("+crop") else "warp") + " (+6% margin)")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[0].set_title(f"SRD {r['id']}: IoU {row['iou']:.2f}, corner err {row['corner_err']:.3f}"
                    + ("" if quad is not None else " (fallback)"), fontsize=9)
    ax[1].imshow(ours[..., ::-1]); ax[1].set_title(f"our rectification ({method})", fontsize=9)
    ax[2].imshow(oracle[..., ::-1]); ax[2].set_title("oracle (labelled corners)", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    from data import load_srd, srd_split
    recs = load_srd()
    rows = score_rectification(recs)
    val_ids = {r["id"] for r in srd_split(recs)[0]}
    summ = {"all": summarize(rows),
            "val": summarize([r for r in rows if r["id"] in val_ids]),
            "test": summarize([r for r in rows if r["id"] not in val_ids])}
    (RESULTS / "rectify_per_image.json").write_text(json.dumps(rows, indent=1))
    (RESULTS / "rectify_summary.json").write_text(json.dumps(summ, indent=1))
    print("SRD rectification (val = used to choose the method, test = reported):", json.dumps(summ, indent=1))
    print("fell back, no quadrilateral found:", [r["id"] for r in rows if r["method"] == "fallback"])
    print("implausible quad, cropped to its bounding box instead of warping:",
          [r["id"] for r in rows if r["method"].endswith("+crop")])
    by_id = {r["id"]: r for r in recs}
    # 6 figures: 2 best, 2 median, 2 worst by IoU (among images where the receipt is not the full frame)
    ranked = sorted([r for r in rows if r["iou_fullframe"] < 0.9], key=lambda r: r["iou"])
    picks = ranked[-2:] + ranked[len(ranked) // 2 - 1: len(ranked) // 2 + 1] + ranked[:2]
    out = FIGURES / "rectify"
    out.mkdir(parents=True, exist_ok=True)
    for tag, row in zip(["best1", "best2", "median1", "median2", "worst1", "worst2"], picks):
        draw_figure(by_id[row["id"]], row, out / f"srd_{tag}_{row['id']}.png")
    print("figures:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()

"""Image processing around the hand tracker: CLAHE before detection, shape snapping after a stroke,
and a compression report for the saved drawing. Used by air_canvas.py (keys h, t, j)."""
from datetime import datetime

import cv2
import numpy as np

_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def enhance(frame):
    """CLAHE (adaptive histogram equalization, Ch 3) on the lightness only, so colours are kept."""
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge([_CLAHE.apply(l), a, b]), cv2.COLOR_LAB2BGR)


# Snap thresholds. CIRCLE, TAIL, POLY_ERR, LINE_TAIL, AREA and POLY_VS_CIRCLE were set from recorded circle (14), line (11) and triangle (18)
# strokes (small sets, no hold-out). GAP, LINE, POLY are the original guesses; RECT_FILL, ELLIPSE*,
# AXIS_DEG, LOOP_MIN, TRIM_MIN are untuned guesses. tune_snap.py reports all of them from a --strokes log.
MIN_POINTS, MIN_LENGTH = 8, 60  # shorter strokes are a dot or a tiny scribble
GAP = 0.2      # closed if the end is within this fraction of the stroke length from the start
LINE = 0.06    # a line if no point is farther than this fraction of the chord from the straight chord
CIRCLE = 0.08  # a circle if the mean distance error from the fitted circle is under this fraction of its radius
POLY = 0.04    # polygon tolerance: approxPolyDP epsilon as a fraction of the stroke's perimeter
AREA = (0.75, 1.4)   # polygon accepted only if stroke area / polygon area is in this range
RECT_FILL = 0.87     # a closed stroke filling more than this of its minimum-area rectangle is a rectangle (circle = 0.785)
POLY_ERR = 0.07      # polygon sides must be straight: mean distance of the stroke from the polygon / sqrt(polygon area)
POLY_VS_CIRCLE = 0.65  # ... and the polygon must fit the stroke at least this much better (ratio) than the circle or ellipse does
ELLIPSE = 0.10       # ellipse accepted if the mean error from the fitted ellipse (in units of its radius) is under this
ELLIPSE_RATIO = 0.85  # ... and its short axis is under this fraction of the long one (otherwise it is a circle)
ELLIPSE_MIN = 0.25    # ... and over this (a thinner "ellipse" is a scribble back and forth)
AXIS_DEG = 5         # a line or rectangle within this many degrees of horizontal/vertical is made exactly so
TAIL = 0.4           # a loop may start in the first and end in the last this fraction of the stroke (the rest is a hook or tail)
LOOP_MIN = 0.5       # ... and must be at least this fraction of the stroke's length
LINE_TAIL = 0.2      # a line may have a hook or bow of up to this fraction of its length at each end; a longer bent part is a corner
SHORT_EDGE = 0.15    # a polygon edge shorter than this fraction of the perimeter is a hook or tail: its corner is dropped
ROBUST = 0.8         # shape errors are the mean over the best fraction of the points, so a hook or tail does not spoil a fit
TRIM_MIN = 0.1       # a hook/tail is only cut off if it is at least this fraction of the stroke


def find_loop(points):
    """Where a stroke closes on itself, ignoring a hook at the start or a tail/overshoot at the end: the pair (i, j),
    i in the first TAIL of the points and j in the last TAIL, that are closest together (relative to the loop's length)
    among loops of at least LOOP_MIN of the stroke. Only a real hook or tail is cut: the trim must remove at least
    TRIM_MIN of the stroke and bring the ends at least twice as close, otherwise the whole stroke is the loop (a stroke
    traced around a polygon starts at a corner, and cutting a few points would cut the corner off).
    Returns (i, j, gap) with gap = distance(i, j) / loop length, or None."""
    p = np.array(points, np.float32)
    n = len(p)
    if n < MIN_POINTS:
        return None
    cum = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    k = max(2, int(TAIL * n))
    best = None
    for i in range(k):
        for j in range(n - k, n):
            loop = cum[j] - cum[i]
            if loop < max(MIN_LENGTH, LOOP_MIN * cum[-1]):
                continue
            g = float(np.hypot(*(p[j] - p[i])) / loop)
            if best is None or g < best[2]:
                best = (i, j, g)
    full = (0, n - 1, float(np.hypot(*(p[-1] - p[0])) / cum[-1]))
    if best is None:
        return None
    trimmed = (cum[best[0]] + cum[-1] - cum[best[1]]) / cum[-1]
    return best if trimmed >= TRIM_MIN and best[2] < 0.5 * full[2] else full


def prune_polygon(poly, short=None):
    """Drop corners that sit on a very short edge (a hook or tail of the stroke, not a side of the shape), one at a
    time, always the corner whose removal changes the polygon's area least, until every edge is at least `short`
    (SHORT_EDGE) of the perimeter or only 3 corners are left."""
    short = SHORT_EDGE if short is None else short
    pts = poly.reshape(-1, 2).astype(np.float32)
    while len(pts) > 3 and short > 0:
        e = np.hypot(*(np.roll(pts, -1, axis=0) - pts).T)  # edge i runs from corner i to corner i+1
        i = int(np.argmin(e))
        if e[i] >= short * e.sum():
            break
        def cost(k):  # area of the triangle corner k makes with its neighbours
            u, v = pts[k] - pts[k - 1], pts[(k + 1) % len(pts)] - pts[k]
            return abs(float(u[0] * v[1] - u[1] * v[0])) / 2
        pts = np.delete(pts, min((i, (i + 1) % len(pts)), key=cost), axis=0)
    return pts.reshape(-1, 1, 2)


def _robust_mean(d):
    """Mean of the smallest ROBUST fraction of the distances d (a trimmed mean: the worst points, a hook or a tail, are ignored)."""
    d = np.sort(np.asarray(d, float))
    return float(np.mean(d[:max(1, int(ROBUST * len(d)))]))


def stroke_features(points):
    """The numbers snap_shape() decides from, or None for a dot / tiny scribble:
    length, gap (end-to-start / length), line (max chord distance / chord), circle_err (fit error / radius),
    rect_fill (stroke area / minimum-area rectangle), corners + convex + area_ratio + poly_err (polygon test),
    and the ellipse fit with its error and axis ratio."""
    p = np.array(points, np.float32)
    if len(p) < MIN_POINTS:
        return None
    length = float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
    if length < MIN_LENGTH:
        return None
    chord = float(np.hypot(*(p[-1] - p[0])))
    d, q = p[-1] - p[0], p - p[0]
    line = float(np.max(np.abs(d[0] * q[:, 1] - d[1] * q[:, 0])) / max(chord, 1e-6))  # px; divided by chord below
    # least-squares circle fit (x^2 + y^2 = 2ax + 2by + c); the enclosing circle would be pulled out by every wobble
    (cx, cy, c), *_ = np.linalg.lstsq(np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))], (p ** 2).sum(1), rcond=None)
    r = float(np.sqrt(max(c + cx * cx + cy * cy, 0)))
    err = _robust_mean(np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r)) / r if r > 0 else float("inf")
    cnt = p.reshape(-1, 1, 2)
    area = float(cv2.contourArea(cnt))
    poly = prune_polygon(cv2.approxPolyDP(cnt, POLY * cv2.arcLength(cnt, True), True))
    parea = float(cv2.contourArea(poly))
    perr = _robust_mean([abs(cv2.pointPolygonTest(poly, (float(x), float(y)), True)) for x, y in p]) / np.sqrt(max(parea, 1))
    box = cv2.minAreaRect(cnt)
    (ex, ey), (ew, eh), ea = cv2.fitEllipse(cnt)
    ratio = min(ew, eh) / max(ew, eh, 1e-6)
    t = np.radians(ea)  # error in units of the ellipse radius: mean |sqrt((u/a)^2 + (v/b)^2) - 1| in its own frame
    u = (p[:, 0] - ex) * np.cos(t) + (p[:, 1] - ey) * np.sin(t)
    v = -(p[:, 0] - ex) * np.sin(t) + (p[:, 1] - ey) * np.cos(t)
    eerr = _robust_mean(np.abs(np.sqrt((u / max(ew / 2, 1e-6)) ** 2 + (v / max(eh / 2, 1e-6)) ** 2) - 1))
    loop = find_loop(p)
    return {"p": p, "length": length, "chord": chord, "gap": chord / length, "line": line / max(chord, 1e-6),
            "loop": loop, "loop_gap": loop[2] if loop else float("inf"),
            "circle_err": err, "circle": ((float(cx), float(cy)), r), "corners": len(poly),
            "convex": bool(cv2.isContourConvex(poly)), "poly": poly,
            "area_ratio": area / max(parea, 1), "poly_err": perr,
            "rect": box, "rect_fill": area / max(box[1][0] * box[1][1], 1),
            "ellipse": ((float(ex), float(ey)), (float(ew), float(eh)), float(ea)), "ellipse_err": eerr,
            "ellipse_ratio": float(ratio)}


def _axis_snap(angle_deg):
    """0 if the angle is within AXIS_DEG of a multiple of 90, else the angle itself."""
    a = angle_deg % 90
    return 0.0 if min(a, 90 - a) < AXIS_DEG else angle_deg


def straight_core(p, tail=None):
    """The straightest stretch of the stroke that leaves at most `tail` (LINE_TAIL) of its length outside at each end:
    (deviation, i, j), with deviation = largest distance from that stretch's chord / the chord. Air-drawn lines bow and
    hook at the ends, so the whole stroke is rarely straight but its middle is. The limit on the length left outside
    separates a hook (short) from a second side of an "L" or "Λ" (long): those are not lines."""
    tail = LINE_TAIL if tail is None else tail
    n = len(p)
    cum = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    starts = [i for i in range(n) if cum[i] <= tail * cum[-1]][::max(1, n // 30)]
    ends = [j for j in range(n) if cum[-1] - cum[j] <= tail * cum[-1]][::max(1, n // 30)]
    best = (float("inf"), 0, n - 1)
    for i in starts:
        for j in ends:
            if j <= i:
                continue
            d, q = p[j] - p[i], p[i:j + 1] - p[i]
            c = float(np.hypot(*d))
            if c > 1e-6:
                dev = float(np.max(np.abs(d[0] * q[:, 1] - d[1] * q[:, 0]))) / (c * c)
                if dev < best[0]:
                    best = (dev, i, j)
    return best


def _line(a, b, basic=False):
    a, b = np.array(a, np.float32), np.array(b, np.float32)
    if not basic:
        ang = np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
        if _axis_snap(ang) == 0.0:  # nearly horizontal or vertical: make it exactly so
            if min(ang % 180, 180 - ang % 180) < AXIS_DEG:
                a[1] = b[1] = (a[1] + b[1]) / 2
            else:
                a[0] = b[0] = (a[0] + b[0]) / 2
    return ("line", tuple(a), tuple(b))


def snap_shape(points, basic=False):
    """Turn a finished stroke (list of (x, y)) into a clean shape, or None if it is not clearly one.
    Returns ("line", p0, p1) | ("circle", centre, radius) | ("ellipse", centre, (w, h), angle) | ("polygon", vertices).
    basic=True is the first, simpler rule set (3-4 corner polygons, circles, lines; nothing axis-aligned), kept so
    tune_snap.py can report the before/after snap rate."""
    f = stroke_features(points)
    if f is None:
        return None
    if not basic and not (f["gap"] > GAP and f["line"] < LINE):  # (an open, straight stroke is a line: handled below)
        if f["loop_gap"] <= GAP:  # it closes on itself: use only the loop, so a hook or tail does not count
            i, j, _ = f["loop"]
            f = stroke_features(f["p"][i:j + 1])
            if f is None:
                return None
        elif f["gap"] > GAP:  # open and not straight as a whole: a line if its middle is (hooks and bows at the ends ignored)
            dev, i, j = straight_core(f["p"])
            if dev >= LINE:
                return None
            d = f["p"][j] - f["p"][i]
            u = d / max(float(np.hypot(*d)), 1e-6)  # the stroke's own ends, projected onto the core's line
            t0, t1 = float(np.dot(f["p"][0] - f["p"][i], u)), float(np.dot(f["p"][-1] - f["p"][i], u))
            return _line(f["p"][i] + u * t0, f["p"][i] + u * t1)
    p = f["p"]
    if f["gap"] > GAP:  # open stroke: a line if it hugs the straight chord (Ch 11 boundary description)
        return _line(p[0], p[-1], basic) if f["line"] < LINE else None
    if not basic:
        if f["rect_fill"] > RECT_FILL:  # fills its rectangle: a rectangle, also when the corners are rounded
            (cx, cy), (w, h), ang = f["rect"]
            box = cv2.boxPoints(((cx, cy), (w, h), _axis_snap(ang)))
            return ("polygon", box)
        if 3 <= f["corners"] <= 8 and f["convex"] and AREA[0] < f["area_ratio"] < AREA[1] and f["poly_err"] < POLY_ERR                 and f["poly_err"] < POLY_VS_CIRCLE * min(f["circle_err"], f["ellipse_err"]):
            return ("polygon", f["poly"].reshape(-1, 2))  # straight sides, 3 to 8 corners
        if f["ellipse_err"] < ELLIPSE and ELLIPSE_MIN < f["ellipse_ratio"] < ELLIPSE_RATIO:
            return ("ellipse", *f["ellipse"])
    elif f["corners"] in (3, 4) and f["convex"] and AREA[0] < f["area_ratio"] < AREA[1]:
        return ("polygon", f["poly"].reshape(-1, 2))
    if f["circle_err"] < CIRCLE:
        return ("circle", *f["circle"])
    return None


def shape_to_json(shape):
    """A snap_shape() result as plain lists and floats, for the stroke log (None stays None)."""
    if shape is None:
        return None
    return [shape[0], *[np.asarray(v, float).tolist() for v in shape[1:]]]


def draw_shape(img, shape, value, width):
    """Draw a snap_shape() result on img with colour/value `value`."""
    kind = shape[0]
    rnd = lambda q: tuple(int(round(v)) for v in q)
    if kind == "line":
        cv2.line(img, rnd(shape[1]), rnd(shape[2]), value, width, cv2.LINE_AA)
    elif kind == "circle":
        cv2.circle(img, rnd(shape[1]), int(round(shape[2])), value, width, cv2.LINE_AA)
    elif kind == "ellipse":
        (w, h), angle = shape[2], shape[3]
        cv2.ellipse(img, (rnd(shape[1]), (w, h), angle), value, width, cv2.LINE_AA)
    else:
        cv2.polylines(img, [shape[1].astype(np.int32).reshape(-1, 1, 2)], True, value, width, cv2.LINE_AA)


def compression_report(canvas, ink, out_dir):
    """Save the drawing (on white) as PNG and JPEG at 90/50/10 into a new folder under out_dir.
    Prints and returns rows of (file, bytes, PSNR dB); PNG is lossless so its PSNR is None (Ch 8)."""
    flat = np.where(ink[..., None] > 0, canvas, 255).astype(np.uint8)
    folder = out_dir / f"compress_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, params in [("png", []), ("q90.jpg", [cv2.IMWRITE_JPEG_QUALITY, 90]),
                         ("q50.jpg", [cv2.IMWRITE_JPEG_QUALITY, 50]), ("q10.jpg", [cv2.IMWRITE_JPEG_QUALITY, 10])]:
        file = "drawing." + name if name == "png" else f"drawing_{name}"
        ok, buf = cv2.imencode("." + file.rsplit(".", 1)[1], flat, params)
        (folder / file).write_bytes(buf.tobytes())
        psnr = None if name == "png" else cv2.PSNR(flat, cv2.imdecode(buf, cv2.IMREAD_COLOR))
        rows.append((file, len(buf), psnr))
    print(f"Saved {folder}")
    for file, n, psnr in rows:
        print(f"  {file:<18}{n / 1024:8.1f} KB   " + ("lossless" if psnr is None else f"PSNR {psnr:.1f} dB"))
    return rows

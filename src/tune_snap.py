"""Report how well shape snapping does on strokes recorded with air_canvas.py --strokes <label>.

  python src/tune_snap.py                       # every results/strokes_*.json, with the thresholds now in dip_extras.py
  python src/tune_snap.py GAP=0.25 CIRCLE=0.15  # preview other thresholds without editing anything

Labels it understands: circle, line, triangle, rectangle, ellipse, pentagon, hexagon (anything else is shown but not
scored). Each shape is scored twice: with the first, basic rule set (before) and with the current rules (now). The
strokes are re-run through snap_shape(), so run it again after changing a threshold to get the new rate.
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

import dip_extras as dx

RESULTS = Path(__file__).resolve().parent.parent / "results"
WANT = {"circle": ("circle", "ellipse"), "line": ("line",), "triangle": ("triangle",), "rectangle": ("rectangle",),
        "ellipse": ("ellipse",), "pentagon": ("polygon-5",), "hexagon": ("polygon-6",)}  # label -> what snap_shape() may return
# (a hand-drawn "circle" is often oval, so a circle or an ellipse both count as right for the label "circle")


def kind(shape):
    """Name of a snap_shape() result: circle, line, triangle, rectangle, polygon-N or none."""
    if shape is None:
        return "none"
    if shape[0] == "polygon":  # a 4-corner polygon is called a rectangle
        n = len(shape[1])
        return {3: "triangle", 4: "rectangle"}.get(n, f"polygon-{n}")
    return shape[0]


def pct(values):
    if not values:
        return "-"
    v = np.percentile(values, [10, 50, 90])
    return f"{v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}"


def main():
    for arg in sys.argv[1:]:  # NAME=value overrides, e.g. GAP=0.25
        name, _, val = arg.partition("=")
        if not hasattr(dx, name):
            raise SystemExit(f"Unknown threshold {name}. Options: GAP LINE CIRCLE POLY RECT_FILL POLY_ERR POLY_VS_CIRCLE LINE_TAIL TAIL LOOP_MIN TRIM_MIN SHORT_EDGE ROBUST ELLIPSE ELLIPSE_RATIO ELLIPSE_MIN AXIS_DEG MIN_LENGTH MIN_POINTS")
        setattr(dx, name, float(val))
    by_label = collections.defaultdict(list)
    for f in sorted(glob.glob(str(RESULTS / "strokes_*.json"))):
        d = json.loads(Path(f).read_text())
        by_label[d["label"]] += [s["points"] for s in d["strokes"]]
    if not by_label:
        raise SystemExit("No results/strokes_*.json yet: record some with air_canvas.py --strokes circle (and line, triangle, rectangle)")
    print(f"thresholds: GAP={dx.GAP} LINE={dx.LINE} CIRCLE={dx.CIRCLE} POLY={dx.POLY} AREA={dx.AREA} RECT_FILL={dx.RECT_FILL} "
          f"POLY_ERR={dx.POLY_ERR} ELLIPSE={dx.ELLIPSE} ELLIPSE_RATIO={dx.ELLIPSE_RATIO} AXIS_DEG={dx.AXIS_DEG}\n")
    total = right = before = 0
    for label, strokes in sorted(by_label.items()):
        feats = [dx.stroke_features(p) for p in strokes]
        usable = [(p, f) for p, f in zip(strokes, feats) if f is not None]
        got = collections.Counter(kind(dx.snap_shape(p)) for p, _ in usable)
        old = collections.Counter(kind(dx.snap_shape(p, basic=True)) for p, _ in usable)
        print(f"== {label}: {len(strokes)} strokes ({len(strokes) - len(usable)} too short, ignored)")
        print("   snapped to:", ", ".join(f"{k} {v}" for k, v in got.most_common()) or "-")
        want = WANT.get(label)
        if want and usable:
            ok, ok0 = sum(got.get(k, 0) for k in want), sum(old.get(k, 0) for k in want)
            total += len(usable)
            right += ok
            before += ok0
            print(f"   correct snap rate: {ok}/{len(usable)} = {100 * ok / len(usable):.0f}%   (wrong shape: {sum(v for k, v in got.items() if k not in (*want, 'none'))}, not snapped: {got.get('none', 0)})")
            print(f"   before, basic rules: {ok0}/{len(usable)} = {100 * ok0 / len(usable):.0f}%   (snapped to: {', '.join(f'{k} {v}' for k, v in old.most_common())})")
        fs = [f for _, f in usable]
        print("   p10 / median / p90 of what the thresholds look at:")
        print(f"     gap (end to start / length; closed if < {dx.GAP}): {pct([f['gap'] for f in fs])}")
        print(f"     line (max distance from the chord / chord; line if < {dx.LINE}): {pct([f['line'] for f in fs])}")
        print(f"     circle error (fit error / radius; circle if < {dx.CIRCLE}): {pct([f['circle_err'] for f in fs])}")
        print(f"     polygon area ratio (accepted {dx.AREA[0]}-{dx.AREA[1]}): {pct([f['area_ratio'] for f in fs])}")
        print(f"     rectangle fill (stroke area / min rectangle; rectangle if > {dx.RECT_FILL}; a circle is 0.79): {pct([f['rect_fill'] for f in fs])}")
        print(f"     polygon straightness (mean distance / sqrt(area); polygon if < {dx.POLY_ERR}): {pct([f['poly_err'] for f in fs])}")
        print(f"     ellipse error (< {dx.ELLIPSE}) and axis ratio ({dx.ELLIPSE_MIN}-{dx.ELLIPSE_RATIO}): {pct([f['ellipse_err'] for f in fs])}  |  {pct([f['ellipse_ratio'] for f in fs])}")
        print("     polygon corners found:", dict(sorted(collections.Counter(f["corners"] for f in fs).items())))
        print()
    if total:
        print(f"overall: {right}/{total} correct = {100 * right / total:.0f}%   (before, basic rules: {before}/{total} = {100 * before / total:.0f}%)")


if __name__ == "__main__":
    main()

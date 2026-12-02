import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import cv2
import numpy as np
import dip_extras as dx

rng = np.random.default_rng(0)
jit = lambda pts: [(x + rng.normal(0, 1.2), y + rng.normal(0, 1.2)) for x, y in pts]

# CLAHE: a dim, low-contrast frame gets more contrast, colour hue stays
dim = np.clip(rng.normal(60, 6, (240, 320, 3)), 0, 255).astype(np.uint8)
cv2.rectangle(dim, (100, 80), (220, 160), (75, 70, 66), -1)
out = dx.enhance(dim)
assert out.shape == dim.shape and out.std() > 2 * dim.std()

# shape snapping
t = np.linspace(0, 2 * np.pi, 60)
circle = jit([(200 + 80 * np.cos(a), 200 + 80 * np.sin(a)) for a in t])
s = dx.snap_shape(circle)
assert s and s[0] == "circle" and abs(s[2] - 80) < 6 and abs(s[1][0] - 200) < 6, s

side = np.linspace(0, 1, 15)
sq = [(100 + 100 * u, 100) for u in side] + [(200, 100 + 100 * u) for u in side] + \
     [(200 - 100 * u, 200) for u in side] + [(100, 200 - 100 * u) for u in side]
s = dx.snap_shape(jit(sq))
assert s and s[0] == "polygon" and len(s[1]) == 4, s

wobbly = jit([(50 + 4 * i, 50 + 2 * i + 2 * np.sin(i)) for i in range(60)])
s = dx.snap_shape(wobbly)
assert s and s[0] == "line", s

scribble = [(100 + 60 * np.sin(i / 3) * (i / 10), 100 + 25 * i % 70) for i in range(60)]
assert dx.snap_shape(scribble) is None
assert dx.snap_shape([(0, 0), (1, 1)]) is None  # a dot

# draw_shape paints something for every kind
for shape in (("line", (10, 10), (90, 80)), ("circle", (50, 50), 30), ("polygon", np.array([[10, 10], [80, 10], [80, 60], [10, 60]]))):
    img = np.zeros((100, 100), np.uint8)
    dx.draw_shape(img, shape, 255, 3)
    assert img.sum() > 0, shape

# compression report: files written, lossy gets smaller and worse as quality drops
canvas = np.zeros((240, 320, 3), np.uint8)
ink = np.zeros((240, 320), np.uint8)
cv2.circle(canvas, (160, 120), 70, (255, 200, 120), 4)
cv2.circle(ink, (160, 120), 70, 255, 4)
tmp = Path(tempfile.mkdtemp())
rows = dx.compression_report(canvas, ink, tmp)
assert len(list(tmp.rglob("*"))) == 5  # folder + 4 files
sizes, psnr = [r[1] for r in rows[1:]], [r[2] for r in rows[1:]]
assert sizes == sorted(sizes, reverse=True) and psnr == sorted(psnr, reverse=True)
# ---- more shapes and cleaner results -----------------------------------------------------------
def regular(n, R=70, cx=200, cy=200, rot=0.0, per=12):
    v = [(cx + R * np.cos(rot + 2 * np.pi * k / n), cy + R * np.sin(rot + 2 * np.pi * k / n)) for k in range(n)]
    return [(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u) for a, b in zip(v, v[1:] + v[:1]) for u in np.linspace(0, 1, per, endpoint=False)]

def rounded_rect(w=160, h=100, r=25, per=8):
    arc = lambda cx, cy, a0: [(cx + r * np.cos(np.radians(a0 + 90 * u)), cy + r * np.sin(np.radians(a0 + 90 * u))) for u in np.linspace(0, 1, per)]
    seg = lambda a, b: [(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u) for u in np.linspace(0, 1, 2 * per)]
    return (seg((r, 0), (w - r, 0)) + arc(w - r, r, -90) + seg((w, r), (w, h - r)) + arc(w - r, h - r, 0) +
            seg((w - r, h), (r, h)) + arc(r, h - r, 90) + seg((0, h - r), (0, r)) + arc(r, r, 180))

def rotated(pts, deg, c=(200, 200)):
    t = np.radians(deg)
    return [(c[0] + (x - c[0]) * np.cos(t) - (y - c[1]) * np.sin(t), c[1] + (x - c[0]) * np.sin(t) + (y - c[1]) * np.cos(t)) for x, y in pts]

def kind(s): return None if s is None else s[0] if s[0] != "polygon" else f"polygon-{len(s[1])}"

# a clean circle must stay a circle at any size (it once came out as an 8-corner polygon)
for R in (30, 60, 80, 120, 160):
    for n in (40, 60, 100):
        c = jit([(250 + R * np.cos(a), 250 + R * np.sin(a)) for a in np.linspace(0, 2 * np.pi, n)])
        assert kind(dx.snap_shape(c)) == "circle", (R, n, kind(dx.snap_shape(c)))

# circles that do not close: a hook at the start and an overshoot/tail at the end must not stop the snap
def circle_with_ends(R=70, hook=True, tail_deg=25, n=60):
    arc = [(250 + R * np.cos(a), 250 + R * np.sin(a)) for a in np.linspace(0, 2 * np.pi, n)]
    pre = [(250 + (R - 25) * np.cos(0.5 - 0.3 * k), 250 + (R - 25) * np.sin(0.5 - 0.3 * k) + 6 * k) for k in range(8)][::-1] if hook else []
    post = [(250 + (R + 20) * np.cos(np.radians(a)), 250 + (R + 20) * np.sin(np.radians(a))) for a in np.linspace(0, tail_deg, 8)]
    return pre + arc + post
for hook in (True, False):
    for tail in (0, 25, 60):
        got = kind(dx.snap_shape(jit(circle_with_ends(hook=hook, tail_deg=tail))))
        assert got in ("circle", "ellipse"), (hook, tail, got)
# ... but a stroke that only covers part of a circle is not closed into one
half = jit([(250 + 70 * np.cos(a), 250 + 70 * np.sin(a)) for a in np.linspace(0, np.radians(200), 40)])
assert dx.snap_shape(half) is None
# ... and a hook does not turn a circle into a rectangle
assert kind(dx.snap_shape(jit(circle_with_ends(hook=True, tail_deg=0)))) in ("circle", "ellipse")

# lines that bow or hook at the ends still snap; a bent stroke (an "L" or a "Lambda") is not flattened into a line
def straight(n=40, length=300, bow=0.0):
    return [(100 + length * u, 100 + bow * length * np.sin(np.pi * u)) for u in np.linspace(0, 1, n)]
bowed = jit(straight(bow=0.0) + [(100 + 300 + 6 * k, 100 + 9 * k) for k in range(1, 5)])  # a short hook at the end (< 20%)
h = dx.snap_shape(bowed)
assert h and h[0] == "line", h
assert dx.snap_shape(jit(straight(bow=0.04))) is not None and dx.snap_shape(jit(straight(bow=0.04)))[0] == "line"
el = jit([(100 + 3 * i, 100) for i in range(40)] + [(220, 100 + 3 * i) for i in range(1, 40)])  # an L: two long sides
assert kind(dx.snap_shape(el)) != "line", kind(dx.snap_shape(el))
lam = jit([(100 + 2 * i, 220 - 3 * i) for i in range(40)] + [(180 + 2 * i, 100 + 3 * i) for i in range(1, 40)])  # a Lambda
assert kind(dx.snap_shape(lam)) != "line", kind(dx.snap_shape(lam))
# a triangle with wavy sides (as drawn in the air) is still a triangle
def wavy_triangle():
    v = [(200, 100), (320, 300), (80, 300)]
    pts = []
    for a, b in zip(v, v[1:] + v[:1]):
        for u in np.linspace(0, 1, 25, endpoint=False):
            w = 5 * np.sin(6 * u)
            pts.append((a[0] + (b[0] - a[0]) * u + w, a[1] + (b[1] - a[1]) * u + w))
    return pts
assert kind(dx.snap_shape(jit(wavy_triangle()))) == "polygon-3", kind(dx.snap_shape(jit(wavy_triangle())))
# an oval with an imperfect (0.18) fit still snaps: hand-drawn circles are rough
rough = [(250 + 80 * np.cos(a) * (1 + 0.15 * np.sin(3 * a)), 250 + 80 * np.sin(a) * (1 + 0.15 * np.sin(3 * a))) for a in np.linspace(0, 2 * np.pi, 70)]
assert kind(dx.snap_shape(jit(rough))) in ("circle", "ellipse"), kind(dx.snap_shape(jit(rough)))

# ellipse (3:2 axes, tilted 20 degrees), a stroke that is clearly longer than wide
ell = jit([(200 + 90 * np.cos(a) * np.cos(np.radians(20)) - 55 * np.sin(a) * np.sin(np.radians(20)),
            200 + 90 * np.cos(a) * np.sin(np.radians(20)) + 55 * np.sin(a) * np.cos(np.radians(20))) for a in np.linspace(0, 2 * np.pi, 70)])
s = dx.snap_shape(ell)
assert s and s[0] == "ellipse" and abs(max(s[2]) - 180) < 14 and abs(min(s[2]) - 110) < 14, s
assert kind(dx.snap_shape(ell, basic=True)) != "ellipse"  # the first rule set had no ellipse
big = np.zeros((400, 400), np.uint8); dx.draw_shape(big, s, 255, 2); assert big.sum() > 0

# polygons with 5 and 6 corners are not mistaken for circles
quiet = np.random.default_rng(7)  # its own generator, so the result does not depend on how many tests ran before
qjit = lambda pts: [(x + quiet.normal(0, 0.6), y + quiet.normal(0, 0.6)) for x, y in pts]
for n in (5, 6):  # a regular hexagon is only ~4% off a circle, so this is the hardest polygon: keep its noise small
    got = kind(dx.snap_shape(qjit(regular(n))))
    assert got == f"polygon-{n}", (n, got)
assert kind(dx.snap_shape(qjit(regular(6)), basic=True)) != "polygon-6"
assert kind(dx.snap_shape(jit(regular(3)))) == "polygon-3"  # the triangle still works

# a rounded-corner rectangle is a rectangle, not a circle (and not an 8-corner polygon)
rr = jit(rounded_rect())
got = dx.snap_shape(rr)
assert kind(got) == "polygon-4", kind(got)

# rectangles drawn a few degrees off become exactly axis-aligned; a clearly tilted one keeps its tilt
sq = jit(sq)
box = dx.snap_shape(rotated(sq, 3))[1]
assert np.ptp(np.unique(np.round(box[:, 0] / 2))) < 400 and len(set(np.round(box[:, 0]).astype(int))) == 2 and len(set(np.round(box[:, 1]).astype(int))) == 2, box
tilt = dx.snap_shape(rotated(sq, 30))[1]
assert len(set(np.round(tilt[:, 0]).astype(int))) > 2  # not axis-aligned

# lines within 5 degrees of horizontal / vertical become exactly so; others stay at their angle
line_at = lambda deg: jit([(100 + 3 * i * np.cos(np.radians(deg)), 100 + 3 * i * np.sin(np.radians(deg))) for i in range(60)])
h = dx.snap_shape(line_at(3));  assert h[0] == "line" and h[1][1] == h[2][1]
v = dx.snap_shape(line_at(88)); assert v[0] == "line" and v[1][0] == v[2][0]
d = dx.snap_shape(line_at(30)); assert d[0] == "line" and abs(d[1][1] - d[2][1]) > 20 and abs(d[1][0] - d[2][0]) > 20
hb = dx.snap_shape(line_at(3), basic=True); assert hb[1][1] != hb[2][1]  # basic leaves it slanted

print("ALL PASS")

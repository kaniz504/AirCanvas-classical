"""The running app: with t (shape snap) on, a wobbly circle drawn in the air becomes a clean circle;
with it off the wobble stays. Also h (CLAHE) reaches the detector and j writes the compression files."""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import cv2
import air_canvas
air_canvas.GESTURE = "point"

rng = np.random.default_rng(3)
WOBBLE = rng.normal(0, 6, (200, 2))  # fixed hand shake
seen = {"enh": 0}
class FakeFinder:
    def close(self): pass
def fake_detect(_, frame, ts):
    m = (frame[:, :, 1] > 200) & (frame[:, :, 0] < 50)
    if not m.any(): return None
    ys, xs = np.nonzero(m); x, y = float(xs.mean()), float(ys.mean())
    lm = [(x, y + 100)] * 21
    lm[8], lm[6] = (x, y), (x, y + 40)
    for tip, mid in [(12, 10), (16, 14), (20, 18)]:
        lm[tip], lm[mid] = (x, y + 95), (x, y + 60)
    return lm
air_canvas.make_hand_finder = lambda: FakeFinder()
air_canvas.detect = fake_detect
real_enhance = air_canvas.dx.enhance
def spy_enhance(f): seen["enh"] += 1; return real_enhance(f)
air_canvas.dx.enhance = spy_enhance

def circle_pos(i):
    a = 2 * np.pi * i / 48
    return int(160 + 55 * np.cos(a) + WOBBLE[i, 0]), int(170 + 55 * np.sin(a) + WOBBLE[i, 1])

def run(keys, nframes=70, argv=()):
    st, tmp = {"i": 0}, Path(tempfile.mkdtemp())
    air_canvas.RESULTS_DIR = tmp
    sys.argv = ["air_canvas.py", *argv]
    class Cap:
        i = 0
        def isOpened(self): return True
        def read(self):
            if self.i >= nframes: return False, None
            f = np.zeros((240, 320, 3), np.uint8)
            if 2 <= self.i < 52:  # no hand for 2 frames (time to press t), a circle for 50 frames, then the hand leaves
                cv2.circle(f, circle_pos(self.i - 2), 6, (0, 255, 0), -1)
            st["i"] = self.i; self.i += 1
            return True, f
        def set(self, *a): return True
        def release(self): pass
    cv2.VideoCapture = lambda i: Cap()
    for n in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows"): setattr(cv2, n, lambda *a, **k: None)
    cv2.waitKey = lambda _: ord(keys[st["i"]]) if st["i"] in keys else 255
    real = air_canvas.composite
    def comp(f, c, m): st["ink"] = m; return real(f, c, m)
    air_canvas.composite = comp
    try: air_canvas.main()
    finally: air_canvas.composite = real
    return st, tmp

def ring_spread(ink):
    """Std-dev of the ink pixels' distance from their centroid: ~0 for a clean circle, larger for a wobbly one."""
    ys, xs = np.nonzero(ink)
    d = np.hypot(xs - xs.mean(), ys - ys.mean())
    return d.std(), len(xs)

def ck(n, c): print(("PASS " if c else "FAIL ") + n); assert c

st, _ = run({69: "q"})
raw, n_raw = ring_spread(st["ink"])
st, _ = run({0: "t", 69: "q"})
snapped, n_snap = ring_spread(st["ink"])
print(f"spread: wobbly {raw:.2f} px, snapped {snapped:.2f} px; ink pixels {n_raw} vs {n_snap}")
ck("snap off: the wobbly stroke is left as drawn", n_raw > 100 and raw > 3)
ck("snap on: the stroke becomes a clean circle (much smaller spread)", n_snap > 100 and snapped < 0.5 * raw and snapped < 3)

seen["enh"] = 0
run({69: "q"})
ck("CLAHE off by default: detector gets the raw frame", seen["enh"] == 0)
run({0: "h", 69: "q"})
ck("h turns CLAHE on: detector gets the enhanced frame", seen["enh"] > 40)

st, tmp = run({60: "j", 69: "q"})
ck("j writes the PNG + 3 JPEGs", len(list(tmp.rglob("drawing*"))) == 4)
# --strokes <label>: the finished stroke and what snap_shape made of it are logged; snap stays off, so the picture is untouched
st, tmp = run({69: "q"}, argv=("--strokes", "circle"))
logs = list(tmp.glob("strokes_circle_*.json"))
ck("--strokes circle writes results/strokes_circle_<time>.json", len(logs) == 1)
d = json.loads(logs[0].read_text())
ck("... with the label, one stroke of many points, and the shape it snapped to",
   d["label"] == "circle" and len(d["strokes"]) == 1 and len(d["strokes"][0]["points"]) > 30 and d["strokes"][0]["shape"][0] == "circle")
ck("... and logging alone does not change the drawing (snap is off)", abs(ring_spread(st["ink"])[0] - raw) < 1e-6)
st, tmp = run({69: "q"})
ck("without --strokes nothing is logged", not list(tmp.glob("strokes_*.json")))
print("ALL PASS")

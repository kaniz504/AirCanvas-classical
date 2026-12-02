import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import cv2
import air_canvas as ac
ac.GESTURE = "pinch"  # the pinch gesture is optional (--pinch), so select it here

def ck(n, c): print(("PASS " if c else "FAIL ") + n); assert c

def hand(gap, palm=100.0, others=130.0):
    """wrist at the origin, middle knuckle `palm` away, index tip at (x, y), thumb tip `gap` px from it."""
    lm = [(0.0, 0.0)] * 21
    lm[9] = (0.0, -palm)
    lm[8] = (50.0, -150.0)
    lm[4] = (50.0 - gap, -150.0)
    for tip, mid in [(12, 10), (16, 14), (20, 18)]:  # middle, ring, pinky: knuckle 90 out, tip `others` out
        lm[mid], lm[tip] = (0.0, -90.0), (0.0, -others)
    return lm

ck("touching tips: small ratio", ac.pinch_ratio(hand(10)) < ac.PINCH_ON)
ck("open hand: large ratio", ac.pinch_ratio(hand(90)) > ac.PINCH_OFF)
ck("ratio does not depend on hand size", abs(ac.pinch_ratio(hand(20, 100)) - ac.pinch_ratio(hand(40, 200))) < 1e-9)
ck("hysteresis band exists", ac.PINCH_ON < ac.PINCH_OFF)
ck("OK sign: other fingers out", ac.others_out(hand(10)) >= ac.PINCH_OTHERS)
ck("fist / curled fingers: not out", ac.others_out(hand(10, others=60)) < ac.PINCH_OTHERS)

# in the app: OK-sign pinch frames 0-19 and 40-59 draw; open frames 20-29 and a curled fist with thumb touching the
# index (frames 30-39, like a relaxed hand) do not; the hand moves right the whole time
GAPS = lambda i: 90 if 20 <= i < 30 else 8
OTHERS = lambda i: 60 if 30 <= i < 40 else 130
class Finder:
    def close(self): pass
def fake_detect(_, frame, ts):
    i = ts // 33 - 1
    x, y = 40.0 + 4 * i, 150.0
    lm = [(x, y + 100)] * 21
    lm[9] = (x, y + 60)
    lm[8] = (x, y)
    lm[4] = (x - GAPS(i), y)
    for tip, mid in [(12, 10), (16, 14), (20, 18)]:
        lm[mid], lm[tip] = (x, y + 10), (x, y + 100 - OTHERS(i))  # wrist is 100 below the index tip: knuckle 90 out, tip 130 or 60 out
    return lm
ac.make_hand_finder = lambda: Finder()
ac.detect = fake_detect
lines, st = [], {"i": 0}
real_line = cv2.line
class Cap:
    i = 0
    def isOpened(self): return True
    def read(self):
        if self.i >= 70: return False, None
        st["i"] = self.i; self.i += 1
        return True, np.zeros((240, 320, 3), np.uint8)
    def set(self, *a): return True
    def release(self): pass
cv2.VideoCapture = lambda i: Cap()
for n in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows"): setattr(cv2, n, lambda *a, **k: None)
cv2.waitKey = lambda _: 255
def spy(img, p1, p2, color, th=1, *a, **k):
    lines.append((st["i"], p1, p2)); return real_line(img, p1, p2, color, th, *a, **k)
cv2.line = spy
ac.RESULTS_DIR = Path(tempfile.mkdtemp())
sys.argv = ["air_canvas.py"]
ac.main()
cv2.line = real_line
ck("pinch draws", len([l for l in lines if l[0] < 20]) > 8 and len([l for l in lines if l[0] >= 42]) > 8)
ck("open hand draws nothing", not [l for l in lines if 21 <= l[0] < 30])
ck("curled fist with thumb touching the index draws nothing", not [l for l in lines if 31 <= l[0] < 40])
ck("pen follows the pinch point (midpoint of thumb and index), not the index tip",
   all(abs(l[2][0] - (40 + 4 * l[0] - 4)) < 25 for l in lines if l[0] < 20))
print("ALL PASS")

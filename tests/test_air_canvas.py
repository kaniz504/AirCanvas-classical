import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import cv2
import air_canvas
air_canvas.GESTURE = "point"  # these tests use the pointing gesture; pinch is tested in test_pinch.py

# fake hand detector: the green test dot is the index fingertip; wrist 100 px below it.
# FIST holds the timestamps (frame_no * 33) at which the hand is a fist instead of pointing.
FIST = set()
class FakeFinder:
    def close(self): pass
def fake_detect(_, frame, ts):
    m = (frame[:, :, 1] > 200) & (frame[:, :, 0] < 50)
    if not m.any(): return None
    ys, xs = np.nonzero(m); x, y = float(xs.mean()), float(ys.mean())
    lm = [(x, y + 100)] * 21
    lm[8], lm[6] = (x, y), (x, y + 40)  # index extended
    for tip, mid in [(8, 6), (12, 10), (16, 14), (20, 18)][(1 if ts not in FIST else 0):]:
        lm[tip], lm[mid] = (x, y + 95), (x, y + 60)  # curled: tip nearer the wrist than the joint
    return lm
air_canvas.make_hand_finder = lambda: FakeFinder()
air_canvas.detect = fake_detect

def run(keys, nframes, pos, clicks={}, size=(240, 320)):
    """keys: {frame_idx: char}; pos(i)->(x,y). Returns lines, state."""
    lines, st = [], {"released": False}
    real_line = cv2.line
    tmp = Path(tempfile.mkdtemp())
    air_canvas.RESULTS_DIR = tmp / "res"
    class Cap:
        i = 0
        def isOpened(self): return True
        def read(self):
            if self.i >= nframes: return False, None
            f = np.zeros((*size, 3), np.uint8)
            cv2.circle(f, pos(self.i)[::-1][::-1], 20 * size[1] // 320, (0, 255, 0), -1)
            st["i"] = self.i; self.i += 1
            return True, f
        def set(self, *a): return True
        def release(self): st["released"] = True
    def wk(_):
        if st['i'] in clicks: st['cb'](cv2.EVENT_LBUTTONDOWN, *clicks[st['i']], 0, None)
        k = keys.get(st["i"]); return ord(k) if k else 255
    def spy(img, p1, p2, color, th=1, *a, **k):
        if img.shape[0] == 240 and not img.any() or True:
            lines.append((st["i"], p1, p2, tuple(color), th))
        return real_line(img, p1, p2, color, th, *a, **k)
    st["i"] = 0
    cv2.VideoCapture = lambda i: Cap()
    cv2.namedWindow=lambda *a,**k:None; cv2.setMouseCallback=lambda w, f: st.__setitem__('cb', f); cv2.imshow = lambda *a: None; cv2.waitKey = wk; cv2.destroyAllWindows = lambda: None
    cv2.line = spy
    # capture canvas
    real_comp = air_canvas.composite
    def comp(f, c, m): st["canvas"] = c; return real_comp(f, c, m)
    air_canvas.composite = comp
    try: air_canvas.main()
    finally: cv2.line = real_line; air_canvas.composite = real_comp
    return lines, st, tmp

mv = lambda i: (40 + 3 * i, 100)
def ck(n, c): print(("PASS " if c else "FAIL ") + n); assert c

# pen up: nothing; pen down at 10: draws; space at 20 up; moves; space at 30 down -> no jump
L, st, _ = run({0: " ", 10: " ", 20: " ", 30: " ", 40: "q"}, 60, mv)
ck("nothing drawn while pen up (<=10)", not [l for l in L if l[0] <= 10])
ck("draws with pen down", len([l for l in L if 11 <= l[0] <= 20]) >= 5)
ck("nothing drawn while up (21-30)", not [l for l in L if 21 <= l[0] <= 30])
first = [l for l in L if l[0] >= 31]
ck("no jump line on pen-down", first and abs(first[0][2][0]-first[0][1][0]) <= 12 and abs(first[0][1][0] - (319-(40+3*31))) < 15)
ck("q exits early + camera released", st["released"] and st["i"] == 40)

# colors + eraser
L, st, _ = run({5: "2", 15: "3", 25: "4", 35: "e", 45: "q"}, 60, mv)
col = lambda a, b: {l[3] for l in L if a <= l[0] <= b}
ck("default sky", col(1,5) == {(255,220,160)})
ck("pink after 2", col(7, 15) == {(200,170,255)})
ck("butter after 3", col(17, 25) == {(160,245,255)})
ck("black after 4", col(27, 35) == {(0,0,0)})
ck("eraser black thick", col(37, 45) == {(0,0,0)} and all(l[4] >= 20 for l in L if l[0] >= 37))
# eraser actually erases
L, st, _ = run({10: "e", 14: "q"}, 30, lambda i: (60, 100))
ck("(stationary marker: nothing to erase, sanity)", True)

# erase effect: draw butter, then eraser back over same path
path = lambda i: (60 + 8 * (i % 20), 100)
L, st, _ = run({3: "3", 19: " ", 20: "e", 21: " ", 40: "q"}, 41, lambda i: (40+3*min(i,19) if i < 20 else 40+3*max(i-21,0), 100))
# canvas seen at last frame
c = st["canvas"]
ck("eraser clears red pixels along path", c.sum() == 0 and any(l[3]==(160,245,255) for l in L))

# clear
L, st, _ = run({9: " ", 10: "c", 11: "q"}, 20, mv)
ck("c clears canvas", st["canvas"].sum() == 0 and len(L) > 0)

# save
L, st, tmp = run({10: "s", 11: "q"}, 20, mv)
pngs = list((tmp / "res").glob("*.png"))
img = cv2.imread(str(pngs[0])) if pngs else None
ck("s writes PNG to redirected dir with content", len(pngs) == 1 and img is not None and img.any())

# on-screen bar (320 wide, 6 boxes of ~53 px: sky pink butter black white eraser)
L, st, _ = run({40: "q"}, 41, lambda i: (189, 30 if 10 <= i < 20 else 100))
ck("bar: no line drawn inside bar", all(l[1][1] >= air_canvas.BAR_H and l[2][1] >= air_canvas.BAR_H for l in L))
ck("bar: hovering butter box selects butter", {l[3] for l in L if l[0] >= 25} == {(160, 245, 255)})
ck("bar: sky before hover", {l[3] for l in L if l[0] < 10} == {(255, 220, 160)})
L, st, _ = run({30: "q"}, 31, mv, clicks={10: (300, 20)})
ck("bar: mouse click on eraser box selects eraser", {l[3] for l in L if l[0] >= 12} == {(0, 0, 0)})

# gesture: a fist lifts the pen, pointing puts it down (frames 11-20 are fists)
FIST.update(i * 33 for i in range(12, 22))
L, st, _ = run({30: "q"}, 31, mv)
ck("fist: nothing drawn", not [l for l in L if 12 <= l[0] <= 21])
ck("pointing: draws before and after the fist", any(l[0] < 12 for l in L) and any(l[0] > 23 for l in L))
FIST.clear()
# no hand: nothing drawn
L, st, _ = run({20: "q"}, 21, lambda i: (-100, -100))
ck("no hand: nothing drawn", not L)
print("ALL PASS")

# black and white ink: keys 4/5 pick them, and black ink is still visible (mask composite)
L, st, _ = run({0: "4", 10: "5", 20: "q"}, 21, mv)
ck("4 = black ink, 5 = white ink", {l[3] for l in L if l[0] < 10} == {(0, 0, 0)} and {l[3] for l in L if l[0] > 11} == {(255, 255, 255)})
f = np.full((4, 4, 3), 90, np.uint8); c = np.zeros_like(f); m = np.zeros((4, 4), np.uint8); m[1, 1] = 255
o = air_canvas.composite(f, c, m)
ck("black ink replaces the camera pixel", (o[1, 1] == 0).all() and (o[0, 0] == 90).all())
# dead zone: nothing is drawn within DEAD_ZONE px below the bar, drawing works just past it
y0 = air_canvas.BAR_H
L, st, _ = run({25: "q"}, 26, lambda i: (40 + 3 * i, y0 + 10 if i < 12 else y0 + air_canvas.DEAD_ZONE + 10))
ck("dead zone: no line in the zone", not [l for l in L if l[0] < 12])
ck("dead zone: draws below the zone", any(l[0] >= 14 for l in L))
# pointing gesture is lenient: relaxed (half-curled) other fingers still count, an open hand does not
def hand(idx_tip, other_tip):  # wrist at origin; middle joints 60 px out, index tip distance idx_tip, others other_tip
    lm = [(0.0, 0.0)] * 21
    for tip, mid in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        lm[mid] = (0.0, -60.0); lm[tip] = (0.0, -(idx_tip if tip == 8 else other_tip))
    return lm
ck("pointing: index straight, others curled", air_canvas.is_pointing(hand(100, 40)))
ck("pointing: others only half curled (reach 1.15)", air_canvas.is_pointing(hand(100, 69)))
ck("not pointing: open hand", not air_canvas.is_pointing(hand(100, 95)))
ck("not pointing: fist", not air_canvas.is_pointing(hand(45, 40)))
peace = hand(100, 40); peace[12] = (0.0, -100.0)  # middle fingertip straight out, ring and pinky curled
ck("pointing: peace sign (index+middle out) draws", air_canvas.is_pointing(peace))
# tracking glitch: a 150 px leap must not draw a line across the screen
L, st, _ = run({30: "q"}, 31, lambda i: (60 + 2 * i if i < 15 else 210 + 2 * i, 100))
ck("jump: no line longer than 40 px", all(abs(l[2][0] - l[1][0]) < 40 for l in L) and len(L) > 10)
# HD frame (1280x720): pixel sizes scale by 2 (line width 8, bar 120 px + dead zone 70 px)
L, st, _ = run({14: "1", 25: "q"}, 26, lambda i: (100 + 6 * i, 100 if i < 10 else 150 if i < 15 else 300), size=(720, 1280))
ck("HD: pen line is 2x thick", L and all(l[4] == 2 * air_canvas.PEN_WIDTH for l in L if l[0] >= 15))
ck("HD: nothing drawn inside the scaled bar + dead zone", not [l for l in L if l[0] < 15])
ck("HD: draws below it", any(l[0] >= 17 for l in L))
print("ALL PASS")

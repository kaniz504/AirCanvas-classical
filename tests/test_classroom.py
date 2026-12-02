import sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import cv2
import classroom as cl
import air_canvas as ac

def ck(n, c): print(("PASS " if c else "FAIL ") + n); assert c

# ---- reach box and mapping
for fw, fh, sw, sh in [(640, 480, 1280, 800), (640, 480, 1920, 1080), (640, 100, 1280, 800)]:
    b = cl.reach_box(fw, fh, sw, sh)
    ck(f"reach box {sw}x{sh} on {fw}x{fh}: screen aspect, inside the frame",
       abs((b[2] - b[0]) / (b[3] - b[1]) - sw / sh) < 1e-6 and b[0] >= 0 and b[1] >= 0 and b[2] <= fw and b[3] <= fh)
b = cl.reach_box(640, 480, 320, 200)
ck("reach box is centred horizontally", abs((b[0] + b[2]) / 2 - 320) < 1e-6)
ck("box corners map to the screen corners", cl.to_screen((b[0], b[1]), b, 320, 200) == (0, 0)
   and cl.to_screen((b[2], b[3]), b, 320, 200) == (319, 199))
ck("box centre maps to the screen centre", np.allclose(cl.to_screen(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), b, 320, 200), (159.5, 99.5)))
ck("outside the box sticks to the edge", cl.to_screen((-50, 9999), b, 320, 200) == (0, 199))

# ---- strokes: undo, clear, render
s = cl.Strokes()
for p in [(10, 10), (60, 10), (60, 50)]: s.add(p)
s.end()
for p in [(10, 80), (90, 80)]: s.add(p)
s.end()
img = s.render(100, 100, cl.INK, 4)
ck("render: core pixel is solid ink, premultiplied", img[10, 30, 3] == 255 and img[10, 30, 2] == 255 and img[10, 30, 0] == 40)
ck("render: halo is translucent around the core", 0 < img[16, 30, 3] < 255)
ck("render: empty corner stays transparent", img[95, 95, 3] == 0)
s.undo()
img = s.render(100, 100, cl.INK, 4)
ck("undo removes only the last stroke", img[10, 30, 3] == 255 and img[80, 50, 3] == 0 and len(s.items) == 1)
s.undo(); s.undo()
ck("undo on empty is harmless", s.items == [] and s.render(50, 50, cl.INK, 4)[..., 3].max() == 0)
s.add((5, 5)); s.add((20, 20)); s.clear()
ck("clear removes everything", s.items == [] and not s.active)
s.add((30, 30)); s.end()
ck("a single tap leaves a dot", s.render(100, 100, cl.INK, 6)[30, 30, 3] == 255)

# ---- open hand check
def fingers(*reaches):  # wrist at the origin, middle joints 60 px out, tip distance = reach * 60
    lm = [(0.0, 0.0)] * 21
    for (tip, mid), r in zip([(8, 6), (12, 10), (16, 14), (20, 18)], reaches): lm[mid], lm[tip] = (0.0, -60.0), (0.0, -60.0 * r)
    return lm
ck("open hand: relaxed fingers (reach 1.12) count", cl.is_open_palm(fingers(1.12, 1.12, 1.12, 1.12)))
ck("open hand: one curled finger does not count", not cl.is_open_palm(fingers(1.4, 1.4, 0.8, 1.4)))
ck("open hand: a fist does not count", not cl.is_open_palm(fingers(0.7, 0.7, 0.7, 0.7)))

# ---- swipe: hold an open hand still first, then sweep
def hold(sw, t0, u, n=14):  # 14 frames x 0.05 s = 0.7 s of holding still
    for i in range(n): r = sw.update(t0 + 0.05 * i, u, True); assert r is None
    return t0 + 0.05 * n
def sweep_to(sw, t0, u0, du, n=6):
    return [sw.update(t0 + 0.05 * i, u0 + du * i, True) for i in range(n)]
sw = cl.Swipe()
ck("swipe: not ready before holding still", not sw.ready(0.1))
t = hold(sw, 0, 0.9)
ck("swipe: ready after holding an open hand still", sw.ready(t))
r = sweep_to(sw, t, 0.9, -0.15)
ck("swipe: hold, then far and fast to the left = next, once", r.count("next") == 1 and r.count(None) == 5)
ck("swipe: ready is used up by the swipe", not sw.ready(t + 0.3))
sw = cl.Swipe()
ck("swipe: a sweep WITHOUT holding first does nothing (a hand moving to the mouse)", sweep_to(sw, 0, 0.9, -0.15) == [None] * 6)
sw = cl.Swipe(); t = hold(sw, 0, 0.9)
ck("swipe: a medium sweep (0.5 box widths) counts", sweep_to(sw, t, 0.9, -0.1).count("next") == 1)
sw = cl.Swipe(); t = hold(sw, 0, 0.9)
ck("swipe: a short sweep like the one that was missed (0.36 box widths) now counts", sweep_to(sw, t, 0.9, -0.09, n=5).count("next") == 1)
sw = cl.Swipe(); t = hold(sw, 0, 0.9)
ck("swipe: a 0.2 box-width movement is still not a swipe", sweep_to(sw, t, 0.9, -0.05, n=5) == [None] * 5)
sw = cl.Swipe(); t = hold(sw, 0, 0.1)
ck("swipe: hold, then far and fast to the right = prev", sweep_to(sw, t, 0.1, 0.15).count("prev") == 1)
sw = cl.Swipe(); t = hold(sw, 0, 0.9)
for i in range(12): sw.update(t + 0.05 * i, 0.9, False)   # hand closed or gone for 0.6 s: longer than the grace period
ck("swipe: a hand closed for longer than the grace period cancels ready", sweep_to(sw, t + 0.7, 0.9, -0.15) == [None] * 6)
# real swipes: blur and a turning palm make the hand drop out or read as not open for a few frames mid-sweep
sw = cl.Swipe(); t = hold(sw, 0, 0.9)
r = [sw.update(t + 0.05 * i, 0.9 - 0.15 * i, i not in (2, 3)) for i in range(7)]
ck("swipe: still counts when the hand reads as not open for 2 frames mid-swipe", r.count("next") == 1)
sw = cl.Swipe(); t = hold(sw, 0, 0.9)
r = [sw.update(t + 0.05 * i, None if 1 <= i <= 4 else 0.9 - 0.15 * i, 1 > i or i > 4) for i in range(8)]
ck("swipe: still counts when the hand is lost mid-swipe and reappears at the far side", r.count("next") == 1)
sw = cl.Swipe(); t = hold(sw, 0, 0.9)
drift = [sw.update(t + 0.05 * i, 0.9 - 0.014 * i, True) for i in range(50)]  # moves on steadily for 2.5 s: not still, not a swipe
ck("swipe: steady movement after the hold sends nothing", drift == [None] * 50)
ck("swipe: ready has expired by then, so a late sweep does nothing", sweep_to(sw, t + 2.5, 0.2, -0.15) == [None] * 6)
sw = cl.Swipe(); t = hold(sw, 0, 0.9); sweep_to(sw, t, 0.9, -0.15); t2 = hold(sw, t + 0.3, 0.9, n=10)  # hold again at once
ck("swipe: cooldown blocks a second swipe right after the first", sweep_to(sw, t2, 0.9, -0.15) == [None] * 6)
t3 = hold(sw, t2 + 3, 0.9)
ck("swipe: works again after the cooldown", sweep_to(sw, t3, 0.9, -0.15).count("next") == 1)
sw = cl.Swipe(); t = hold(sw, 0, 0.9)
ck("swipe: slow movement does not trigger", all(sw.update(t + 1.0 * i, 0.9 - 0.1 * i, True) is None for i in range(8)))
sw = cl.Swipe(); t = hold(sw, 0, 0.5)
ck("swipe: a small wave does not trigger", all(sw.update(t + 0.05 * i, 0.5 + 0.1 * (i % 2), True) is None for i in range(14)))

# ---- finger-count gestures: two fingers = next, three = previous
ck("gesture: two fingers out, ring and pinky curled = next", cl.finger_gesture(fingers(1.4, 1.4, 0.7, 0.7)) == "next")
ck("gesture: three fingers out, pinky curled = prev", cl.finger_gesture(fingers(1.4, 1.4, 1.4, 0.7)) == "prev")
ck("gesture: one finger (pointing) is neither", cl.finger_gesture(fingers(1.4, 0.7, 0.7, 0.7)) is None)
ck("gesture: an open hand is neither", cl.finger_gesture(fingers(1.4, 1.4, 1.4, 1.4)) is None)
ck("gesture: a fist is neither", cl.finger_gesture(fingers(0.7, 0.7, 0.7, 0.7)) is None)
ck("gesture: a half-read ring finger (1.15) is not guessed", cl.finger_gesture(fingers(1.4, 1.4, 1.15, 0.7)) is None)
ck("gesture: index + ring (not middle) is neither", cl.finger_gesture(fingers(1.4, 0.7, 1.4, 0.7)) is None)
def holdpose(h, t0, label, n, tracked=True):
    return [h.update(t0 + 0.05 * i, label, tracked) for i in range(n)]
h = cl.PoseHold()
ck("pose hold: two fingers held 0.5 s = next, once", holdpose(h, 0, "next", 30).count("next") == 1)
ck("pose hold: does not fire again while still held", holdpose(h, 1.5, "next", 60) == [None] * 60)
h = cl.PoseHold()
ck("pose hold: three fingers held = prev", holdpose(h, 0, "prev", 30).count("prev") == 1)
h = cl.PoseHold()
ck("pose hold: a pose passing by (0.25 s) does nothing", holdpose(h, 0, "next", 5) == [None] * 5)
h = cl.PoseHold(); r = [h.update(0.05 * i, "next" if i not in (4, 5, 6) else None, True) for i in range(25)]
ck("pose hold: a 3-frame misread does not restart the hold", r.count("next") == 1)
h = cl.PoseHold(); r = [h.update(0.05 * i, "next" if i not in range(4, 12) else None, True) for i in range(40)]
ck("pose hold: losing the pose for 0.4 s does restart the hold", r.count("next") == 1 and r.index("next") > 20)
h = cl.PoseHold(); r = [h.update(0.05 * i, "next", i not in (6, 7, 8)) for i in range(25)]
ck("pose hold: a 3-frame tracking loss does not restart the hold", r.count("next") == 1)
h = cl.PoseHold(); holdpose(h, 0, "next", 20); holdpose(h, 1.0, None, 10)
ck("pose hold: after dropping the pose, holding again fires (after the pause)", holdpose(h, 3.0, "next", 20).count("next") == 1)

# ---- navigate: keys only when PowerPoint is focused
sent = []
cl.ppt = types.SimpleNamespace(VK_RIGHT=0x27, VK_LEFT=0x25, slideshow_focused=lambda: 7, find_slideshow=lambda: 7,
                               send_key=lambda h, vk: sent.append((h, vk)) or True)
ck("navigate sends RIGHT to the slideshow window", cl.navigate("next") == "Next slide" and sent == [(7, 0x27)])
ck("navigate sends LEFT for prev", cl.navigate("prev") == "Previous slide" and sent[-1] == (7, 0x25))
cl.ppt = types.SimpleNamespace(VK_RIGHT=0x27, VK_LEFT=0x25, slideshow_focused=lambda: None, find_slideshow=lambda: 7,
                               send_key=lambda h, vk: False)
ck("navigate says so when PowerPoint is not focused", cl.navigate("next") == "Click the slideshow to give it focus")
cl.ppt = types.SimpleNamespace(VK_RIGHT=0x27, VK_LEFT=0x25, slideshow_focused=lambda: None, find_slideshow=lambda: None,
                               send_key=lambda h, vk: False)
ck("navigate says so when no slideshow runs", cl.navigate("next") == "No slideshow running: press F5 in PowerPoint")

# ---- the whole loop with a fake camera, hand detector, overlay and PowerPoint
SW, SH = 320, 200
IDS = {n: i for i, n in enumerate(cl.HOT, 1)}
POSE = {"v": "point"}
class StubOverlay:
    w, h = SW, SH
    def __init__(self): self.frames, self.calls = [], 0
    def add_hotkey(self, hid, vk): return True
    def pump(self):
        self.calls += 1
        return [IDS[n] for n in SCRIPT.get(self.calls, [])]
    def update(self, a): self.frames.append(a.copy())
    def raise_topmost(self): pass
    def close(self): pass
def fake_detect(_, frame, ts):
    m = (frame[:, :, 1] > 200) & (frame[:, :, 0] < 50)
    if not m.any(): return None
    ys, xs = np.nonzero(m); x, y = float(xs.mean()), float(ys.mean())
    lm = [(x, y + 100)] * 21
    pose = POSE["v"](ts // 33) if callable(POSE["v"]) else POSE["v"]   # a pose can change from frame to frame
    if pose in ("two", "three"):
        for tip, mid in [(8, 6), (12, 10)] + ([(16, 14)] if pose == "three" else []): lm[tip], lm[mid] = (x, y), (x, y + 40)
        for tip, mid in [(16, 14), (20, 18)][(1 if pose == "three" else 0):]: lm[tip], lm[mid] = (x, y + 95), (x, y + 60)
    elif pose == "open":
        for tip, mid in [(8, 6), (12, 10), (16, 14), (20, 18)]: lm[tip], lm[mid] = (x, y), (x, y + 40)
    else:
        lm[8], lm[6] = (x, y), (x, y + 40)
        for tip, mid in [(12, 10), (16, 14), (20, 18)]: lm[tip], lm[mid] = (x, y + 95), (x, y + 60)
    lm[9] = (x, y + 60)
    return lm
def run(script, pos, nframes, pose="point"):
    """pos(i) -> fingertip position in the mirrored frame (x, y), or None for no hand. Returns overlay frames, keys sent."""
    global SCRIPT
    SCRIPT = script; POSE["v"] = pose
    state = {"i": 0, "t": 0.0, "keys": []}
    class Cap:
        def read(self):
            if state["i"] >= nframes: return False, None
            f = np.zeros((480, 640, 3), np.uint8); p = pos(state["i"]); state["i"] += 1
            if p: cv2.circle(f, (639 - p[0], p[1]), 14, (0, 255, 0), -1)  # the camera frame is mirrored by the app
            return True, f
        def release(self): pass
    def clock(): state["t"] += 0.05; return state["t"]
    box = {}
    cl.Overlay = lambda: box.setdefault("ov", StubOverlay())
    ac.open_camera = lambda: Cap()
    ac.make_hand_finder = lambda: types.SimpleNamespace(close=lambda: None)
    ac.detect = fake_detect
    cl.time = types.SimpleNamespace(perf_counter=clock)
    cl.ppt = types.SimpleNamespace(VK_RIGHT=0x27, VK_LEFT=0x25, slideshow_focused=lambda: 9, find_slideshow=lambda: 9,
                                   send_key=lambda h, vk: state["keys"].append(vk) or True)
    for f in ("imshow", "waitKey", "moveWindow", "destroyWindow", "destroyAllWindows"): setattr(cv2, f, lambda *a, **k: 0)
    cl.main()
    return box["ov"].frames, state["keys"]
# visible pixels below the top 90 rows, where the status pill and messages live
ink_px = lambda f: int((f[90:, :, 3] > 0).sum())
sweep = lambda i: (200 + 10 * (i - 3), 216) if 3 <= i <= 25 else None   # across the reach box, then the hand leaves

fr, keys = run({1: ["arm"], 2: ["mode"], 30: ["undo"], 40: ["quit"]}, sweep, 45)
ck("loop: armed + ink + pointing leaves ink on the overlay", ink_px(fr[28]) > 200)
ck("loop: undo removes the stroke", ink_px(fr[-1]) == 0)
ck("loop: a status pill is always shown", fr[0][16:30, SW - 30:SW - 16, 3].max() > 0)

fr, keys = run({40: ["quit"]}, sweep, 45)
ck("loop: DISARMED draws nothing and shows no cursor", all(ink_px(f) == 0 for f in fr))

fr, keys = run({1: ["arm"], 40: ["quit"]}, lambda i: (320, 216) if i < 20 else None, 45)
ck("loop: laser mode shows a cursor at the mapped screen centre", fr[15][100, 160, 3] > 0)
ck("loop: laser mode never leaves ink", ink_px(fr[-1]) == 0)

fr, keys = run({1: ["arm"], 2: ["mode"], 8: ["clear"], 40: ["quit"]}, lambda i: (200 + 10 * (i - 3), 216) if 3 <= i <= 6 else None, 45)
ck("loop: the clear hotkey empties the ink", ink_px(fr[6]) > 0 and ink_px(fr[-1]) == 0)

# hold an open hand, then swipe left (fast) = RIGHT key; later swipe right = LEFT key. Without the hold: nothing.
def swipes(i):
    if 3 <= i <= 16: return (440, 216)                       # hold still (0.7 s)
    if 17 <= i <= 22: return (440 - 50 * (i - 16), 216)      # sweep left: 250 px = 0.65 box widths in 0.3 s
    if 40 <= i <= 53: return (190, 216)                      # hold again after the cooldown
    if 54 <= i <= 59: return (190 + 50 * (i - 53), 216)      # sweep right
fr, keys = run({1: ["arm"], 70: ["quit"]}, swipes, 75, pose="open")
ck("loop: hold, then swipe left sends next, hold + swipe right sends prev", keys == [0x27, 0x25])
ck("loop: a 'Swipe ready' pill is shown while holding", max(int((f[96:126, SW - 140:, 3] > 0).sum()) for f in fr[:20]) > 50)
fr, keys = run({1: ["arm"], 70: ["quit"]}, lambda i: (440 - 50 * (i - 3), 216) if 3 <= i <= 8 else None, 75, pose="open")
ck("loop: a quick sweep without holding first sends no key", keys == [])
fr, keys = run({1: ["arm"], 70: ["quit"]}, lambda i: (400 - 2 * i, 216) if i < 50 else None, 75, pose="open")
ck("loop: slow drift sends no key", keys == [])
fr, keys = run({70: ["quit"]}, swipes, 75, pose="open")
ck("loop: disarmed swipe sends no key", keys == [])
fr, keys = run({1: ["arm"], 2: ["mode"], 70: ["quit"]}, swipes, 75, pose="point")
ck("loop: pointing (not an open hand) never changes slides", keys == [])
fr, keys = run({1: ["arm"], 2: ["mode"], 40: ["quit"]}, lambda i: (320 + 8 * (i - 3), 216) if 3 <= i <= 25 else None, 45, pose="open")
ck("loop: an open hand in ink mode leaves no ink (only the cursor ring while it is there)", ink_px(fr[10]) > 0 and ink_px(fr[-1]) == 0)
# --debug writes one CSV row per armed frame, including the swipe that fired
import tempfile, csv as _csv
ac.RESULTS_DIR = Path(tempfile.mkdtemp()) / "res"
sys.argv.append("--debug")
fr, keys = run({1: ["arm"], 70: ["quit"]}, swipes, 75, pose="open")
sys.argv.remove("--debug")
rows = list(_csv.DictReader(open(ac.RESULTS_DIR / "classroom_debug.csv")))
ck("debug: a CSV row per armed frame", len(rows) > 60 and rows[0].keys() >= {"t", "hand", "open", "u", "ready", "move", "swipe"})
ck("debug: the CSV records the swipes that fired", [r["swipe"] for r in rows if r["swipe"]] == ["next", "prev"])
# slides by finger count: hold two fingers = next, three fingers = previous
still = lambda i: (320, 216) if 3 <= i <= 30 else None
fr, keys = run({1: ["arm"], 40: ["quit"]}, still, 45, pose="two")
ck("loop: holding two fingers sends next, once", keys == [0x27])
fr, keys = run({1: ["arm"], 40: ["quit"]}, still, 45, pose="three")
ck("loop: holding three fingers sends previous", keys == [0x25])
ck("loop: a 'Hold for previous slide' pill shows while holding", max(int((f[96:126, SW - 160:, 3] > 0).sum()) for f in fr[4:14]) > 50)
fr, keys = run({40: ["quit"]}, still, 45, pose="two")
ck("loop: disarmed, two fingers do nothing", keys == [])
fr, keys = run({1: ["arm"], 40: ["quit"]}, still, 45, pose="point")
ck("loop: one finger (pointing) never changes slides", keys == [])
fr, keys = run({1: ["arm"], 2: ["mode"], 40: ["quit"]}, lambda i: (200 + 8 * (i - 3), 216) if 3 <= i <= 30 else None, 45, pose="two")
ck("loop: two fingers in ink mode change slides but never draw", keys == [0x27] and ink_px(fr[-1]) == 0)

# drawing guards: opening the hand passes through 'pointing' and must not leave ink
roam = lambda i: (200 + 8 * (i - 3), 216) if 3 <= i <= 40 else None
opens = lambda fn: (lambda n: "point" if fn(n) else "open")
fr, keys = run({1: ["arm"], 2: ["mode"], 60: ["quit"]}, roam, 65, pose=opens(lambda n: n in (4, 5)))
ck("draw guard: pointing for only 2 frames leaves no ink", ink_px(fr[-1]) == 0)
fr, keys = run({1: ["arm"], 2: ["mode"], 60: ["quit"]}, roam, 65, pose=opens(lambda n: n >= 5))
ck("draw guard: a steady point does draw", ink_px(fr[-1]) > 0)
brief = lambda i: (200 + 8 * (i - 3), 216) if 3 <= i <= 19 else None   # the hand leaves 0.4 s after the open hand
fr, keys = run({1: ["arm"], 2: ["mode"], 60: ["quit"]}, brief, 65, pose=opens(lambda n: n >= 12))
ck("draw guard: right after an open hand, pointing does not draw for 0.5 s", ink_px(fr[-1]) == 0)
fr, keys = run({1: ["arm"], 2: ["mode"], 60: ["quit"]}, roam, 65, pose=opens(lambda n: n >= 12))
ck("draw guard: ... but it draws once that time has passed", ink_px(fr[-1]) > 0)
# the hand is tracked for the preview even when disarmed, but nothing acts on it; with the preview hidden it idles
calls = []
_det = fake_detect
ac_detect_counting = lambda *a: (calls.append(1), _det(*a))[1]
def run_counting(script, pos, nframes, pose):
    calls.clear(); ac.detect = ac_detect_counting
    real_run_detect = _det
    try:
        # run() installs fake_detect itself, so count by wrapping it for this call
        globals()["fake_detect"] = ac_detect_counting
        return run(script, pos, nframes, pose=pose)
    finally:
        globals()["fake_detect"] = real_run_detect
fr, keys = run_counting({1: ["mode"], 40: ["quit"]}, still, 45, "two")
ck("disarmed + preview open: the hand is still tracked (so the preview can show it)", len(calls) > 20)
ck("... but nothing is sent or drawn", keys == [] and ink_px(fr[-1]) == 0)
fr, keys = run_counting({1: ["preview"], 40: ["quit"]}, still, 45, "two")
ck("disarmed + preview hidden: detection idles", len(calls) <= 2)
# ---- colours and the eraser
cs = cl.Strokes()
cs.add((10, 10), cl.COLORS["blue"]); cs.add((90, 10), cl.COLORS["blue"]); cs.end()
cs.add((10, 60), cl.COLORS["green"]); cs.add((90, 60), cl.COLORS["green"]); cs.end()
cs.add((10, 90)); cs.add((90, 90)); cs.end()  # no colour of its own: the render() default
img = cs.render(100, 100, cl.INK, 4)
ck("each stroke keeps its own colour (blue, green, the default red)",
   tuple(img[10, 50]) == (*cl.COLORS["blue"], 255) and tuple(img[60, 50]) == (*cl.COLORS["green"], 255)
   and tuple(img[90, 50]) == (*cl.INK, 255))
cs.undo()
ck("undo keeps colours and strokes in step", len(cs.items) == len(cs.colors) == 2 and cs.colors[-1] == cl.COLORS["green"])
v = cs.version
ck("erase far from every stroke removes nothing", cs.erase((50, 95), cl.ERASE_R // 2) == 0 and cs.version == v and len(cs.items) == 2)
ck("erase removes only the stroke it touches, with its colour, and bumps the version",
   cs.erase((50, 66), 10) == 1 and len(cs.items) == len(cs.colors) == 1 and cs.colors == [cl.COLORS["blue"]] and cs.version > v)
ck("erase also ends the stroke in progress", not cs.active)
ck("black and white are pen colours too", cl.COLORS["black"] == (0, 0, 0) and cl.COLORS["white"] == (255, 255, 255))
ck("hotkeys 1-6 are the six colours and E the eraser, none clash with the originals",
   [cl.HOT[n] for n in cl.COLORS] == [ord(c) for c in "123456"] and cl.HOT["erase"] == ord("E")
   and len(set(cl.HOT.values())) == len(cl.HOT))

# in the loop: a colour hotkey switches to ink in that colour, and the eraser removes a drawn stroke
fr, keys = run({1: ["arm"], 2: ["blue"], 40: ["quit"]}, sweep, 45)
core = fr[28][90:, :, :]
ck("loop: hotkey 2 draws in blue (and switches to ink by itself)",
   bool(((core[..., 0] == 255) & (core[..., 1] == 110) & (core[..., 2] == 30) & (core[..., 3] == 255)).any()))
ck("loop: ... and the default red is not drawn",
   not bool(((core[..., 0] == 40) & (core[..., 1] == 40) & (core[..., 2] == 255) & (core[..., 3] == 255)).any()))
fr, keys = run({1: ["arm"], 2: ["white"], 40: ["quit"]}, sweep, 45)
ck("loop: hotkey 6 draws in white", bool((fr[28][90:, :, :3] == 255).all(axis=2)[fr[28][90:, :, 3] == 255].any()))
twice = lambda i: (200 + 10 * (i - 3), 216) if 3 <= i <= 25 else (200 + 10 * (i - 33), 216) if 33 <= i <= 55 else None  # the same path twice, a gap between
fr, keys = run({1: ["arm"], 2: ["mode"], 30: ["erase"], 70: ["quit"]}, twice, 75)
ck("loop: the first pass draws a stroke", ink_px(fr[28]) > 200)
ck("loop: the eraser pass over it removes the ink", ink_px(fr[-1]) == 0)
fr, keys = run({1: ["arm"], 2: ["mode"], 30: ["erase"], 31: ["red"], 70: ["quit"]}, twice, 75)
ck("loop: choosing a colour after the eraser goes back to drawing (the same pass draws again)", ink_px(fr[-1]) > 200)
fr, keys = run({1: ["arm"], 2: ["erase"], 70: ["quit"]}, twice, 75)
ck("loop: the eraser with nothing drawn leaves nothing (only its cursor while the hand is there)", ink_px(fr[-1]) == 0)
# ---- the on-screen tool bar (top-left): hold the fingertip on a box to pick it
x0, y0, bs, gap, n = cl.bar_geometry(SH)
centre = lambda i: (x0 + i * (bs + gap) + bs // 2, y0 + bs // 2)
ck("bar: 6 colours + the eraser, in the top-left corner, small", n == 7 and (x0, y0) == (16, 16) and n * (bs + gap) < SW * 0.8)
ck("bar: every box is hit at its centre, the gap between belongs to the nearest box, outside is None",
   [cl.bar_hit(centre(i), SH) for i in range(n)] == list(range(n)) and cl.bar_hit((300, 150), SH) is None
   and cl.bar_hit((x0 + 2, y0 + bs + 40), SH) is None)
ck("bar: the layer is an image with colour swatches (blue box is blue)",
   tuple(cl.toolbar(SH, 0, None)[0][cl.BAR_GAP + 3, cl.BAR_GAP + 1 * (bs + cl.BAR_GAP) + 3][:3]) == cl.COLORS["blue"])
rbox = cl.reach_box(640, 480, SW, SH)
fpos = lambda sx, sy: (round(rbox[0] + sx / (SW - 1) * (rbox[2] - rbox[0])), round(rbox[1] + sy / (SH - 1) * (rbox[3] - rbox[1])))
bar_px = lambda f: int((f[8:60, 8:260, 3] > 0).sum())
path = lambda i0: (lambda i: (200 + 10 * (i - i0), 216))
def at_bar(i, k, a, b, i0):  # on box k for frames a..b, then drawing along the path from frame i0
    return fpos(*centre(k)) if a <= i <= b else path(i0)(i) if i0 <= i <= i0 + 22 else None

fr, keys = run({1: ["arm"], 70: ["quit"]}, lambda i: at_bar(i, 1, 3, 16, 20), 75)
core = fr[40][90:, :, :]
ck("bar: resting on the blue box for 0.5 s picks blue (and switches to ink), then the pen draws blue",
   bool(((core[..., 0] == 255) & (core[..., 1] == 110) & (core[..., 2] == 30) & (core[..., 3] == 255)).any()))
ck("bar: nothing is drawn while the fingertip is on the bar", ink_px(fr[15]) == 0)
fr, keys = run({1: ["arm"], 2: ["mode"], 70: ["quit"]}, lambda i: at_bar(i, 1, 3, 7, 20), 75)
core = fr[40][90:, :, :]
ck("bar: a quick pass over a box (0.25 s) picks nothing: the pen stays red",
   bool(((core[..., 0] == 40) & (core[..., 1] == 40) & (core[..., 2] == 255) & (core[..., 3] == 255)).any())
   and not bool(((core[..., 0] == 255) & (core[..., 1] == 110) & (core[..., 2] == 30)).any()))
def bar_eraser(i):
    if 3 <= i <= 25: return path(3)(i)
    if 30 <= i <= 44: return fpos(*centre(6))
    if 48 <= i <= 70: return path(48)(i)
fr, keys = run({1: ["arm"], 2: ["mode"], 78: ["quit"]}, bar_eraser, 80)
ck("bar: the first pass draws a stroke", ink_px(fr[28]) > 200)
ck("bar: resting on the eraser box, then moving over the stroke, removes it", ink_px(fr[-1]) == 0)
fr, keys = run({70: ["quit"]}, lambda i: path(3)(i) if 3 <= i <= 25 else None, 75)
ck("bar: hidden while disarmed", all(bar_px(f) == 0 for f in fr))
fr, keys = run({1: ["arm"], 70: ["quit"]}, lambda i: None, 75)
ck("bar: shown while armed", bar_px(fr[10]) > 500)
print("ALL PASS")

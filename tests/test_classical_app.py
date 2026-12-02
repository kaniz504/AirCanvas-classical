import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import cv2
import air_canvas as ac

def ck(n, c): print(("PASS " if c else "FAIL ") + n); assert c

SKIN, W, H = (140, 172, 224), 640, 480

def scene(fingers=None, shift=0):
    """Grey room with a static skin-coloured face, and optionally a hand (palm, forearm, fingers) shifted sideways."""
    f = np.full((H, W, 3), (90, 95, 100), np.uint8)
    cv2.ellipse(f, (120, 110), (50, 65), 0, 0, 360, SKIN, -1)
    if fingers is not None:
        cx, cy = 320 + shift, 330
        cv2.rectangle(f, (cx - 32, cy), (cx + 32, H), SKIN, -1)
        cv2.circle(f, (cx, cy), 48, SKIN, -1)
        for a in fingers:
            r = np.radians(a); tip = (int(cx + 135 * np.sin(r)), int(cy - 135 * np.cos(r)))
            cv2.line(f, (cx, cy), tip, SKIN, 22); cv2.circle(f, tip, 11, SKIN, -1)
    return f

def run(frames, argv=("--classical",)):
    """Run the drawing app on these frames; returns the final canvas and ink mask."""
    seen = {}
    class Cap:
        i = 0
        def read(self):
            if self.i >= len(frames): return False, None
            self.i += 1; return True, cv2.flip(frames[self.i - 1], 1)  # the app mirrors frames, so pre-mirror them
        def release(self): pass
    ac.open_camera = lambda: Cap()
    real = ac.composite
    def comp(f, c, m): seen["canvas"], seen["ink"] = c.copy(), m.copy(); return real(f, c, m)
    ac.composite = comp
    for f in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows", "destroyWindow"): setattr(cv2, f, lambda *a, **k: None)
    cv2.waitKey = lambda *a: 255
    sys.argv = ["air_canvas.py", *argv]
    try: ac.main()
    finally: ac.composite = real
    return seen["canvas"], seen["ink"]

room = [scene(None)] * 65
moving = [scene([0], shift=3 * (i - 50)) for i in range(50, 100)]
canvas, ink = run(room + moving)
ck("classical mode: one finger drawn across the picture leaves ink", int((ink > 0).sum()) > 300)
ys, xs = np.nonzero(ink)
ck("... at the fingertip's height, not on the face or the palm", abs(np.median(ys) - (330 - 146)) < 40)
canvas, ink = run(room + [scene([-12, 12], shift=3 * (i - 50)) for i in range(50, 100)])
ck("classical mode: two fingers never draw", int((ink > 0).sum()) == 0)
canvas, ink = run([scene([0])] * 80)
ck("a hand sitting still in the picture from the very start is learned as background, so it is not drawn with",
   int((ink > 0).sum()) == 0)
canvas, ink = run([scene([0])] * 30 + [scene([0], shift=3 * i) for i in range(1, 60)])
ck("... but once it moves it is found again at its new position", int((ink > 0).sum()) > 100)
canvas, ink = run(room + [scene([0], shift=3 * (i - 50)) for i in range(50, 100)], argv=("--classical",))
ck("the face (skin-coloured, static) is never drawn with", int((ink[:200, :200] > 0).sum()) == 0)
# a finger moved across the face area draws nothing there (the pen lifts), and draws again once past it
sweep = [scene([0], shift=-250 + 4 * (i - 50)) for i in range(50, 150)]   # the finger tip passes over the face, then beyond
canvas, ink = run(room + sweep)
ys, xs = np.nonzero(ink)
on_face = ((xs - 120) / 50.0) ** 2 + ((ys - 110) / 65.0) ** 2 < 1   # the face ellipse of the test scene
ck("sweeping a finger across the face leaves ink beyond it, but none on the face", len(xs) > 100 and int(on_face.sum()) == 0)
# --record: a video of what the window shows, as long as asked, playing in real time
import tempfile, types
res = Path(tempfile.mkdtemp()) / "res"; ac.RESULTS_DIR = res
tick = {"t": 0.0}
def clock(): tick["t"] += 0.1; return tick["t"]            # 10 frames per "second" in the fake loop
real_time = ac.time; ac.time = types.SimpleNamespace(perf_counter=clock)
try: run(room[:20] + moving, argv=("--classical", "--record", "3"))   # 70 frames = 7 s, record the first 3 s
finally: ac.time = real_time
files = list(res.glob("recording_*"))
ck("a recording file is written to results/", len(files) == 1)
cap = cv2.VideoCapture(str(files[0])); n = 0
while cap.read()[0]: n += 1
w_, h_ = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
ck("it is 3 s long at 30 fps (about 90 frames), whatever the loop speed", 84 <= n <= 96)
ck("and it has the size of the window", (w_, h_) == (640, 480))
ck("it records what the window shows (the status pill is in it)", cv2.VideoCapture(str(files[0])).read()[1][-60:, :].mean() > 5)
tick["t"] = 0.0; ac.time = types.SimpleNamespace(perf_counter=clock); n_before = len(list(res.glob("recording_*")))
try: run(room[:10], argv=("--classical",))
finally: ac.time = real_time
ck("without --record nothing is recorded", len(list(res.glob("recording_*"))) == n_before)
print("ALL PASS")

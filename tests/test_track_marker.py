import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import cv2
import numpy as np
import track_marker as tm
tm.HSV_FILE = Path(tempfile.mkdtemp()) / "marker_hsv.json"  # never touch the real data/ file

K = np.ones((5, 5), np.uint8)
rng = np.random.default_rng(1)
yy, xx = np.ogrid[:480, :640]
d2 = (yy - 240) ** 2 + (xx - 320) ** 2
INSIDE, OUTSIDE = d2 < 25 ** 2, d2 > 35 ** 2


def scene(bgr, bg=(40, 90, 140), r=30):
    img = np.full((480, 640, 3), bg, np.uint8)
    cv2.circle(img, (320, 240), r, bgr, -1)
    noisy = np.clip(img + rng.integers(-12, 13, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(noisy, (5, 5), 0), cv2.COLOR_BGR2HSV)


# range_from_patch: a click on the marker covers it and leaves the background out
for name, col in [("blue", (200, 60, 20)), ("green", (40, 200, 40)), ("red", (30, 20, 210))]:
    hsv = scene(col)
    mask = cv2.inRange(hsv, *tm.range_from_patch(hsv, 320, 240))
    cover, leak = mask[INSIDE].mean() / 2.55, mask[OUTSIDE].mean() / 2.55
    print(f"{name}: covered {cover:.0f}%  leak {leak:.1f}%")
    assert cover >= 95 and leak < 1, name

# red hue straddling 0/179: keep the side most pixels are on
hsv = np.zeros((480, 640, 3), np.uint8); hsv[..., 1:] = 200; hsv[..., 0] = 60
hsv[..., 0][d2 < 900] = rng.choice([1, 2, 3, 177, 178], (d2 < 900).sum(), p=[.3, .2, .2, .15, .15])
lo, hi = tm.range_from_patch(hsv, 320, 240)
assert lo[0] == 0 and hi[0] < 90, (lo, hi)

# a click in the corner must not crash
tm.range_from_patch(scene((40, 200, 40)), 0, 0)

# auto_range: picks the teal marker, not the bigger skin-coloured area
hsv = scene((140, 150, 20), bg=(200, 200, 200))  # teal cap, H~90, on a white wall
cv2.circle(hsv, (100, 240), 80, (12, 120, 180), -1)  # large skin-hue blob
lo, hi = tm.auto_range(hsv, K)
assert lo[0] <= 90 <= hi[0] and lo[0] >= tm.SKIN_HUE, (lo, hi)
assert cv2.inRange(hsv, lo, hi)[INSIDE].mean() > 240

# auto_range: pink/red (hue 170, like lips) and an empty wall give None
hsv = np.zeros((480, 640, 3), np.uint8); hsv[..., 1:] = 30
cv2.circle(hsv, (320, 240), 40, (170, 200, 200), -1)
assert tm.auto_range(hsv, K) is None
assert tm.auto_range(scene((200, 200, 200), bg=(200, 200, 200)), K) is None

print("ALL PASS")

"""MANUAL smoke test (needs a real display and a running PowerPoint slideshow); not run by the test loop.
  overlay_smoke.py view  : overlay is on top of the slideshow, click-through, does not steal focus, and shows
  overlay_smoke.py keys  : a key is sent when the slideshow is focused, and refused when it is not
"""
import ctypes, sys, time
from ctypes import wintypes as wt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np, cv2
from PIL import ImageGrab
import overlay, ppt

u = overlay.user32
u.GetWindow.argtypes = [wt.HWND, wt.UINT]; u.GetWindow.restype = wt.HWND
u.WindowFromPoint.argtypes = [wt.POINT]; u.WindowFromPoint.restype = wt.HWND
u.GetAncestor.argtypes = [wt.HWND, wt.UINT]; u.GetAncestor.restype = wt.HWND
u.GetForegroundWindow.restype = wt.HWND
ss = ppt.find_slideshow()
assert ss, "no PowerPoint slideshow window found (class screenClass)"
cls = lambda h: (lambda b: (u.GetClassNameW(h, b, 64), b.value)[1])(ctypes.create_unicode_buffer(64))
ok = lambda name, c: (print(("PASS " if c else "FAIL ") + name), c)[1]
mode = sys.argv[1]
print("slideshow is the foreground window:", u.GetForegroundWindow() == ss)
print("slideshow window", ss, "foreground is", cls(u.GetForegroundWindow()))

if mode == "view":
    before = np.array(ImageGrab.grab(include_layered_windows=True))
    fg0 = u.GetForegroundWindow()
    under = lambda x, y: u.GetAncestor(u.WindowFromPoint(wt.POINT(x, y)), 2)
    top_before = under(before.shape[1] // 2, before.shape[0] // 2)  # what a click at the centre hits without the overlay
    ov = overlay.Overlay(); ov.raise_topmost()
    img = np.zeros((ov.h, ov.w, 4), np.uint8); cx, cy = ov.w // 2, ov.h // 2
    cv2.circle(img, (cx, cy), 40, (0, 0, 90, 90), -1, cv2.LINE_AA)    # soft halo  (premultiplied BGRA: red, a=90)
    cv2.circle(img, (cx, cy), 14, (0, 0, 255, 255), -1, cv2.LINE_AA)  # solid core (red, a=255)
    ov.update(img)
    for _ in range(10): ov.pump(); time.sleep(0.1)
    h, chain = ov.hwnd, []
    while h:
        h = u.GetWindow(h, 2); chain.append(h)  # GW_HWNDNEXT: windows below the overlay, top to bottom
    r = [ok("overlay is above the slideshow in z-order", ss in chain),
         ok("click-through: a click at screen centre hits the same window as without the overlay",
            under(cx, cy) == top_before and under(cx, cy) != ov.hwnd),
         ok("overlay did not steal focus", u.GetForegroundWindow() == fg0)]
    after = np.array(ImageGrab.grab(include_layered_windows=True))
    px, was = after[cy, cx, :3], before[cy, cx, :3]
    print("centre pixel RGB before", was, "after", px)
    r.append(ok("overlay is visible on screen (core pixel is red)", px[0] > 200 and px[1] < 60 and px[2] < 60))
    halo_px = after[cy, cx + 30, :3]
    print("halo pixel RGB", halo_px, "background", before[cy, cx + 30, :3])
    r.append(ok("halo is semi-transparent (blends with the slide)", halo_px[0] > before[cy, cx + 30, 0] and halo_px[2] > 0))
    ov.close(); sys.exit(0 if all(r) else 1)

if mode == "keys":
    focused = u.GetForegroundWindow() == ss
    print("slideshow is focused:", focused)
    r = [ok("refuses a window that is not the slideshow", not ppt.send_key(u.GetDesktopWindow(), ppt.VK_RIGHT)),
         ok("refuses a null handle", not ppt.send_key(None, ppt.VK_RIGHT)),
         ok("sends RIGHT only when the slideshow is focused", ppt.send_key(ss, ppt.VK_RIGHT) == focused)]
    sys.exit(0 if all(r) else 1)

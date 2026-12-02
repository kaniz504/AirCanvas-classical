"""Day 2: track the marker and smooth its position.

Red line = raw marker position, green line = smoothed position.
Keys: s toggle smoothing, + / - change smoothing strength, c clear, q quit.
"""
import json
from pathlib import Path

import cv2
import numpy as np

CAM_INDEX = 0
# Range saved by check_marker.py (press p there). Falls back to green if not saved yet.
HSV_FILE = Path(__file__).resolve().parent.parent / "data" / "marker_hsv.json"
LOWER = np.array([35, 100, 100])
UPPER = np.array([85, 255, 255])
if HSV_FILE.exists():
    _saved = json.loads(HSV_FILE.read_text())
    LOWER, UPPER = np.array(_saved["lower"]), np.array(_saved["upper"])
MIN_AREA = 300  # ignore blobs smaller than this many pixels (noise)
MAX_MISSES = 3  # frames the marker may vanish (e.g. motion blur) before the line breaks


def pt(p):
    return tuple(map(round, p))


def find_marker(hsv, kernel):
    """Return the (x, y) centre of the largest blob in range, or None."""
    mask = cv2.inRange(hsv, LOWER, UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < MIN_AREA:
        return None, mask
    m = cv2.moments(c)
    if m["m00"] == 0:
        return None, mask
    return (m["m10"] / m["m00"], m["m01"] / m["m00"]), mask


MARGIN = np.array([10, 50, 60])  # H, S, V slack around the clicked colour; V widest since lighting shifts it most


def range_from_patch(hsv, x, y, r=5):
    """HSV range covering an 11x11 patch around (x, y), plus MARGIN."""
    patch = hsv[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3).astype(int)
    h = patch[:, 0]
    # Red sits on both ends of OpenCV's 0-179 hue circle; keep the side most pixels are on.
    # shortcut: the range cannot wrap, so a red marker loses its other half; use two ranges if red detects poorly.
    if (h < 15).any() and (h > 165).any():
        patch = patch[h < 90] if (h < 90).sum() >= (h >= 90).sum() else patch[h >= 90]
    lo = np.maximum(np.percentile(patch, 5, axis=0).astype(int) - MARGIN, 0)
    hi = np.minimum(np.percentile(patch, 95, axis=0).astype(int) + MARGIN, [179, 255, 255])
    return lo, hi


SKIN_HUE = 25  # skin sits at hue 0-25 on this webcam, so auto mode ignores those hues
RED_HUE = 165  # skin and lips also reach hue 165-179; auto ignores those too, so red needs k + click


def auto_range(hsv, kernel):
    """Range of the largest strongly coloured, non-skin blob in the frame, or None if there is none."""
    mask = cv2.inRange(hsv, np.array([SKIN_HUE, 100, 50]), np.array([RED_HUE - 1, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[i, cv2.CC_STAT_AREA] < MIN_AREA:
        return None
    blob = hsv[labels == i].astype(int)
    lo = np.maximum(np.percentile(blob, 5, axis=0).astype(int) - MARGIN, [SKIN_HUE, 0, 0])
    hi = np.minimum(np.percentile(blob, 95, axis=0).astype(int) + MARGIN, [RED_HUE - 1, 255, 255])
    return lo, hi


def save_range(lo, hi):
    """Use this range from now on and save it for the other scripts."""
    global LOWER, UPPER
    LOWER, UPPER = np.array(lo), np.array(hi)
    print(f"LOWER = {LOWER.tolist()}  UPPER = {UPPER.tolist()}")
    HSV_FILE.parent.mkdir(exist_ok=True)
    HSV_FILE.write_text(json.dumps({"lower": LOWER.tolist(), "upper": UPPER.tolist()}))
    print(f"Saved to {HSV_FILE}")


def set_range_from_click(hsv, x, y):
    """Set and save the marker range from a click on the marker."""
    h, s, v = hsv[y, x]
    print(f"Clicked ({x},{y}): H={h} S={s} V={v}")
    if s < 60:
        print("Low saturation: this colour is close to white/grey/black and will be hard to track. "
              "A bright coloured marker works best.")
    lo, hi = range_from_patch(hsv, x, y)
    save_range(lo, hi)
    return lo, hi


def smooth(prev, new, alpha):
    """Exponential moving average: alpha near 1 follows fast, near 0 is smoother but lags."""
    if prev is None:
        return new
    return (alpha * new[0] + (1 - alpha) * prev[0],
            alpha * new[1] + (1 - alpha) * prev[1])


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {CAM_INDEX}. Close check_marker.py or other apps using it.")

    kernel = np.ones((5, 5), np.uint8)
    canvas = None
    alpha, smoothing = 0.3, True
    prev_raw = prev_smooth = None
    misses = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            if canvas is None:
                canvas = np.zeros_like(frame)
            hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
            raw, mask = find_marker(hsv, kernel)

            if raw is None:
                misses += 1
                if misses > MAX_MISSES:
                    prev_raw = prev_smooth = None  # marker lost: break the line, restart smoothing
            else:
                misses = 0
                sm = smooth(prev_smooth, raw, alpha) if smoothing else raw
                if prev_raw is not None:
                    cv2.line(canvas, pt(prev_raw), pt(raw), (0, 0, 255), 2)
                    cv2.line(canvas, pt(prev_smooth), pt(sm), (0, 255, 0), 3)
                prev_raw, prev_smooth = raw, sm
                cv2.circle(frame, pt(sm), 8, (0, 255, 0), -1)

            out = cv2.add(frame, canvas)
            label = f"smoothing: {'ON' if smoothing else 'OFF'}  alpha={alpha:.2f}"
            cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Track (s smooth, +/- alpha, c clear, q quit)", out)
            cv2.imshow("Mask", mask)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                canvas[:] = 0
            elif key == ord("s"):
                smoothing = not smoothing
            elif key in (ord("+"), ord("=")):
                alpha = min(1.0, alpha + 0.05)
            elif key == ord("-"):
                alpha = max(0.05, alpha - 0.05)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Does CLAHE help hand detection? Runs MediaPipe on the same frames twice, raw and CLAHE-enhanced,
and reports how often a hand is found with each.

  python src/eval_clahe.py --label room --seconds 15            # camera: hold your hand up the whole time
  python src/eval_clahe.py --label dark --dim 0.3               # darken the frames to 30% to mimic a dim room
  python src/eval_clahe.py --label clip --video results/recording_x.mp4 --dim 0.3

Appends one row per run to results/clahe_summary.csv.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

import air_canvas as ac
import dip_extras as dx

CSV = ac.RESULTS_DIR / "clahe_summary.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--dim", type=float, default=1.0, help="multiply brightness (0.3 = dark room)")
    ap.add_argument("--video", help="use a recorded video instead of the camera")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video) if a.video else ac.open_camera()
    if not cap.isOpened():
        raise SystemExit("Could not open the video" if a.video else "Could not open the camera")
    raw_f, clahe_f = ac.make_hand_finder(), ac.make_hand_finder()  # one per stream: timestamps must rise per finder
    n = hit_raw = hit_clahe = 0
    t0 = time.time()
    while a.video or time.time() - t0 < a.seconds:
        ok, frame = cap.read()
        if not ok:
            break
        if a.dim != 1.0:
            frame = (frame * a.dim).astype(np.uint8)
        n += 1
        hit_raw += ac.detect(raw_f, frame, n * 33) is not None
        hit_clahe += ac.detect(clahe_f, dx.enhance(frame), n * 33) is not None
    cap.release()
    if n == 0:
        raise SystemExit("No frames read")
    pr, pc = 100 * hit_raw / n, 100 * hit_clahe / n
    print(f"{a.label}: {n} frames, hand found raw {pr:.1f}%  CLAHE {pc:.1f}%  (difference {pc - pr:+.1f} points)")
    ac.RESULTS_DIR.mkdir(exist_ok=True)
    new = not CSV.exists()
    with CSV.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["label", "dim", "frames", "raw_pct", "clahe_pct"])
        w.writerow([a.label, a.dim, n, f"{pr:.1f}", f"{pc:.1f}"])


if __name__ == "__main__":
    main()

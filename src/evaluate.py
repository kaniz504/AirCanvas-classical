"""Day 4: measure tracker jitter and detection rate under different lighting.

Hold the marker STILL in front of the camera while this records.
Usage (from AirCanvas/): venv/bin/python src/evaluate.py --label daylight [--seconds 15] [--alpha 0.3]
Writes results/eval_<label>_<time>.csv (per frame) and appends to results/summary.csv.
"""
import argparse
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from track_marker import CAM_INDEX, find_marker, smooth

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FRAME_COLS = ["frame", "t_s", "detected", "raw_x", "raw_y", "smooth_x", "smooth_y"]
SUMMARY_COLS = ["label", "timestamp", "alpha", "frames", "duration_s", "mean_fps",
                "detection_rate_pct", "raw_jitter_rms_px", "smoothed_jitter_rms_px",
                "smoothing_reduction_pct"]


def jitter(points):
    """RMS distance (px) of points from their mean position; nan if there are none."""
    if not points:
        return math.nan
    p = np.array(points, float)
    return float(np.sqrt(((p - p.mean(axis=0)) ** 2).sum(axis=1).mean()))


def fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else round(v, 3)
    return v


def record(cap, seconds, alpha):
    """Run the camera loop; return per-frame rows and elapsed seconds."""
    kernel = np.ones((5, 5), np.uint8)
    rows, prev_smooth = [], None
    start = time.perf_counter()
    elapsed = 0.0
    while elapsed < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        elapsed = time.perf_counter() - start
        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        raw, _ = find_marker(hsv, kernel)
        if raw is None:
            prev_smooth = None  # lost: restart smoothing so old position can't bias the next one
            rows.append([len(rows), round(elapsed, 4), 0, "", "", "", ""])
        else:
            prev_smooth = smooth(prev_smooth, raw, alpha)
            rows.append([len(rows), round(elapsed, 4), 1, raw[0], raw[1], *prev_smooth])
            cv2.circle(frame, (round(prev_smooth[0]), round(prev_smooth[1])), 8, (0, 255, 0), -1)

        left = max(0.0, seconds - elapsed)
        cv2.putText(frame, f"RECORDING - hold marker still  {left:4.1f}s  (q = stop)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Evaluate", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    return rows, max(elapsed, 1e-9)


def summarise(rows, duration, label, alpha, stamp):
    det = [r for r in rows if r[2]]
    raw_j = jitter([(r[3], r[4]) for r in det])
    sm_j = jitter([(r[5], r[6]) for r in det])
    reduction = (1 - sm_j / raw_j) * 100 if det and raw_j > 0 else math.nan
    return {
        "label": label, "timestamp": stamp, "alpha": alpha, "frames": len(rows),
        "duration_s": round(duration, 2), "mean_fps": round(len(rows) / duration, 2),
        "detection_rate_pct": round(100 * len(det) / len(rows), 1) if rows else 0.0,
        "raw_jitter_rms_px": raw_j, "smoothed_jitter_rms_px": sm_j,
        "smoothing_reduction_pct": reduction,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True, help="lighting condition, e.g. daylight")
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--alpha", type=float, default=0.3)
    args = ap.parse_args()

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {CAM_INDEX}. Close other apps using it.")
    try:
        rows, duration = record(cap, args.seconds, args.alpha)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    now = datetime.now()
    s = summarise(rows, duration, args.label, args.alpha, now.strftime("%Y-%m-%d %H:%M:%S"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frames_file = RESULTS_DIR / f"eval_{args.label}_{now:%Y%m%d-%H%M%S}.csv"
    with open(frames_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FRAME_COLS)
        w.writerows(rows)
    summary_file = RESULTS_DIR / "summary.csv"
    is_new = not summary_file.exists()
    with open(summary_file, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(SUMMARY_COLS)
        w.writerow([fmt(s[c]) for c in SUMMARY_COLS])

    for c in SUMMARY_COLS:
        print(f"{c:26} {fmt(s[c]) if fmt(s[c]) != '' else 'n/a'}")
    if not any(r[2] for r in rows):
        print("\nMarker never detected. Recalibrate with check_marker.py (press p to save), then retry.")
    print(f"\nSaved {frames_file}\nAppended {summary_file}")


if __name__ == "__main__":
    main()

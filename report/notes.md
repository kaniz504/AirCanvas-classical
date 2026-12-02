# AirCanvas – Day 1 notes

## Environment
- OS: Linux Mint 22.3, editor: VS Code
- Python 3.12.3 (venv at `AirCanvas/venv`)
- OpenCV 5.0.0, NumPy 2.5.4 (full list in `requirements.txt`)

## Webcam (`src/test_webcam.py`)
- Camera index 0 (`/dev/video0`)
- Resolution: 640x480
- FPS: steady 30 after warm-up (2026-11-14, ~20 s run). The first few seconds run at 1–13 FPS while the camera starts, which is where the earlier ~10 FPS reading came from.

## Marker (`src/check_marker.py`)
- Candidates tried:
- Chosen marker: teal-green marker cap (H ≈ 92, darker than the default green range expects; the default H 35-85, V ≥ 100 missed it).
- HSV range: LOWER = [82, 56, 23]  UPPER = [103, 230, 190] (from 11 webcam frames; detected in 10, no background leak)
- Lighting that caused problems:
- Pressing p prints the range and saves it to `data/marker_hsv.json`; the other scripts load it from there (default green if missing).

## Tracking and smoothing (`src/track_marker.py`, Day 2)
- Marker = centre of the largest in-range blob; blobs under 300 px are ignored as noise.
- Smoothing: exponential moving average, alpha 0.3 by default (+/- keys change it, s toggles it). Red line = raw path, green = smoothed.
- The line only breaks after the marker is missing for more than 3 frames (`MAX_MISSES`), so short motion-blur drops do not cut strokes.
- Synthetic test (not webcam): jitter fell from 5.24 px to 1.17 px with smoothing on.

## Drawing app (`src/air_canvas.py`, Day 3)
- SPACE toggles pen up/down; pen-up breaks the stroke so pen-down never draws a jump line.
- Colours 1–4 (blue, green, red, yellow), e = eraser (40 px black line), c clear, s saves a PNG to `results/`.

## Evaluation (`src/evaluate.py`, Day 4)
- Run once per lighting condition with the marker held still: `--label daylight`, `--label night`, ...
- Jitter = RMS distance (px) of detected positions from their mean, for raw and smoothed positions.
- Per-frame CSV in `results/eval_<label>_<time>.csv`; one summary row per run in `results/summary.csv`.
- Results (fill in from `results/summary.csv`):

## Errors and fixes
- "QFontDatabase: Cannot find font directory" warning: fixed by linking system DejaVu fonts into venv/lib/python3.12/site-packages/cv2/qt/fonts.

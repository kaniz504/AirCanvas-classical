# AirCanvas

Draw in the air with your index finger in front of a webcam. MediaPipe finds your hand, the app smooths the
fingertip position and draws the path on screen. (`track_marker.py`, `check_marker.py` and `evaluate.py` still use the older coloured-marker tracking.)

## Quick start

```bash
cd AirCanvas-classical
python -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python src/air_canvas.py   # Windows: venv\Scripts\python
```

On Windows, with the shared venv one folder up (`..\venv`), from the lab folder:

```powershell
..\venv\Scripts\Activate.ps1
python .\AirCanvas-classical\src\air_canvas.py             # MediaPipe
python .\AirCanvas-classical\src\air_canvas.py --classical # image processing only
```

1. Show your hand to the camera. The app tracks your bare index finger with MediaPipe and draws the hand skeleton.
2. Point with your index finger (other fingers curled) to draw. Open your hand or make a fist to lift the pen. (`--pinch` is an optional OK-sign gesture, see below.)
3. Point at a box in the top bar to change the ink colour or pick the eraser.
4. Press `s` to save the drawing in `results/`, and `q` to quit.

Needs Python 3.12 and a webcam. Run every script from the project folder (`AirCanvas-classical`).
Only one script can use the webcam at a time, so quit one (`q`) before starting the next.

## How it works

Every camera frame goes through the same steps (`find_marker` and `smooth` in `src/track_marker.py`):

1. **Flip** the frame left to right, so it works like a mirror.
2. **Blur** it a little to remove camera noise.
3. **Convert to HSV.** HSV splits a colour into hue (H, the colour itself, 0-179 in OpenCV), saturation (S, how strong the colour is, 0-255) and value (V, how bright it is, 0-255).
   Hue changes little when the light gets brighter or darker, so it finds a colour more reliably than RGB.
4. **Mask:** keep only the pixels inside the saved marker colour range. They become white, everything else black.
5. **Clean up:** remove small white specks (morphological opening).
6. **Find the marker:** take the largest white blob. If it is smaller than 300 pixels, it is noise and the marker counts as not found.
7. **Centre:** the blob's centre point is the marker position.
8. **Smooth:** mix the new position with the previous one (an exponential moving average) to remove jitter.
   `alpha` sets the mix: near 1 follows fast, near 0 is smoother but lags. Default 0.3, changed with `+` / `-`.
9. **Draw:** while the pen is down, draw a line from the previous smoothed position to the new one on a separate canvas, then lay the canvas over the camera image.

If the marker disappears for more than 3 frames (for example motion blur), the line breaks, so the next stroke does not jump across the screen.

## The marker colour

### What is saved

The app tracks **one** marker colour, saved in `data/marker_hsv.json` as an HSV range:

```json
{"lower": [78, 85, 1], "upper": [105, 255, 160]}
```

A pixel counts as marker when its H, S and V are all between `lower` and `upper`.
This example is a teal cap: hue 78-105, any strong saturation, dark to medium brightness.

Every script loads this file when it starts. If the file does not exist, they use a default green range.
So you teach a marker only once. Objects of other colours are ignored.
Teach again when you switch to a marker of another colour or the lighting changes a lot.

The marker colour is **not** the ink colour. Any marker can draw in any ink colour; the ink colour is picked in the top bar and is not saved.

### How to save it

There are three ways. Each one replaces the saved range.

| Way | Where | How it finds the range |
|-----|-------|------------------------|
| Auto | `air_canvas.py`, key `a` | Finds the largest strongly coloured object in the frame that is not skin-coloured, and takes the range of its pixels. |
| Click | `air_canvas.py`, key `k`, then click the marker | Takes the range of an 11x11 pixel patch around the click. |
| Sliders | `check_marker.py`, click, adjust, then `p` | Same as Click, but you see the mask and can fine-tune it before saving. |

Both ranges get some extra margin (H ±10, S ±50, V ±60), so small light changes do not lose the marker.

Limits:
- Auto skips skin and lip hues (0-24 and 165-179), so red, orange, pink and brown markers need Click or Sliders.
- Auto picks the **largest** coloured object. If something else coloured is bigger than the marker (a shirt, a bottle), hold the marker closer or use Click.
- A marker with weak colour (white, grey, black) is hard to track. The terminal warns when the clicked colour has low saturation.
- Red sits at both ends of the hue circle (0 and 179). The range cannot wrap around, so it keeps only one side. A red marker may track less well.

### How it is shown

- `check_marker.py` shows the **Mask** window: the marker should be white and everything else black. The Camera window shows how much of the frame is white.
- `track_marker.py` also shows the Mask window, next to the tracked path.
- `air_canvas.py` shows a dot on the marker when it is found. If not, it shows "No marker found - hold it up and press a, or k + click it".
  After `a` it shows "Marker colour learned" or "No coloured marker seen - try k + click".
- Each save prints the new range in the terminal, for example `LOWER = [78, 85, 1]  UPPER = [105, 255, 160]`.

## The scripts

Run them in this order the first time. Later, `air_canvas.py` alone is enough.

### 1. Check the webcam: `src/test_webcam.py`

Shows the camera with resolution and FPS. Expect 640x480 at about 30 FPS after a few seconds of warm-up.
If the wrong camera opens, set `CAM_INDEX = 1` at the top of `test_webcam.py` and `track_marker.py`.
The other scripts read it from `track_marker.py`.

### 2. Calibrate the marker colour: `src/check_marker.py`

Optional: `a` or `k` + click in `air_canvas.py` does the same. Use this when you want to see and fine-tune the range.

1. Hold the marker in front of the camera and click it in the **Camera** window.
   The sliders jump to a range around the marker's colour. Nothing is saved yet.
2. Check the **Mask** window: the marker should be white and everything else black.
   If background shows up white, narrow the sliders in **Controls**.
3. Press `p` to save the range to `data/marker_hsv.json`.
4. Press `q` to quit.

### 3. Test tracking and smoothing: `src/track_marker.py`

Draws the raw marker path in red and the smoothed path in green, so you can see how much the smoothing removes jitter.

| Key | Action |
|-----|--------|
| `s` | Smoothing on/off |
| `+` / `-` | Change smoothing strength (alpha; lower = smoother but lags more) |
| `c` | Clear |
| `q` | Quit |

### 4. Draw: `src/air_canvas.py`

No marker and no colour set-up: the app finds your hand (MediaPipe, model in `data/hand_landmarker.task`) and follows the index fingertip.

- **Draw:** index finger out, other fingers curled. A filled dot shows on the fingertip.
- **Lift the pen:** open your hand or make a fist. The dot becomes a ring and the line breaks, so there is no jump line.
- **Optional OK sign:** `--pinch` draws when your thumb and index fingertip touch and the other three fingers are straight out. A fist or curled fingers never draw. Press `d` to see the live numbers. With `--record`, it also saves a per-frame `results/pinch_<time>.csv`.
- **No hand in view:** nothing is drawn and the screen says "No hand found".
- **Colours:** point at a box in the bar at the top (sky blue, pink, butter yellow, black, white, eraser), or click it. Nothing is drawn while your fingertip is over the bar. The eraser draws a thick black line, which removes ink.

| Key | Action |
|-----|--------|
| SPACE | Pause / resume drawing |
| `1` to `5` | Sky blue, pink, butter yellow (pastels), black, white ink |
| `e` | Eraser |
| `+` / `-` | Change smoothing strength |
| `c` | Clear the drawing |
| `s` | Save the drawing as a PNG in `results/` (transparent background, so black ink stays visible) |
| `q` | Quit |

**Recording a demo:** add `--record 60` (any number of seconds, 60 if you give none) to save what the window shows, including the camera, hand overlay, ink and menus, to a video in `results/` (`recording_<date>_<time>.mp4`). A red REC counter shows on screen while it records, but is not in the file. Works with `--classical` too, for example `venv\Scripts\python src\air_canvas.py --classical --record 60`. The video shows your camera picture, so keep it private if you do not want to share it.

### 5. Measure accuracy: `src/evaluate.py`

Records for a few seconds while you hold the marker **still**, then reports FPS, detection rate and jitter.
Run it once for each lighting condition you want to compare:

```bash
venv/bin/python src/evaluate.py --label daylight
venv/bin/python src/evaluate.py --label night --seconds 20
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--label` | required | Name of the condition, used in file names |
| `--seconds` | 15 | How long to record |
| `--alpha` | 0.3 | Smoothing strength to test |

Outputs:
- `results/eval_<label>_<time>.csv`: one row per frame.
- `results/summary.csv`: one row per run, with mean FPS, detection rate, raw and smoothed jitter (px) and the smoothing reduction (%).

Jitter is the RMS distance of the detected positions from their mean position. Lower is steadier.
It also counts your hand drifting, so rest the marker on a table or stand for cleaner numbers.

## Classical mode: hand tracking with image processing only

```bash
venv\Scripts\python src\air_canvas.py --classical
```

`src/classical_hand.py` finds the hand and fingertip with classical digital image processing and no neural network (no MediaPipe). Each step is a technique from Gonzalez & Woods, *Digital Image Processing*, 4th edition:

| Step | Technique | Book chapter |
|------|-----------|--------------|
| 1 | Gaussian blur | 3 Spatial filtering: smoothing (lowpass) filters |
| 2 | BGR to YCrCb, threshold Cr and Cb to find skin-coloured pixels | 6 Colour models; colour in segmentation |
| 3 | Median filter on the binary skin mask | 3 Order-statistic (nonlinear) filters |
| 4 | Background model kept on the skin mask itself (a running average); skin that is not background is the foreground | 10 The use of motion in segmentation |
| 5 | Opening, then closing, of the binary mask | 9 Morphology |
| 6 | Largest connected component that reaches the edge of the picture (the forearm) | 10 Segmentation (8-connectivity, Ch 2) |
| 7 | Contour, convex hull, distance transform (palm centre and radius) | 11 Boundary and region descriptors |
| 8 | Fingers = separate far hull peaks, grouped by angle, ahead of the palm (in the direction the forearm points) and at least 60% as long as the longest | 11 Feature extraction |
| 9 | Gesture from the finger count (fist, point, two, three, open) | 12 A simple rule, not a trained classifier |

**What was tried and dropped, with the measurements** (scored against MediaPipe on a recorded 26 s webcam clip):

- *Background subtraction on brightness, with gamma and Otsu's threshold:* a hand is often about as bright as the wall behind it, so its foreground came out patchy and the hand fell apart into pieces too small to accept, while the face-sized blob was picked instead. Correct hand in **4%** of frames. Equalising the histogram per frame was worse still: it moves the whole brightness mapping when a bright hand enters the picture. Skin colour on its own segments the hand cleanly, so the background model moved to the skin mask: correct in **79%**.
- *Taking the largest skin blob:* a head that moved won. Real hands reached the edge of the picture with the forearm in 96% of frames, false ones in 55%, so the blob must reach the edge: false reports fell from 55 to 23 frames in the one-finger phase.
- *Counting every far hull point as a finger:* the long forearm's edge points were counted (pointing recall **53%**). Keeping only points ahead of the palm and at least 60% of the longest finger raised pointing precision to **83%** and recall to **81%**.

**Result on that clip** (one person, one room, hand in view for 544 frames): the correct hand was found in about 80% of frames with one finger raised, 78% with the head moving, and 69% with an open hand or fist; fingertip error, on frames where both methods say one finger, was a median 10 px in the head-moving phase (75 frames) but 79 px in the open hand / fist phase (57 frames), so the tip is sometimes the wrong point there. A hand was wrongly reported in 86 frames in total. This is one short clip, not a benchmark.

**Hand in front of the face.** A fingertip over the face is skin on skin: colour gives no edge, so a colour-based detector cannot see where the finger ends. A second recorded clip (finger moving right next to the face, scored against MediaPipe) showed the detector locating the hand in about 75% of frames and almost never reporting the face itself, but the reported fingertip was within 60 px of the real one in only about 65 to 70% of frames. Things tried that did not help: choosing the tip by distance ahead along the arm instead of distance from the palm (+2 points), and adding frame-difference motion to the foreground (no consistent gain, so not kept). What the app does instead: the skin that stays still while the background is learned (the face) is a keep-out zone, and while the fingertip is over it the pen lifts and the screen says so, so nothing is drawn on the face. For reliable hand-over-face tracking use the default MediaPipe mode.

How to use it: keep your hand **out of the picture** while it learns the background (the screen says so). Hold out **one finger** to draw. Any other finger count lifts the pen. Keys: `b` learns the background again (hand out of the picture), `v` shows the intermediate pictures (skin, foreground, cleaned, hand) in a second window, handy for demos and the report. The hand contour, its convex hull, the palm circle and the fingertips are drawn over the video.

Known limits, compared with MediaPipe: it needs your forearm to reach the edge of the picture; it can be fooled by a skin-coloured background or something skin-coloured that moves; a head that moves is treated as a hand for a few seconds until it is absorbed (about 15 s); a still hand also fades into the background after about 15 s; and it is sensitive to lighting that changes the colour. Tested on synthetic hands (`tests/test_classical_hand.py`, `tests/test_classical_app.py`) and one real webcam clip.

## Classroom mode: annotate a PowerPoint slideshow (Windows)

```bash
venv\Scripts\python src\classroom.py
```

An invisible, click-through overlay sits on top of the full-screen slideshow. Your index fingertip is tracked by the camera and shown on the overlay. It starts **disarmed**: nothing is drawn and no slide changes until you arm it.

The overlay never takes focus, so the controls are **global hotkeys** (Ctrl+Alt+key), which work while PowerPoint has focus:

| Hotkey | Action |
|--------|--------|
| Ctrl+Alt+A | Arm / disarm. A pill in the top-right corner shows the state (grey dot = off, green = armed) and the tool: LASER, INK <colour> or ERASER. |
| Ctrl+Alt+L | Switch between laser pointer (glowing dot, no ink) and ink |
| Ctrl+Alt+1 to 6 | Pen colour: 1 red (default), 2 blue, 3 green, 4 yellow, 5 black, 6 white. Also switches to ink. Each stroke keeps the colour it was drawn in |
| Ctrl+Alt+E | Eraser: point to erase. Every stroke your fingertip touches (a ring shows the reach) is removed. Choose a colour to go back to drawing |
| Ctrl+Alt+Z | Undo the last stroke |
| Ctrl+Alt+C | Clear all ink |
| Ctrl+Alt+V | Show / hide the small camera preview |
| Ctrl+Alt+Q | Quit |

- **Tool bar:** while armed, a small bar in the top-left corner of the slide shows the 6 pen colours and the eraser (the chosen one has a thick white ring). Hold your fingertip on a box for half a second to pick it; nothing is drawn or erased while the fingertip is over the bar. The Ctrl+Alt+1 to 6 and E hotkeys do the same.
- **Ink mode:** point with your index finger (another finger curled) to draw. Open hand, fist, or two or three fingers lift the pen. Drawing starts after the point is steady for a moment, and stays off for half a second after an open hand, so opening your hand never leaves a stray line.
- **Reach box:** the green rectangle in the camera preview. Your fingertip inside it maps to the whole slide, so you do not have to stretch. It has the screen's shape and sits in the middle of the camera view (`REACH_W`, `REACH_CY` in `classroom.py`).
- **Next / previous slide, by finger count:** hold **two fingers** (index + middle, ring and pinky curled) for half a second for the **next** slide, or **three fingers** (all but the pinky) for the **previous** one. A "Hold for next slide" pill shows while you hold. It works anywhere in the frame, and it fires once per hold: drop the pose and hold again for another slide.
- **Or by swiping:** hold an **open hand** still until the "Swipe ready" pill shows (about 0.5 s), then swipe it left (next) or right (previous). Either way, a message confirms each change: "Next slide", or why nothing was sent ("No slideshow running: press F5 in PowerPoint" when the deck is only open for editing or in Protected View, "Click the slideshow to give it focus" when another window is in front). A hand that just moves around never changes slides. After a swipe there is a 1 s pause, and you hold again before the next one.
- **Slide keys are sent only to the PowerPoint slideshow window, and only while it is the focused window.** If it is not, nothing is sent and a message shows. Nothing is ever typed into another window.
- Start the app **before** you start the slideshow, then hide the preview (Ctrl+Alt+V) if you do not want it on the projector. Showing the preview takes focus once, so click the slideshow afterwards.

The overlay is one pixel shorter than the screen on purpose: a window that covers the monitor exactly makes Windows treat it as a full-screen app and take the taskbar off "always on top", so a maximized window hid the taskbar.

Limits: Windows and PowerPoint 2013 or later only; the overlay covers the **primary** screen only; Ctrl+Alt+letter hotkeys can clash with the AltGr key on some keyboard layouts (the app prints a message if a hotkey is already taken).

`tests/overlay_smoke.py` is a manual check (needs a running slideshow) that the overlay sits on top, is click-through and does not steal focus.

## Image processing around MediaPipe (`src/dip_extras.py`)

The hand detector is a neural network, so these steps go before and after it. Three keys in `air_canvas.py`:

| Key | What | Technique |
|-----|------|-----------|
| `h` | CLAHE (adaptive histogram equalization) on the lightness channel before the frame goes to the hand detector. The picture you see is not changed. MediaPipe mode only. | Ch 3 histogram processing |
| `t` | Shape snapping: when a stroke ends, a clean line, circle, ellipse, rectangle or polygon (3 to 8 corners) replaces it if the stroke is clearly one. A line within 5 degrees of horizontal or vertical becomes exactly so, a rectangle within 5 degrees of upright becomes axis-aligned, and a rounded-corner rectangle stays a rectangle. Press `t` **before** you start drawing; it does not touch a stroke already under way, or the eraser. | Ch 11 boundary description: chord distance, polygon approximation (`approxPolyDP`), minimum-area rectangle, least-squares circle and ellipse fits |
| `j` | Save the drawing as PNG and as JPEG at quality 90, 50 and 10 into `results/compress_<time>/`, and print file size and PSNR for each. | Ch 8 compression |

**Tuning shape snapping on your own strokes.** The snap thresholds are in `src/dip_extras.py` (`GAP`, `LINE`, `CIRCLE`, `POLY`, `AREA`) and are **not tuned on real strokes yet**. Record some, one shape at a time, with the index-finger gesture:

```powershell
python .\src\air_canvas.py --strokes circle      # draw 20-30 circles, then q
python .\src\air_canvas.py --strokes line
python .\src\air_canvas.py --strokes triangle
python .\src\air_canvas.py --strokes rectangle   # also: ellipse, pentagon, hexagon
python .\src\tune_snap.py                        # snap rate per shape + what each threshold sees
python .\src\tune_snap.py GAP=0.25 CIRCLE=0.15   # try other thresholds without editing anything
```

`--strokes <label>` saves every finished stroke (its points and the shape `snap_shape()` made of it) to `results/strokes_<label>_<time>.json`. It does not turn snapping on and does not change what you draw; press `t` as well if you want to see the snapping live. `tune_snap.py` scores each shape twice, with the first rule set (`snap_shape(points, basic=True)`: 3-4 corner polygons, circles, lines) as the before and the current rules as the now. It re-runs the strokes through the current thresholds, so run it again after changing one.

**Circles that do not close.** A hand-drawn circle usually has a hook where the pen went down or a tail where it came up, so its first and last points are far apart. Snapping looks for where the stroke closes on itself (`find_loop`) and uses only that loop; a hook or tail is cut off only if it is at least 10% of the stroke (`TRIM_MIN`) and the loop's ends are at least twice as close as the stroke's (otherwise a polygon would lose its first corner). In the scoring a circle stroke counts as right if it becomes a circle or an oval, since hand-drawn circles come out slightly oval.

**Status:** `CIRCLE` (0.08), `POLY_ERR` (0.07), `POLY_VS_CIRCLE` (0.65), `AREA` (0.75-1.4), `ELLIPSE` (0.10), `TAIL` (0.4) and `LINE_TAIL` (0.2) were set from recorded strokes: 14 circles, 11 lines, 18 triangles and 28 strokes drawn with snapping on, of which the 5 triangles, 1 oval, 2 lines and 1 scribble were used. The shape errors are trimmed means over the best 80% of the points (`ROBUST`), so a hook or tail does not spoil a fit, and a polygon corner on an edge shorter than 15% of the perimeter is dropped as a hook (`SHORT_EDGE`). The first tuning round, which loosened `CIRCLE` to 0.20, made triangles and scribbles come out as circles live; the live strokes showed why, and this round trades some circle snaps for fewer wrong ones. On the recorded strokes the correct snap rate is now 10/14 for circles (a circle or an oval counts), 2/11 for lines and 4/18 for triangles, and 3 of the 5 live triangles; the first rules gave 43%, 0% and 6% on the first three. There is no hold-out set (the strokes used to set the thresholds are the ones scored), so the rate on new strokes will be lower. A line is accepted if its straightest middle part is straight, as long as at most 20% of its length at each end is a hook; an "L" or a "Lambda" is not flattened into a line. `tune_snap.py` prints the before column with the current thresholds, so quote the figures above, not that column. `GAP`, `LINE`, `POLY`, `RECT_FILL`, `ELLIPSE_RATIO`, `ELLIPSE_MIN`, `AXIS_DEG`, `LOOP_MIN` and `TRIM_MIN` are still untuned guesses (no rectangle, ellipse, pentagon or hexagon strokes recorded yet). Many recorded triangles were drawn in pieces (one or two sides per stroke) or as 1-7 point fragments; one stroke at a time cannot snap those, and joining strokes by distance did not help on the recordings.

**Does CLAHE help?** `python src/eval_clahe.py --label room --seconds 15` runs the detector on the same frames raw and enhanced and appends the detection rates to `results/clahe_summary.csv`. `--dim 0.3` darkens the frames to mimic a dim room, and `--video file.mp4` uses a recording.
Measured on one recorded 56 s clip (1684 frames, which already has the skeleton and ink drawn on it, so absolute rates are inflated):

| Brightness | Hand found, raw | Hand found, CLAHE |
|------------|-----------------|-------------------|
| 100% | 59.5% | 61.1% |
| 30% | 40.5% | 52.9% |
| 15% | 9.6% | 9.7% |

CLAHE helps in a dim picture (+12 points at 30%) and does nothing in normal light or when the picture is almost black. This is one clip, not a benchmark; run `eval_clahe.py` with your own camera and room before you quote it.

## Folders

| Folder | Contents |
|--------|----------|
| `src/` | Scripts |
| `data/` | Saved marker colour range (`marker_hsv.json`) |
| `results/` | Saved drawings and evaluation CSVs |
| `report/` | Project notes |
| `tests/` | Self-checks that run without a webcam |

## Tests

The tests use fake camera frames, so no webcam is needed. They never touch `data/` or `results/`.

```bash
for t in tests/test_*.py; do venv/bin/python "$t" || break; done
```

## Troubleshooting

- **"Could not open camera 0"**: another script or app is using the webcam. Quit it and try again.
- **Only one colour is detected**: that is expected; the app tracks the saved marker colour only. Teach the new marker with `a` or `k` + click.
- **Nothing is tracked, or the line jumps around**: the colour range is wrong for your marker or lighting. In `air_canvas.py`, hold the marker up and press `a` (or `k` + click), or run `check_marker.py` again.
- **`a` learns the wrong object**: something bigger with a strong colour is in view. Move it away, hold the marker closer, or use `k` + click.
- **Background objects are tracked**: something behind you has the same colour. Narrow the range in `check_marker.py` or change the background.
- **Lines break when moving fast**: motion blur hides the marker. Move a little slower or add more light.

## Future work: writing and drawing with the marker

Next steps planned, so the marker can write text and draw clean shapes:

- **Write letters and words.** Store each stroke as a list of points. Recognise the written characters, for example with a small digit/letter classifier (trained on EMNIST) or OCR (Tesseract) on the saved canvas, and show the typed text.
- **Shape tools.** Turn a rough stroke into a clean straight line, rectangle or circle (`cv2.approxPolyDP`, a circle fit), so diagrams look neat.
- **Undo.** With strokes stored as point lists, undo removes the last stroke and redraws the rest.
- **Line width from distance.** Use the blob size to make lines thicker when the marker is closer.
- **Better red support.** Track red with two hue ranges (0-10 and 170-179) so it does not lose half of the marker.
- **Gestures.** More hand gestures, for example two fingers to pick a colour or a pinch to change line width.

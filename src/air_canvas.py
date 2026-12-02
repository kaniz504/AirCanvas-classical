"""Draw in the air with your bare index finger (MediaPipe hand tracking, no marker).
Run with --record [seconds] to save what the window shows to a video in results/ (default 60 s).
Run with --classical to track the hand with classical image processing only (classical_hand.py, no neural
network): keep your hand out of the picture for the first moments while it learns the background, and press b
to learn it again. v shows the intermediate pictures (skin, foreground, cleaned, hand).

Point with your index finger (at least one other finger curled) to draw. Open your hand or make a fist to lift the pen.
(--pinch = optional OK-sign gesture: thumb and index touching, the other three fingers straight out.)
Pick a colour or the eraser from the bar at the top: point at a box, or click it.
SPACE pause drawing, 1 sky blue, 2 pink, 3 butter yellow, 4 black, 5 white, e eraser,
+ / - smoothing strength, c clear, s save PNG to results/, q quit.
d show the live pinch number, --strokes <label> logs every finished stroke (points + what snap_shape made of it) to results/strokes_<label>_<time>.json
for tuning: run once per shape with --strokes circle / line / triangle / rectangle, then python src/tune_snap.py.
h CLAHE contrast boost before hand detection (MediaPipe mode), t snap finished strokes to a clean line /
circle / triangle / rectangle, j save the drawing as PNG and JPEG and print size + PSNR (dip_extras.py).
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import classical_hand as chand
import dip_extras as dx
import ui
from track_marker import CAM_INDEX, MAX_MISSES, pt, smooth

WINDOW = "Air Canvas"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
HAND_MODEL = Path(__file__).resolve().parent.parent / "data" / "hand_landmarker.task"
COLORS = {ord("1"): ("sky", (255, 220, 160)), ord("2"): ("pink", (200, 170, 255)),  # pastel inks (BGR order)
          ord("3"): ("butter", (160, 245, 255)), ord("4"): ("black", (0, 0, 0)),
          ord("5"): ("white", (255, 255, 255))}
ERASER = ("eraser", (0, 0, 0))
CAM_SIZE = (640, 480)  # asked from the camera; a camera that cannot do it keeps its own size
DETECT_W = 640  # hand detection runs on a copy this wide, so a sharper picture does not slow tracking
PEN_WIDTH, ERASER_WIDTH = 4, 40
TOOLS = [*COLORS.values(), ERASER]  # boxes in the on-screen bar, left to right
BAR_H = 60  # all pixel sizes below are for a 640-wide frame; main() scales them up for wider frames
JUMP = 120  # px: a fingertip leap bigger than this in one frame is a tracking glitch, not a stroke
DEAD_ZONE = 35  # px below the bar where the pen never draws, so a stroke cannot run into the bar
STRIP_H = 55  # height of the status pill area at the bottom
BOT_H = STRIP_H + 40  # the bottom layer also holds the toast above the pill
REC_FPS = 30  # frame rate of a --record video; frames are repeated or skipped so it plays in real time
# landmark index chains of the 21-point MediaPipe hand, drawn as the skeleton
CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [0, 17, 18, 19, 20], [5, 9, 13, 17]]
GESTURE = "point"  # pen-down gesture in MediaPipe mode: "point" (index out, another finger curled) or "pinch" (--pinch)
PINCH_ON, PINCH_OFF = 0.35, 0.4  # thumb-index distance / palm length: below ON the pen goes down, above OFF it lifts
PINCH_OTHERS = 1.05  # a pinch counts only with middle, ring and pinky straight (mean reach above this); curled fingers = a fist
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (tip, middle joint) of index, middle, ring, pinky


def tool_at(x, width):
    """Tool whose bar box contains x."""
    return TOOLS[min(int(x * len(TOOLS) / width), len(TOOLS) - 1)]


def visible(name, color):
    """Colour to draw cursors/accents in: black ink and the eraser would vanish, so show them white."""
    return (255, 255, 255) if name in ("eraser", "black") else color


def composite(frame, canvas, ink):
    """Ink pixels (mask > 0) replace the camera image, so black ink shows too; coloured ink also glows."""
    h, w = ink.shape
    # soft glow: blur a quarter-size copy of the ink, scale it back up and add it under the crisp strokes
    glow = cv2.GaussianBlur(cv2.resize(canvas, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), 3)
    out = cv2.addWeighted(frame, 1.0, cv2.resize(glow, (w, h)), 1.2, 0)
    cv2.copyTo(canvas, ink, out)
    return out


def make_hand_finder():
    import mediapipe as mp  # imported here so the tests can run without loading the model
    if not HAND_MODEL.exists():
        raise SystemExit(f"Missing {HAND_MODEL}. Download hand_landmarker.task from the MediaPipe model page.")
    vision = mp.tasks.vision
    opts = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
                                        running_mode=vision.RunningMode.VIDEO, num_hands=1)
    return vision.HandLandmarker.create_from_options(opts)


def detect(landmarker, frame, ts_ms):
    """The 21 hand landmarks as pixel (x, y) points, or None when no hand is seen."""
    import mediapipe as mp
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (DETECT_W, round(DETECT_W * h / w)), interpolation=cv2.INTER_AREA) if w > DETECT_W else frame
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
    if not res.hand_landmarks:
        return None
    return [(l.x * w, l.y * h) for l in res.hand_landmarks[0]]


def reach(lm):
    """Per finger (index, middle, ring, pinky): tip-to-wrist distance divided by middle-joint-to-wrist distance.
    About 1.4 when the finger is straight, under 1 when it is curled."""
    dist = lambda i: np.hypot(lm[i][0] - lm[0][0], lm[i][1] - lm[0][1])
    return [dist(t) / max(dist(m), 1e-6) for t, m in FINGERS]


def pinch_ratio(lm):
    """Thumb tip to index tip distance divided by palm length (wrist to middle knuckle): about 0.1-0.2 when they touch,
    about 1 with the hand open, so it does not depend on how far the hand is from the camera."""
    d = lambda a, b: np.hypot(lm[a][0] - lm[b][0], lm[a][1] - lm[b][1])
    return d(4, 8) / max(d(0, 9), 1e-6)


def others_out(lm):
    """Mean reach of the middle, ring and pinky fingers: about 1.3 when straight, 0.6-0.9 when curled."""
    return sum(reach(lm)[1:]) / 3


def is_pointing(lm):
    """Pen-down gesture: index finger out and at least one of the other three curled. So a peace sign or a
    loose point draws, while a fist (index curled) or a fully open hand lifts the pen."""
    r = reach(lm)
    return r[0] > 1.15 and not all(x >= 1.2 for x in r[1:])


def draw_hand(img, lm, accent, k=1.0):
    """Neon skeleton: soft wide glow under thin bright bones (polylines, so it never touches the ink lines).
    The index finger, the one being tracked, is thick and drawn in the ink colour."""
    pts = [np.array([pt(lm[i]) for i in c], np.int32) for c in CHAINS]
    xs, ys = [p[0] for p in lm], [p[1] for p in lm]
    m = int(15 * k)
    x0, y0 = max(int(min(xs)) - m, 0), max(int(min(ys)) - m, 0)
    x1, y1 = int(max(xs)) + m, int(max(ys)) + m
    roi = img[y0:y1, x0:x1]
    if roi.size:
        glow = roi.copy()
        cv2.polylines(glow, [q - (x0, y0) for q in pts], False, accent, round(9 * k), cv2.LINE_AA)
        cv2.addWeighted(glow, 0.3, roi, 0.7, 0, roi)
    cv2.polylines(img, pts, False, (255, 230, 120), round(2 * k), cv2.LINE_AA)
    cv2.polylines(img, [np.array([pt(lm[i]) for i in (5, 6, 7, 8)], np.int32)], False, accent, round(6 * k), cv2.LINE_AA)
    for p in lm:
        cv2.circle(img, pt(p), round(3 * k), (255, 255, 255), -1, cv2.LINE_AA)


def draw_classical(img, hand, accent, k=1.0):
    """Show what the classical pipeline found: the hand contour, its convex hull, the palm circle and the fingertips."""
    cv2.polylines(img, [hand.contour], True, (80, 255, 80), max(1, round(2 * k)), cv2.LINE_AA)
    cv2.polylines(img, [hand.hull.reshape(-1, 1, 2)], True, (255, 160, 60), max(1, round(k)), cv2.LINE_AA)
    cv2.circle(img, pt(hand.centre), round(hand.radius), (255, 255, 255), max(1, round(k)), cv2.LINE_AA)
    for tp in hand.tips:
        cv2.circle(img, pt(tp), round(6 * k), accent, -1, cv2.LINE_AA)


def open_recorder(w, h):
    """A video file in results/ for --record: mp4 if the codec is there, else MJPG avi. Returns (path, writer)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for ext, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG")):
        path = RESULTS_DIR / f"recording_{datetime.now():%Y%m%d_%H%M%S}{ext}"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), REC_FPS, (w, h))
        if writer.isOpened():
            return path, writer
    print("Could not start the recording: no video codec is available.")
    return None, None


def save(canvas, ink):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"canvas_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    cv2.imwrite(str(path), np.dstack([canvas, ink]))  # BGRA: transparent where there is no ink
    print(f"Saved {path}")


def open_camera():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {CAM_INDEX}. Close check_marker.py or other apps using it.")
    # MJPG at 640x480/30 is the fast mode on most webcams; a 1-frame buffer drops stale frames (less lag).
    # A camera that ignores a setting just keeps its default.
    for prop, val in [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, CAM_SIZE[0]),
                      (cv2.CAP_PROP_FRAME_HEIGHT, CAM_SIZE[1]), (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)]:
        cap.set(prop, val)
    return cap


def main():
    cap = open_camera()
    classical = "--classical" in sys.argv
    gesture = "pinch" if "--pinch" in sys.argv else GESTURE
    pinch_log = []  # (frame, pinch ratio, pen down) per frame while --record is on; saved next to the video
    show_ratio, ratio, others = False, None, None  # d key: show the live pinch number on screen
    pinch_on = False  # with hysteresis, so a pinch at the edge of the threshold does not flicker
    hand_finder = None if classical else make_hand_finder()
    cdet, learn_until, show_stages = chand.ClassicalHand(), 60, False  # learn the empty background for 60 frames

    latest = {}  # frame width, for the mouse callback
    clahe = snap = False  # h / t toggles
    label, stroke_log = None, []  # --strokes <label>: every finished stroke is kept for tune_snap.py
    if "--strokes" in sys.argv:
        i = sys.argv.index("--strokes") + 1
        label = sys.argv[i] if i < len(sys.argv) and not sys.argv[i].startswith("--") else "stroke"
    stroke, backup = [], None  # points of the stroke being drawn, and the canvas before it (for snapping)
    note, note_until = "", 0.0

    def on_click(event, x, y, flags, param):
        nonlocal name, color
        if event == cv2.EVENT_LBUTTONDOWN and "w" in latest and y < latest["bar_h"]:
            name, color = tool_at(x, latest["w"])

    cv2.namedWindow(WINDOW)  # fixed size, shown 1:1: a resizable window gets stretched, which blurs it
    cv2.setMouseCallback(WINDOW, on_click)

    canvas = ink = None
    alpha = 0.3
    name, color = COLORS[ord("1")]
    paused = False  # SPACE pauses drawing; otherwise the pointing gesture controls the pen
    prev_smooth = last = None  # last = previous drawn point; None means the next point starts a new stroke
    misses = frame_no = 0
    fps, t_prev = 0.0, time.perf_counter()
    fps_shown, fps_t = 0.0, 0.0  # FPS text is refreshed twice a second so the UI is not re-rendered every frame
    rec_seconds = None  # --record [seconds]
    if "--record" in sys.argv:
        try:
            rec_seconds = float(sys.argv[sys.argv.index("--record") + 1])
        except (IndexError, ValueError):
            rec_seconds = 60.0
    writer = rec_t0 = rec_path = None
    rec_n, saved_until = 0, 0.0
    layers = {}  # cached rendered UI layers: name -> (key, layer)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            k = max(1.0, frame.shape[1] / 640)  # scale for pixel sizes: bar, line widths, cursor, jump limit
            bar_h, bot_h = round(BAR_H * k), round(BOT_H * k)
            latest["w"], latest["bar_h"] = frame.shape[1], bar_h
            if canvas is None:
                print(f"Camera {frame.shape[1]}x{frame.shape[0]}")
                canvas = np.zeros_like(frame)
                ink = np.zeros(frame.shape[:2], np.uint8)
            frame_no += 1
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)  # smoothed frames per second
            t_prev = now
            if now - fps_t > 0.5:
                fps_shown, fps_t = fps, now
            if classical:
                learning = frame_no <= learn_until  # the first frames only build the background model
                if learning:
                    cdet.reset_background()  # keep only the latest frame: the camera starts dark and its exposure settles
                lm = cdet.process(frame)  # a Hand, or None
                lm = None if learning else lm
                tip = lm.tip if lm else None
                pointing = lm is not None and lm.count == 1 and not lm.in_face  # one finger out, not over the face = draw
            else:
                learning = False
                lm = detect(hand_finder, dx.enhance(frame) if clahe else frame, frame_no * 33)
                if gesture == "pinch":
                    ratio = pinch_ratio(lm) if lm else None
                    others = others_out(lm) if lm else None
                    pinch_on = ratio is not None and others >= PINCH_OTHERS and ratio < (PINCH_OFF if pinch_on else PINCH_ON)
                    tip = ((lm[4][0] + lm[8][0]) / 2, (lm[4][1] + lm[8][1]) / 2) if lm else None  # the pinch point
                    pointing = pinch_on
                else:
                    tip = lm[8] if lm else None  # landmark 8 = index fingertip
                    pointing = lm is not None and is_pointing(lm)
            drawing = pointing and not paused

            why, pos, jumped = "up", ("", ""), 0  # for the --record log: why a line was (not) drawn this frame
            if lm is None:
                why = "nohand"
                misses += 1
                if misses > MAX_MISSES:
                    prev_smooth = last = None
            else:
                misses = 0
                (draw_classical if classical else draw_hand)(frame, lm, visible(name, color), k)
                # alpha rises with speed: steady when the finger is slow, little lag when it moves fast
                speed = 0 if prev_smooth is None else np.hypot(tip[0] - prev_smooth[0], tip[1] - prev_smooth[1])
                if speed > JUMP * k:  # glitch: start a new stroke here instead of drawing a line across the screen
                    prev_smooth = last = None
                    speed = 0
                    jumped = 1
                sm = smooth(prev_smooth, tip, min(1.0, alpha + speed / (60 * k)))
                prev_smooth = sm
                pos = (round(sm[0]), round(sm[1]))
                if sm[1] < bar_h:
                    why = "bar"  # fingertip over the bar: pick a tool, never draw there
                    name, color = tool_at(sm[0], frame.shape[1])
                    last = None
                elif drawing and sm[1] >= bar_h + DEAD_ZONE * k:
                    why = "draw" if last is not None else "start"  # start = first point of a stroke, no line yet
                    if (snap or label) and name != "eraser" and (last is None or backup is not None):  # not for a stroke already under way when t was pressed
                        if last is None:
                            stroke, backup = [], (canvas.copy(), ink.copy())
                        stroke.append(sm)
                    if last is not None:
                        width = round((ERASER_WIDTH if name == "eraser" else PEN_WIDTH) * k)
                        cv2.line(canvas, pt(last), pt(sm), color, width)
                        cv2.polylines(ink, [np.array([pt(last), pt(sm)], np.int32)], False,
                                      0 if name == "eraser" else 255, width)
                    last = sm
                else:
                    why = "dead" if drawing else "up"  # dead = pen down but inside the zone below the bar
                    last = None  # pen up: the next stroke starts fresh
                # outer ring always, inner dot only while drawing; eraser cursor is white since black would be invisible
                dot = visible(name, color)
                pulse = int(3 * np.sin(frame_no * 0.35)) if drawing else 0
                cv2.circle(frame, pt(sm), round((16 + pulse) * k), dot, round(2 * k), cv2.LINE_AA)
                if drawing:
                    cv2.circle(frame, pt(sm), round(7 * k), dot, -1, cv2.LINE_AA)

            if rec_seconds is not None and gesture == "pinch" and not classical:
                pinch_log.append((frame_no, "" if ratio is None else round(ratio, 3), int(drawing), *pos, why, jumped,
                                  "" if others is None else round(others, 2)))
            if stroke and last is None:  # the stroke just ended: replace it by a clean shape if it is one
                shape = dx.snap_shape(stroke) if backup else None
                if label and backup:
                    stroke_log.append((stroke, shape))
                if shape and snap:
                    canvas[:], ink[:] = backup
                    width = round(PEN_WIDTH * k)
                    dx.draw_shape(canvas, shape, color, width)
                    dx.draw_shape(ink, shape, 255, width)
                    note, note_until = f"Snapped to {shape[0]}", now + 2
                stroke, backup = [], None
            out = composite(frame, canvas, ink)
            h, w = out.shape[:2]
            state, badge = (("PAUSED", (120, 120, 120)) if paused else ("DRAWING", (80, 180, 60)) if drawing
                            else ("PEN UP", (30, 140, 230)))  # badge colours are BGR
            if learning:
                toast = ("Learning the background - keep your hand out of the picture", (255, 200, 80))
            elif lm is None:
                toast = ("No hand found - show your hand" + (" (b = relearn the background)" if classical else ""), (60, 60, 230))
            elif classical and lm.in_face:
                toast = ("Hand is over the face area - move it aside to draw", (60, 200, 255))
            elif not pointing:
                toast = ("Hold out ONE finger to draw" if classical else
                         "Pinch thumb + index, other 3 fingers straight out (OK sign)" if gesture == "pinch" else
                         "Stick out your index finger (curl another) to draw", (60, 200, 255))
            elif frame_no < 240:  # key hints for the first few seconds
                toast = (ui.HINT, (170, 170, 170))
            else:
                toast = None
            # re-render a layer only when what it shows changes
            for lname, key, make in [("top", (w, name), lambda: ui.render_top(w, bar_h, TOOLS, name, k)),
                                     ("bot", (w, state, name, round(alpha, 2), int(fps_shown), toast),
                                      lambda: ui.render_bottom(w, bot_h, STRIP_H, state, badge, name,
                                                               visible(name, color), alpha, fps_shown, toast, k))]:
                if layers.get(lname, (None,))[0] != key:
                    layers[lname] = (key, make())
            ui.blend(out, layers["top"][1], 0)
            ui.blend(out, layers["bot"][1], h - bot_h)
            if rec_seconds is not None and (writer is not None or rec_t0 is None):
                if writer is None:  # first frame: open the file
                    rec_path, writer = open_recorder(w, h)
                    rec_t0 = now
                    if writer is None:
                        rec_seconds = None
                if writer is not None:
                    # repeat or skip frames so the video runs in real time whatever the loop speed is
                    for _ in range(max(int((now - rec_t0) * REC_FPS) + 1 - rec_n, 0)):
                        writer.write(out)
                        rec_n += 1
                    left = rec_seconds - (now - rec_t0)
                    if left <= 0:
                        writer.release()
                        writer = None
                        saved_until = now + 5
                        print(f"Saved recording: {rec_path}")
                    else:  # shown on screen only: the file was written above without it
                        cv2.circle(out, (w - 92, bar_h + 22), round(7 * k), (0, 0, 255), -1, cv2.LINE_AA)
                        cv2.putText(out, f"REC {int(left) // 60}:{int(left) % 60:02d}", (w - 78, bar_h + 28),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, (255, 255, 255), 1, cv2.LINE_AA)
            if show_ratio and gesture == "pinch":
                txt = "no hand" if ratio is None else f"pinch {ratio:.2f} (< {PINCH_ON} draws)  other fingers {others:.2f} (>= {PINCH_OTHERS} needed)"
                cv2.putText(out, txt, (10, bar_h + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (0, 255, 255), 2, cv2.LINE_AA)
            if now < note_until:
                cv2.putText(out, note, (10, bar_h + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, (255, 255, 255), 1, cv2.LINE_AA)
            if now < saved_until:
                cv2.putText(out, f"Saved: {rec_path.name}", (10, bar_h + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k,
                            (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, out)
            if classical and show_stages and cdet.stages:
                cv2.imshow("Stages", chand.montage(cdet.stages))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                paused = not paused
                last = None  # no jump line when drawing resumes
            elif key in COLORS:
                name, color = COLORS[key]
            elif key == ord("e"):
                name, color = ERASER
            elif key == ord("b") and classical:
                cdet.reset_background()
                learn_until = frame_no + 60
                last = None
            elif key == ord("v") and classical:
                show_stages = not show_stages
                if not show_stages:
                    cv2.destroyWindow("Stages")
            elif key == ord("c"):
                canvas[:] = 0
                ink[:] = 0
                stroke, backup = [], None
            elif key == ord("d"):
                show_ratio = not show_ratio
            elif key == ord("h"):
                clahe = not clahe and not classical  # classical mode has its own pipeline
                note, note_until = f"CLAHE {'on' if clahe else 'off'}" + (" (MediaPipe mode only)" if classical else ""), now + 2
            elif key == ord("t"):
                snap = not snap
                stroke, backup = [], None
                note, note_until = f"Shape snap {'on' if snap else 'off'}", now + 2
            elif key == ord("j"):
                dx.compression_report(canvas, ink, RESULTS_DIR)
                note, note_until = "Saved PNG + JPEG comparison in results/", now + 3
            elif key == ord("s"):
                save(canvas, ink)
            elif key in (ord("+"), ord("=")):
                alpha = min(1.0, alpha + 0.05)
            elif key == ord("-"):
                alpha = max(0.05, alpha - 0.05)
    finally:
        if writer is not None:  # the app was closed before the recording time was up: keep what was recorded
            writer.release()
            print(f"Saved recording: {rec_path}")
        if stroke_log:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            log_path = RESULTS_DIR / f"strokes_{label}_{datetime.now():%Y%m%d_%H%M%S}.json"
            log_path.write_text(json.dumps({"label": label, "strokes": [{"points": [[float(x), float(y)] for x, y in pts],
                                "shape": dx.shape_to_json(sh)} for pts, sh in stroke_log]}))
            print(f"Saved {len(stroke_log)} strokes: {log_path}")
        if pinch_log:
            log_path = RESULTS_DIR / f"pinch_{datetime.now():%Y%m%d_%H%M%S}.csv"
            rows = ["frame,ratio,pen_down,x,y,why,jump,others"] + [",".join(map(str, r)) for r in pinch_log]
            log_path.write_text(chr(10).join(rows))
            print(f"Saved pinch log: {log_path}")
        cap.release()
        cv2.destroyAllWindows()
        if hand_finder:
            hand_finder.close()


if __name__ == "__main__":
    main()

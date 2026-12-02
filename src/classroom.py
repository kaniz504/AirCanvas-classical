"""Classroom annotation mode (Windows): annotate a PowerPoint slideshow with your index finger.

An invisible click-through overlay sits on top of the slideshow. It starts DISARMED: nothing is drawn and
no slide changes until you arm it. The overlay never takes focus, so these are GLOBAL hotkeys (Ctrl+Alt+...):
  A arm / disarm     L laser pointer <-> ink     Z undo last stroke     C clear ink
  V show / hide the small camera preview     Q quit
  1 red  2 blue  3 green  4 yellow  5 black  6 white (pen colour; also switches to ink)     E eraser
Armed + laser: a glowing dot follows your index fingertip (no ink).
Armed + ink:   point (index out, another finger curled) to draw; open hand or fist lifts the pen.
Armed:         a small tool bar sits in the top-left corner (6 colours + eraser): hold your fingertip on a box for half
               a second to pick it (nothing is drawn while the fingertip is over the bar).
Armed + eraser: point to erase: every stroke the fingertip touches is removed (Z undoes only the last drawn stroke).
Armed:         slides: hold TWO fingers (index + middle) out for half a second for the next slide, THREE fingers
               for the previous one. Or: hold an OPEN hand still until "Swipe ready" shows, then swipe it left
               for the next slide,
               right for the previous one. (Hand just moving around never changes slides.)
Run with --debug to see live swipe numbers and write results/classroom_debug.csv (one row per frame).
Move your fingertip inside the "reach box" shown in the camera preview: it maps to the whole slide.
"""
import csv
import sys
import time
from collections import deque
from functools import lru_cache

import cv2
import numpy as np

import air_canvas as ac
import ppt
import ui
from overlay import Overlay
from track_marker import smooth

PREVIEW = "AirCanvas camera"
PREVIEW_W = 240  # px: the camera preview is kept small
COLORS = {"red": (40, 40, 255), "blue": (255, 110, 30), "green": (60, 190, 60), "yellow": (0, 215, 255),
          "black": (0, 0, 0), "white": (255, 255, 255)}  # BGR; hotkeys 1-6 in this order
HOT = {"arm": ord("A"), "mode": ord("L"), "undo": ord("Z"), "clear": ord("C"), "preview": ord("V"), "quit": ord("Q"),
       **{name: ord(str(i)) for i, name in enumerate(COLORS, 1)}, "erase": ord("E")}
INK = COLORS["red"]  # the default: stays readable on a washed-out projector
BAR_MARGIN, BAR_GAP, DWELL = 16, 6, 0.5  # tool bar: px from the corner, px between boxes; s a fingertip must rest on a box
ERASE_R = 30  # px: a stroke is erased when the fingertip comes within this distance of any of its points
REACH_W, REACH_CY = 0.6, 0.45  # reach box: share of the camera width, and its vertical centre
SWIPE_DU, SWIPE_WINDOW, SWIPE_COOLDOWN = 0.3, 0.9, 1.0  # swipe: box widths moved / within seconds / pause after one
HOLD, READY_FOR, STILL_DU = 0.5, 1.5, 0.12  # swipe is only live after an open hand is held still HOLD s, for READY_FOR s
GESTURE_HOLD = 0.5  # s: a finger-count pose (two fingers = next, three = previous) must be held this long
POINT_FRAMES, NO_DRAW_AFTER_OPEN = 3, 0.5  # drawing needs a steady point for this many frames, and is off this many s after an open hand
GRACE = 0.35  # s: a fast, blurred hand often drops out or reads as not open for a few frames mid-swipe; ride that out
JUMP_FRAC = 0.25  # a fingertip leap of more than this share of the screen width is a tracking glitch
ALPHA = 0.35  # base smoothing; rises with speed (see main)


def reach_box(fw, fh, sw, sh, width_frac=REACH_W, cy=REACH_CY):
    """The comfortable area in the camera frame (x0, y0, x1, y1) with the screen's aspect ratio."""
    w = fw * width_frac
    h = w * sh / sw
    if h > fh:
        h, w = fh, fh * sw / sh
    y0 = min(max(cy * fh - h / 2, 0), fh - h)
    return (fw - w) / 2, y0, (fw + w) / 2, y0 + h


def to_screen(p, box, sw, sh):
    """Map a camera point inside the reach box to the whole screen; points outside stick to the edge."""
    x0, y0, x1, y1 = box
    u = min(max((p[0] - x0) / (x1 - x0), 0), 1)
    v = min(max((p[1] - y0) / (y1 - y0), 0), 1)
    return u * (sw - 1), v * (sh - 1)


def premult(color, a):
    """BGR colour at alpha a (0-255) as a premultiplied BGRA pixel."""
    return (*(int(c) * a // 255 for c in color), a)


def bar_geometry(sh):
    """(x0, y0, box size, gap, boxes) of the tool bar in the top-left corner: the 6 colours, then the eraser."""
    return BAR_MARGIN, BAR_MARGIN, max(28, sh // 28), BAR_GAP, len(COLORS) + 1


def bar_hit(p, sh):
    """Index of the tool bar box under screen point p (0-5 colours, 6 eraser), or None. A few px around the bar count."""
    x0, y0, bs, gap, n = bar_geometry(sh)
    if not (x0 - 4 <= p[0] < x0 + n * (bs + gap) and y0 - 4 <= p[1] < y0 + bs + 4):
        return None
    return min(max(int((p[0] - x0) // (bs + gap)), 0), n - 1)


@lru_cache(maxsize=None)
def toolbar(sh, selected, hovered):
    """The tool bar as a blend_at() layer: a dark strip, one swatch per colour, an eraser box; the chosen tool has a
    thick white ring, the one under the fingertip a thin one."""
    x0, y0, bs, gap, n = bar_geometry(sh)
    w, h = n * (bs + gap) + gap, bs + 2 * gap
    img = np.zeros((h, w, 4), np.uint8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), premult((25, 25, 25), 150), -1)
    for i in range(n):
        bx, by = gap + i * (bs + gap), gap
        if i < len(COLORS):
            cv2.rectangle(img, (bx, by), (bx + bs, by + bs), premult(list(COLORS.values())[i], 255), -1)
            cv2.rectangle(img, (bx, by), (bx + bs, by + bs), premult((200, 200, 200), 255), 1)
        else:  # the eraser: a pale block with a slash through it
            cv2.rectangle(img, (bx, by), (bx + bs, by + bs), premult((225, 225, 225), 255), -1)
            cv2.line(img, (bx + 5, by + bs - 5), (bx + bs - 5, by + 5), premult((60, 60, 220), 255), 3, cv2.LINE_AA)
        if i == selected:
            cv2.rectangle(img, (bx - 3, by - 3), (bx + bs + 3, by + bs + 3), premult((0, 0, 0), 255), 5)
            cv2.rectangle(img, (bx - 3, by - 3), (bx + bs + 3, by + bs + 3), premult((255, 255, 255), 255), 3)
        elif i == hovered:
            cv2.rectangle(img, (bx - 2, by - 2), (bx + bs + 2, by + bs + 2), premult((255, 255, 255), 255), 2)
    return ui.from_premult(img)


def near(points, p, r):
    """True if p is within r of the stroke: of any point or of any line segment between two points (a fast stroke
    has points far apart, and the eraser must still catch the line between them)."""
    a = np.asarray(points, float)
    q = np.asarray(p, float)
    if len(a) == 1:
        return bool(np.hypot(*(a[0] - q)) <= r)
    d = a[1:] - a[:-1]
    t = np.clip(((q - a[:-1]) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    return bool(np.hypot(*(a[:-1] + d * t[:, None] - q).T).min() <= r)


class Strokes:
    """Ink as a list of strokes (point lists): that makes undo of the last stroke trivial."""

    def __init__(self):
        self.items, self.colors, self.active, self.version = [], [], False, 0  # colors: one per stroke (None = render() default)

    def add(self, p, color=None):
        if self.active:
            self.items[-1].append(p)
        else:
            self.items.append([p])
            self.colors.append(color)
            self.active = True
        self.version += 1

    def erase(self, p, r):
        """Remove every stroke that has a point within r of p. Returns how many were removed."""
        keep = [i for i, s in enumerate(self.items) if not near(s, p, r)]
        gone = len(self.items) - len(keep)
        if gone:
            self.items, self.colors = [self.items[i] for i in keep], [self.colors[i] for i in keep]
            self.version += 1
        self.active = False
        return gone

    def end(self):
        self.active = False

    def undo(self):
        if self.items:
            self.items.pop()
            self.colors.pop()
            self.version += 1
        self.active = False

    def clear(self):
        self.items, self.colors, self.active = [], [], False
        self.version += 1

    def render(self, w, h, color, width):
        """Premultiplied BGRA picture of all strokes: a soft wide halo under a solid core. Each stroke keeps its own
        colour; `color` is used for strokes added without one."""
        halo, core = np.zeros((h, w, 4), np.uint8), np.zeros((h, w, 4), np.uint8)
        for layer, a, wd in ((halo, 70, width * 3), (core, 255, width)):
            for s, sc in zip(self.items, self.colors):
                c = premult(sc or color, a)
                pts = np.array(s, np.int32)
                cv2.polylines(layer, [pts], False, c, wd, cv2.LINE_AA)
                cv2.circle(layer, (int(pts[0][0]), int(pts[0][1])), wd // 2, c, -1, cv2.LINE_AA)  # a single tap still leaves a dot
        cv2.copyTo(core, np.ascontiguousarray(core[..., 3]), halo)  # core over halo
        return halo


class Swipe:
    """A deliberate swipe: hold an open hand still (until ready), then sweep it sideways.
    A hand that merely moves across the frame, say towards the mouse, never gets ready first."""

    def __init__(self):
        self.hist, self.last = deque(), -1e9
        self.still_t = self.still_u = self.bad_since = None
        self.ready_until = -1e9
        self.du = 0.0  # sideways movement over the last SWIPE_WINDOW, in box widths (for --debug)

    def ready(self, t):
        return t <= self.ready_until

    def update(self, t, u, open_palm):
        """u: hand position in reach-box widths (None if no hand). Returns 'next' (swept left), 'prev' or None."""
        if not open_palm:
            # a few frames of "not open" or "no hand" happen mid-swipe (blur, the palm turning): keep the state
            # through GRACE seconds, and only then start over
            self.bad_since = t if self.bad_since is None else self.bad_since
            if t - self.bad_since > GRACE:
                self.hist.clear()
                self.still_t = None
                self.ready_until = -1e9
            return None
        self.bad_since = None
        if self.still_t is None or abs(u - self.still_u) > STILL_DU:
            self.still_t, self.still_u = t, u  # moved: start timing stillness again
        elif t - self.still_t >= HOLD:
            self.ready_until = t + READY_FOR  # held still long enough: the next sweep counts
        self.hist.append((t, u))
        while t - self.hist[0][0] > SWIPE_WINDOW:
            self.hist.popleft()
        t0, u0 = self.hist[0]
        self.du = u - u0
        if self.ready(t) and t - self.last >= SWIPE_COOLDOWN and t - t0 >= 0.1 and abs(u - u0) >= SWIPE_DU:
            self.last, self.ready_until = t, -1e9
            self.hist.clear()
            self.still_t = None
            return "next" if u < u0 else "prev"
        return None


class PoseHold:
    """Change slides by holding a finger pose: two fingers = next slide, three fingers = previous.
    Fires once per hold; the pose must change or be dropped before it can fire again."""

    def __init__(self):
        self.label, self.since, self.fired, self.last, self.gap = None, 0.0, False, -1e9, None

    def update(self, t, label, tracked):
        """label: 'next', 'prev' or None for the current hand pose; tracked: a hand is visible."""
        if not tracked:
            label = None
        if label is None and self.label is not None:
            self.gap = t if self.gap is None else self.gap
            if t - self.gap <= GRACE:  # a frame or two of blur or a half-read pose must not restart the hold
                return None
        else:
            self.gap = None
        if label != self.label:
            self.label, self.since, self.fired = label, t, False
        if label and not self.fired and t - self.since >= GESTURE_HOLD and t - self.last >= SWIPE_COOLDOWN:
            self.fired, self.last = True, t
            return label
        return None


def finger_gesture(lm):
    """'next' for two fingers out (index + middle, ring and pinky curled), 'prev' for three (all but the pinky)."""
    r = ac.reach(lm)
    out, curled = [x >= 1.2 for x in r], [x < 1.1 for x in r]  # in between: not sure, so neither
    if out[0] and out[1] and curled[2] and curled[3]:
        return "next"
    if out[0] and out[1] and out[2] and curled[3]:
        return "prev"
    return None


def is_open_palm(lm):
    """All four fingers at least mostly straight (reach 1.1+): a natural, relaxed open hand counts."""
    return all(r >= 1.1 for r in ac.reach(lm))


def navigate(action):
    """Send the slide key to PowerPoint. Returns the message to show: what happened, or why nothing was sent."""
    if ppt.send_key(ppt.slideshow_focused(), ppt.VK_RIGHT if action == "next" else ppt.VK_LEFT):
        return "Next slide" if action == "next" else "Previous slide"
    return "Click the slideshow to give it focus" if ppt.find_slideshow() else "No slideshow running: press F5 in PowerPoint"


@lru_cache(maxsize=None)
def cursor_sprite(color, kind):
    """Cursor as a blend_at() layer. 'laser' glowing dot, 'ring' pen up, 'dot' pen down."""
    r = 34
    img = np.zeros((2 * r + 1, 2 * r + 1, 4), np.uint8)
    c = (r, r)
    if kind == "laser":
        for rad, a in ((30, 40), (22, 90), (14, 170)):
            cv2.circle(img, c, rad, premult(color, a), -1, cv2.LINE_AA)
        cv2.circle(img, c, 5, (255, 255, 255, 255), -1, cv2.LINE_AA)
    elif kind in ("erase", "erasing"):  # the eraser: a ring of the erase radius (filled faintly while erasing)
        if kind == "erasing":
            cv2.circle(img, c, ERASE_R, (60, 60, 60, 60), -1, cv2.LINE_AA)
        cv2.circle(img, c, ERASE_R, (0, 0, 0, 255), 5, cv2.LINE_AA)
        cv2.circle(img, c, ERASE_R, (255, 255, 255, 255), 2, cv2.LINE_AA)
    elif kind == "ring":
        cv2.circle(img, c, 16, premult(color, 255), 3, cv2.LINE_AA)
    else:
        cv2.circle(img, c, 20, premult(color, 70), -1, cv2.LINE_AA)
        cv2.circle(img, c, 9, premult(color, 255), -1, cv2.LINE_AA)
    return ui.from_premult(img)


@lru_cache(maxsize=None)
def pill(text, dot):
    return ui.render_pill(text, dot)


def main():
    ov = Overlay()
    sw, sh = ov.w, ov.h
    ids = {}
    for i, (name, vk) in enumerate(HOT.items(), 1):
        if ov.add_hotkey(i, vk):
            ids[i] = name
        else:
            print(f"Ctrl+Alt+{chr(vk)} is already used by another program: '{name}' is unavailable.")
    cap = ac.open_camera()
    finder = ac.make_hand_finder()
    strokes, swipe, pose = Strokes(), Swipe(), PoseHold()
    point_frames, no_draw_until = 0, 0.0
    armed, ink_mode, show_preview = False, False, True
    color, color_name, eraser = INK, "red", False  # pen colour (hotkeys 1-6) and the eraser (E)
    hover, hover_since, hover_done = None, 0.0, False  # tool bar box under the fingertip, since when, and whether it was picked
    prev = None  # last smoothed fingertip, in screen pixels
    toast, toast_until = "", 0.0
    ink_layer, ink_version, ink_w = None, -1, max(4, sh // 120)
    frame_no, last_raise, running = 0, 0.0, True
    debug, rows, dbg_text = "--debug" in sys.argv, [], ""
    print(__doc__)
    try:
        while running:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror: moving right moves right
            fh, fw = frame.shape[:2]
            box = reach_box(fw, fh, sw, sh)
            now = time.perf_counter()
            frame_no += 1

            for hid in ov.pump():
                act = ids.get(hid)
                if act == "arm":
                    armed = not armed
                    strokes.end(); prev = None
                elif act == "mode":
                    ink_mode = not ink_mode
                    strokes.end()
                elif act in COLORS:
                    color, color_name, eraser, ink_mode = COLORS[act], act, False, True
                    strokes.end()
                elif act == "erase":
                    eraser, ink_mode = True, True
                    strokes.end()
                elif act == "undo":
                    strokes.undo()
                elif act == "clear":
                    strokes.clear()
                elif act == "preview":
                    show_preview = not show_preview
                    if not show_preview:
                        cv2.destroyWindow(PREVIEW)
                elif act == "quit":
                    running = False

            # While the preview is open the hand is tracked even when disarmed, so you can see it is found and
            # where the reach box is. Only when armed does it act. Preview closed and disarmed: idle, saves CPU.
            seen = ac.detect(finder, frame, frame_no * 33) if armed or show_preview else None
            lm = seen if armed else None
            cursor, op, u, action = None, False, None, None
            if lm:
                sx, sy = to_screen(lm[8], box, sw, sh)  # landmark 8 = index fingertip
                speed = 0 if prev is None else float(np.hypot(sx - prev[0], sy - prev[1]))
                if speed > JUMP_FRAC * sw:  # glitch: start a new stroke here, never a line across the slide
                    prev, speed = None, 0
                    strokes.end()
                sm = smooth(prev, (sx, sy), min(1.0, ALPHA + speed / (0.094 * sw)))  # steady slow, quick when fast
                prev = sm
                op, u = is_open_palm(lm), (lm[9][0] - box[0]) / (box[2] - box[0])
                gest = finger_gesture(lm)
                if op or gest:  # opening the hand or raising a second finger passes through "pointing": never draw then
                    no_draw_until = now + NO_DRAW_AFTER_OPEN
                point_frames = point_frames + 1 if ac.is_pointing(lm) and not op and not gest else 0
                box_i = bar_hit(sm, sh)
                if box_i is None:
                    hover = None
                else:  # over the tool bar: pick after DWELL seconds, and never draw or erase here
                    if box_i != hover:
                        hover, hover_since, hover_done = box_i, now, False
                    elif not hover_done and now - hover_since >= DWELL:
                        hover_done = True
                        if box_i < len(COLORS):
                            color_name = list(COLORS)[box_i]
                            color, eraser = COLORS[color_name], False
                        else:
                            eraser = True
                        ink_mode = True
                        toast, toast_until = "Eraser" if eraser else f"Ink: {color_name}", now + 1.5
                drawing = ink_mode and point_frames >= POINT_FRAMES and now >= no_draw_until and box_i is None
                if drawing and eraser:
                    strokes.erase(sm, ERASE_R)
                elif drawing:
                    strokes.add(sm, color)
                else:
                    strokes.end()
                cursor = (sm, ("laser" if not ink_mode else ("erasing" if drawing else "erase") if eraser
                               else "dot" if drawing else "ring"))
                action = swipe.update(now, u, op)
                action = pose.update(now, gest, True) or action
                if action:
                    toast, toast_until = navigate(action), now + 2.5
            else:
                strokes.end(); prev = None; point_frames = 0; hover = None
                swipe.update(now, None, False)
                pose.update(now, None, False)

            if debug and armed:
                rows.append((round(now, 3), lm is not None, op, "" if u is None else round(u, 3), swipe.ready(now),
                             round(swipe.du, 3), action or "", round(min(ac.reach(lm)), 2) if lm else ""))
                dbg_text = (f"hand {'Y' if lm else '-'} open {'Y' if op else '-'}  u {u:+.2f}  move {swipe.du:+.2f}/{SWIPE_DU}"
                            f"  {'READY' if swipe.ready(now) else 'not ready'}") if lm else "no hand"
            if strokes.version != ink_version:
                ink_layer, ink_version = strokes.render(sw, sh, INK, ink_w), strokes.version
            out = ink_layer.copy()
            if cursor:
                (cx, cy), kind = cursor
                ui.blend_at(out, cursor_sprite(color, kind), cx - 34, cy - 34)
            if armed:
                sel = len(COLORS) if eraser else list(COLORS).index(color_name)
                ui.blend_at(out, toolbar(sh, sel if ink_mode else -1, hover), BAR_MARGIN - BAR_GAP, BAR_MARGIN - BAR_GAP)
            tool = "LASER" if not ink_mode else "ERASER" if eraser else f"INK {color_name}"
            state = pill(f"ARMED · {tool}", (100, 220, 120)) if armed else pill("", (150, 150, 150))
            ui.blend_at(out, state, sw - state[0].shape[1] - 16, 16)
            if now < toast_until:
                t = pill(toast, (60, 200, 255))
                ui.blend_at(out, t, sw - t[0].shape[1] - 16, 56)
            if debug and armed:
                d = pill(dbg_text, (255, 255, 255))
                ui.blend_at(out, d, sw - d[0].shape[1] - 16, 136)
            if armed and pose.label and not pose.fired:
                t = pill(f"Hold for {'next' if pose.label == 'next' else 'previous'} slide", (255, 200, 80))
                ui.blend_at(out, t, sw - t[0].shape[1] - 16, 96)
            elif armed and swipe.ready(now):
                t = pill("Swipe ready", (255, 200, 80))
                ui.blend_at(out, t, sw - t[0].shape[1] - 16, 96)
            ov.update(out)
            if now - last_raise > 2:
                ov.raise_topmost(); last_raise = now

            if show_preview:
                s = PREVIEW_W / fw
                small = cv2.resize(frame, (PREVIEW_W, round(fh * s)), interpolation=cv2.INTER_AREA)
                cv2.rectangle(small, (round(box[0] * s), round(box[1] * s)), (round(box[2] * s), round(box[3] * s)),
                              (120, 255, 120) if armed else (160, 160, 160), 1)
                for p in seen or []:
                    cv2.circle(small, (round(p[0] * s), round(p[1] * s)), 2, (255, 255, 255), -1)
                status = ("ARMED" if armed else "OFF - Ctrl+Alt+A to arm") + ("" if seen else " - no hand")
                cv2.putText(small, status, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (120, 255, 120) if armed and seen else (80, 180, 255) if seen else (80, 80, 255), 1, cv2.LINE_AA)
                cv2.imshow(PREVIEW, small)
                if frame_no == 1:
                    cv2.moveWindow(PREVIEW, 20, sh - small.shape[0] - 60)
                cv2.waitKey(1)
    finally:
        if rows:
            path = ac.RESULTS_DIR / "classroom_debug.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "hand", "open", "u", "ready", "move", "swipe", "min_reach"])
                w.writerows(rows)
            print(f"Wrote {path}")
        cap.release()
        cv2.destroyAllWindows()
        finder.close()
        ov.close()


if __name__ == "__main__":
    main()

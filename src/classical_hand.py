"""Hand and fingertip detection with classical digital image processing only (no neural network).

Every step is a technique from Gonzalez & Woods, Digital Image Processing, 4th edition:
  1. Gaussian blur                                  Ch 3  smoothing (lowpass) spatial filter
  2. BGR -> YCrCb, skin thresholding on Cr and Cb   Ch 6  colour models, colour in segmentation
  3. Median filter on the binary skin mask          Ch 3  order-statistic (nonlinear) filter
  4. Background model of the SKIN MASK, subtraction Ch 10 the use of motion in segmentation
  5. Opening, then closing, of the binary mask      Ch 9  morphology
  6. Largest connected component touching the edge  Ch 10 / Ch 2 pixel connectivity
  7. Contour, convex hull, distance transform       Ch 11 boundary and region descriptors
  8. Fingers = separate far peaks of the hull       Ch 11 feature extraction
  9. Gesture label from the finger count            Ch 12 (a simple rule, not a trained classifier)

Two things were tried and dropped, both measured on a real webcam clip scored against MediaPipe:
  * Background subtraction on BRIGHTNESS (with gamma, then Otsu on the difference): a hand is often about as bright as
    the room behind it, so its foreground came out patchy, the hand fell apart into pieces too small to accept, and the
    face-sized blob won instead (correct hand found in 4% of frames). Equalising the histogram per frame was worse: it
    moves the whole brightness mapping when a bright hand enters. Skin colour on its own segments the hand cleanly, so
    the background model is kept on the skin mask instead (correct in 79% of frames).
  * Picking the largest skin blob: a moved head or a shoulder wins. A real hand almost always reaches the edge of the
    picture with its forearm (96% of true hands, 55% of false ones), so the blob must touch the edge.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

CR_RANGE, CB_RANGE = (133, 173), (77, 127)  # classic skin box in YCrCb (Cr, Cb); Y is ignored so brightness matters little
BG_ALPHA = 0.02  # how fast the skin-mask background follows the scene where no new skin appeared
BG_ALPHA_FG = 0.003  # ... and where new skin appeared: slowly, so a head that moved is absorbed within ~15 s instead of
                     # staying "hand" for ever, while a hand held still for a few seconds stays visible
SCENE_CHANGE = 0.35  # if this much of the picture is new skin, the camera or scene changed: relearn the background
MIN_AREA_FRAC = 0.012  # a hand blob must cover at least this share of the frame
FINGER_RATIO = 1.7  # a hull point is a fingertip candidate when it is this many palm radii from the palm centre
FINGER_GAP_DEG = 22  # candidates closer than this in angle belong to the same finger
REL_LEN = 0.6  # a finger must reach at least this share of the longest finger: thumbs and knuckle bumps do not count
FACE_MARGIN = 15  # px: the keep-out zone around the static skin (the face), a little wider than the skin itself
FACE_REL_AREA = 0.4  # a static skin blob is the face if it is at least this share of the biggest one
FORWARD_COS = -0.17  # a fingertip lies ahead of the palm: within ~100 degrees of the arm's direction (the forearm is behind)
GESTURES = {0: "fist", 1: "point", 2: "two", 3: "three"}  # anything with more fingers: "open"


@dataclass
class Hand:
    tip: tuple          # the farthest fingertip (x, y); for one finger this is the fingertip
    count: int          # number of fingers held out (the thumb counts)
    gesture: str
    centre: tuple       # palm centre (x, y)
    radius: float       # palm radius in px
    contour: np.ndarray
    hull: np.ndarray
    tips: list = field(default_factory=list)
    in_face: bool = False  # the fingertip is over the static skin (the face): colour cannot separate hand from face there


class ClassicalHand:
    def __init__(self):
        self.bg = None  # float32 running average of the skin mask: ~1 where skin is always there (the face), ~0 elsewhere
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self.stages = {}  # intermediate pictures, for the demo montage

    def reset_background(self):
        """Forget the background: call with your hand out of the picture."""
        self.bg = None

    def segment(self, frame):
        """Steps 1-5: a clean binary mask of the skin-coloured regions that are new (not part of the background)."""
        blur = cv2.GaussianBlur(frame, (5, 5), 0)                                     # Ch 3: lowpass filter
        _, cr, cb = cv2.split(cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb))                # Ch 6: colour model
        skin = cv2.inRange(cr, CR_RANGE[0], CR_RANGE[1]) & cv2.inRange(cb, CB_RANGE[0], CB_RANGE[1])  # Ch 6 / 10
        skin = cv2.medianBlur(skin, 5)                                                # Ch 3: median filter on the mask
        now = (skin > 0).astype(np.float32)
        if self.bg is None:
            self.bg = now.copy()
        fg = ((skin > 0) & (self.bg < 0.5)).astype(np.uint8) * 255                    # Ch 10: skin that is not background
        if fg.mean() > 255 * SCENE_CHANGE:  # a lot of new skin at once: the scene changed (camera moved), relearn it
            self.bg = now.copy()
            fg[:] = 0
        cv2.accumulateWeighted(now, self.bg, BG_ALPHA, mask=cv2.bitwise_not(fg))      # follow the scene
        cv2.accumulateWeighted(now, self.bg, BG_ALPHA_FG, mask=fg)                    # absorb new static skin slowly
        mask = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)                      # Ch 9: remove specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)                  # Ch 9: fill small holes
        self.stages = {"skin": skin, "foreground": fg, "cleaned": mask}
        return mask

    def process(self, frame):
        """The Hand in this frame, or None."""
        h, w = frame.shape[:2]
        mask = self.segment(frame)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)  # Ch 10: connected components
        if n < 2:
            return None
        # the biggest blob that reaches the edge of the picture (the forearm): a head or a shoulder usually does not
        best = None
        for i in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
            x, y, bw, bh, area = stats[i]
            if area < MIN_AREA_FRAC * w * h:
                break
            if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
                best = int(i)
                break
        if best is None:
            return None
        big = best
        blob = (labels == big).astype(np.uint8) * 255
        self.stages["hand"] = blob
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # Ch 11: boundary
        contour = max(contours, key=cv2.contourArea)
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)                            # Ch 11: region descriptor
        _, radius, _, centre = cv2.minMaxLoc(dist)                                    # palm = the biggest inscribed circle
        hull = cv2.convexHull(contour)[:, 0, :]
        tips, ahead = self._fingertips(hull, contour[:, 0, :], centre, radius, w, h)
        if not tips:
            tip = max(map(tuple, hull), key=lambda p: np.hypot(p[0] - centre[0], p[1] - centre[1]))
            count = 0
        else:
            # the pointing fingertip is the one farthest AHEAD along the arm, not merely farthest from the palm: a bump
            # at the side (the edge of a face the hand is in front of) is far from the palm but not ahead of it
            if ahead is None:
                score = lambda p: np.hypot(p[0] - centre[0], p[1] - centre[1])
            else:
                score = lambda p: (p[0] - centre[0]) * ahead[0] + (p[1] - centre[1]) * ahead[1]
            tip = max(tips, key=score)
            count = len(tips)
        # Static skin (the face) is the keep-out zone. A fingertip over it cannot be told apart from the face by colour,
        # so the pen should not act there; the caller lifts the pen instead of drawing on the face.
        # Only the biggest static skin blobs are the face: a skin-coloured cloth or mirror behind you is not a no-draw zone.
        n, lab, st, _ = cv2.connectedComponentsWithStats((self.bg >= 0.5).astype(np.uint8), connectivity=8)
        big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= FACE_REL_AREA * st[1:, cv2.CC_STAT_AREA].max()] if n > 1 else []
        face = cv2.dilate(np.isin(lab, big).astype(np.uint8), np.ones((FACE_MARGIN * 2 + 1,) * 2, np.uint8))
        in_face = bool(face[int(np.clip(tip[1], 0, h - 1)), int(np.clip(tip[0], 0, w - 1))])
        return Hand(tuple(map(float, tip)), count, GESTURES.get(count, "open"), centre, float(radius), contour, hull, tips, in_face)

    @staticmethod
    def _fingertips(hull, contour, centre, radius, w, h):
        """Hull points far from the palm, grouped by angle: one fingertip per group (Ch 11). The forearm is not a
        finger: its points on the picture border are skipped, and so is everything behind the palm. "Ahead" is the
        direction from where the arm leaves the picture (the contour points on the border) to the palm centre."""
        d = np.hypot(hull[:, 0] - centre[0], hull[:, 1] - centre[1])
        edge = 3
        ok = (d > FINGER_RATIO * radius) & (hull[:, 0] > edge) & (hull[:, 0] < w - 1 - edge) \
            & (hull[:, 1] > edge) & (hull[:, 1] < h - 1 - edge)
        ahead = None
        on_border = (contour[:, 0] <= edge) | (contour[:, 0] >= w - 1 - edge) | (contour[:, 1] <= edge) | (contour[:, 1] >= h - 1 - edge)
        if on_border.any():
            arm = contour[on_border].mean(axis=0)  # where the forearm leaves the picture
            ahead = np.array([centre[0] - arm[0], centre[1] - arm[1]])
            if np.hypot(*ahead) > 1:
                ahead /= np.hypot(*ahead)
                rel = hull - np.array(centre)
                ok &= (rel @ ahead) / np.maximum(np.hypot(rel[:, 0], rel[:, 1]), 1e-6) > FORWARD_COS
        cand = hull[ok]
        if len(cand) == 0:
            return [], ahead
        ang = np.degrees(np.arctan2(cand[:, 1] - centre[1], cand[:, 0] - centre[0])) % 360
        order = np.argsort(ang)
        cand, ang = cand[order], ang[order]
        groups, cur = [], [0]
        for i in range(1, len(cand)):
            if ang[i] - ang[i - 1] <= FINGER_GAP_DEG:
                cur.append(i)
            else:
                groups.append(cur)
                cur = [i]
        groups.append(cur)
        if len(groups) > 1 and ang[0] + 360 - ang[-1] <= FINGER_GAP_DEG:  # the first and last groups wrap around 0 degrees
            groups[0] = groups.pop() + groups[0]
        far = lambda g: max(g, key=lambda i: np.hypot(cand[i][0] - centre[0], cand[i][1] - centre[1]))
        tips = [tuple(cand[far(g)]) for g in groups]
        length = [np.hypot(t[0] - centre[0], t[1] - centre[1]) for t in tips]
        return [t for t, n in zip(tips, length) if n >= REL_LEN * max(length)], ahead


def montage(stages, size=(213, 160)):
    """The intermediate pictures side by side, labelled, for the demo window and the report."""
    tiles = []
    for name in ("skin", "foreground", "cleaned", "hand"):
        img = cv2.resize(stages.get(name, np.zeros((10, 10), np.uint8)), size, interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.putText(img, name, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    return cv2.vconcat([cv2.hconcat(tiles[:2]), cv2.hconcat(tiles[2:])])

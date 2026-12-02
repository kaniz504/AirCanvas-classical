"""Hand and fingertip detection from the hand's SHAPE (edge structure), not its colour. Run with air_canvas.py --structure.

Colour is never used: the picture is turned to grey, so a hand in front of a face is no harder than a hand in front of a
wall. What is used is the pattern of edge directions, as in Gonzalez & Woods, Digital Image Processing, 4th edition:
  1. Grey image, gradients, a Histogram of Oriented Gradients (HOG) per 64x64 window   Ch 3 gradients, Ch 11 descriptors
  2. A linear SVM scores every window: hand or not (sliding window over an image pyramid)    Ch 12 pattern classification
  3. A second linear SVM on the same HOG vector: is the hand pointing (one finger out)?      Ch 12
  4. A linear (ridge) regression from the HOG vector to the fingertip position in the box    Ch 12
The three models are trained by train_structure.py on clips of this camera, labelled with MediaPipe, and stored in
data/hand_model.npz. Classification itself needs only OpenCV and numpy.
"""
from pathlib import Path

import cv2
import numpy as np

from classical_hand import Hand

MODEL = Path(__file__).resolve().parent.parent / "data" / "hand_model.npz"
WIN = 64                 # the HOG window: a hand box is squeezed to 64x64
SCALE = 0.5              # detect on a half-size grey picture: faster, and a hand is still 50 to 150 px wide
HIT = 0.0                # SVM score a window needs to count as a hand (tuned on held-out frames, see README)
FINE = 128               # pointing and fingertip look at the box in more detail: a finger is only a few pixels at 64x64
hog = cv2.HOGDescriptor((WIN, WIN), (16, 16), (8, 8), (8, 8), 9)
hog_fine = cv2.HOGDescriptor((FINE, FINE), (16, 16), (8, 8), (8, 8), 9)


def grey(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def features(gray, cx, cy, side, fine=False):
    """The HOG vector of the square of the given side centred on (cx, cy); the part outside the picture is replicated."""
    patch = cv2.getRectSubPix(gray, (max(int(round(side)), 8),) * 2, (float(cx), float(cy)))
    n = FINE if fine else WIN
    return (hog_fine if fine else hog).compute(cv2.resize(patch, (n, n), interpolation=cv2.INTER_AREA)).ravel()


class StructureHand:
    """Same interface as ClassicalHand: process(frame) gives a Hand or None."""

    def __init__(self, hit=None):
        if not MODEL.exists():
            raise SystemExit(f"Missing {MODEL}. Run train_structure.py first (see the README).")
        m = np.load(MODEL)
        self.det = cv2.HOGDescriptor((WIN, WIN), (16, 16), (8, 8), (8, 8), 9)
        self.det.setSVMDetector(np.append(m["det_w"], m["det_b"]).astype(np.float32))
        self.ptr_w, self.ptr_b = m["ptr_w"], float(m["ptr_b"])
        self.tip_w, self.tip_b = m["tip_w"], m["tip_b"]
        self.hit = HIT if hit is None else hit
        self.stages = {}  # kept so air_canvas.py can treat both finders alike

    def reset_background(self):  # no background model here
        pass

    def process(self, frame):
        g = grey(frame)
        small = cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        rects, weights = self.det.detectMultiScale(small, hitThreshold=self.hit, winStride=(8, 8), padding=(0, 0), scale=1.1)
        if len(rects) == 0:
            return None
        x, y, w, h = rects[int(np.argmax(np.ravel(weights)))] / SCALE  # the strongest window
        cx, cy, side = x + w / 2, y + h / 2, max(w, h)
        f = features(g, cx, cy, side, fine=True)
        pointing = float(f @ self.ptr_w + self.ptr_b) > 0
        dx, dy = f @ self.tip_w + self.tip_b
        tip = (float(np.clip(cx + dx * side, 0, frame.shape[1] - 1)), float(np.clip(cy + dy * side, 0, frame.shape[0] - 1)))
        box = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).astype(np.int32)
        return Hand(tip if pointing else (cx, cy), 1 if pointing else 2, "point" if pointing else "other",
                    (cx, cy), side / 2, box.reshape(-1, 1, 2), box, [tip] if pointing else [])

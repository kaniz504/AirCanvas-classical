"""Train the shape-based hand model (structure_hand.py) from a video of your own camera.

    python src/train_structure.py clip1.avi [clip2.avi ...] [--hold-out-seconds 12]

MediaPipe is only the teacher here: it labels where the hand box, the fingertip and the pointing flag are in each frame.
The model that comes out (data/hand_model.npz) never sees colour and never runs MediaPipe. The last seconds of the last clip are
kept out of training and used to report how it does on frames it has not seen. Needs scikit-learn (training only).
"""
import itertools
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

import air_canvas as ac
import structure_hand as sh

FPS = 30
ROUNDS = 4        # detector training rounds: random negatives first, then three rounds of its own false detections
JITTER = 4        # shifted and rescaled copies of every labelled hand box: the detector's window is never exactly on the hand
rng = np.random.default_rng(0)


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield cv2.flip(f, 1)  # the app shows a mirrored picture, so train on the mirrored one


def label(path):
    """Per frame, a list of hands: box (cx, cy, side), fingertip (x, y) and whether it is pointing. Cached next to the clip."""
    cache = Path(path).with_suffix(".labels.pkl")
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    import mediapipe as mp
    vision = mp.tasks.vision
    opts = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ac.HAND_MODEL)),
                                        running_mode=vision.RunningMode.VIDEO, num_hands=2)
    lmk = vision.HandLandmarker.create_from_options(opts)
    out = []
    for i, f in enumerate(read_frames(path)):
        h, w = f.shape[:2]
        res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), (i + 1) * 33)
        hands = []
        for hl in res.hand_landmarks:
            lm = [(l.x * w, l.y * h) for l in hl]
            xs, ys = [p[0] for p in lm], [p[1] for p in lm]
            hands.append(dict(box=((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, 1.3 * max(max(xs) - min(xs), max(ys) - min(ys))),
                              tip=lm[8], pointing=bool(ac.is_pointing(lm))))
        out.append(hands)
    pickle.dump(out, open(cache, "wb"))
    return out


def iou(a, b):
    """Overlap of two squares (cx, cy, side)."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[2] / 2, a[0] + a[2] / 2, a[1] + a[2] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[2] / 2, b[0] + b[2] / 2, b[1] + b[2] / 2
    iw, ih = max(min(ax1, bx1) - max(ax0, bx0), 0), max(min(ay1, by1) - max(ay0, by0), 0)
    return iw * ih / (a[2] ** 2 + b[2] ** 2 - iw * ih)


def stream(clips):
    """(grey frame, labelled hands) over all clips, read one frame at a time so a long clip does not fill the memory."""
    for path in clips:
        for f, hands in zip(read_frames(path), label(path)):
            yield sh.grey(f), hands


def build(pairs):
    """Feature vectors: positives (jittered hand boxes, with pointing flag and tip target), negatives (random squares)."""
    pos, fine, ptr, tip_x, tip_y, neg = [], [], [], [], [], []
    for g, hands in pairs:
        h, w = g.shape[:2]
        for flip in (False, True):
            gg = cv2.flip(g, 1) if flip else g
            for hd in hands:
                cx, cy, s = hd["box"]
                tx, ty = hd["tip"]
                if flip:
                    cx, tx = w - cx, w - tx
                for _ in range(JITTER):
                    jx, jy, js = cx + rng.uniform(-.1, .1) * s, cy + rng.uniform(-.1, .1) * s, s * rng.uniform(.85, 1.2)
                    pos.append(sh.features(gg, jx, jy, js)); fine.append(sh.features(gg, jx, jy, js, fine=True)); ptr.append(hd["pointing"])
                    tip_x.append((tx - jx) / js); tip_y.append((ty - jy) / js)
                for _ in range(2):  # hand only partly in the window: must not count as a hand
                    a = rng.uniform(0, 2 * np.pi); d = rng.uniform(.55, .9) * s
                    neg.append(sh.features(gg, cx + d * np.cos(a), cy + d * np.sin(a), s * rng.uniform(.8, 1.2)))
            boxes = [(w - hd["box"][0] if flip else hd["box"][0], hd["box"][1], hd["box"][2]) for hd in hands]
            for _ in range(6):  # random squares that do not overlap a hand
                s = rng.uniform(50, 300); c = (rng.uniform(0, w), rng.uniform(0, h), s)
                if all(iou(c, b) < 0.1 for b in boxes):
                    neg.append(sh.features(gg, *c))
    return (np.array(pos), np.array(fine), np.array(ptr), np.array(tip_x), np.array(tip_y), np.array(neg))


def detector(w, b):
    d = cv2.HOGDescriptor((sh.WIN, sh.WIN), (16, 16), (8, 8), (8, 8), 9)
    d.setSVMDetector(np.append(w, b).astype(np.float32))
    return d


def hard_negatives(pairs, w, b):
    """Windows the current detector fires on although no hand is there: the face, the shirt, the mirror."""
    d, out = detector(w, b), []
    for i, (g, hands) in enumerate(pairs):
        if i % 2:
            continue
        small = cv2.resize(g, None, fx=sh.SCALE, fy=sh.SCALE, interpolation=cv2.INTER_AREA)
        rects, _ = d.detectMultiScale(small, hitThreshold=0.0, winStride=(8, 8), padding=(0, 0), scale=1.1)
        for x, y, rw, rh in rects / sh.SCALE:
            c = (x + rw / 2, y + rh / 2, max(rw, rh))
            if all(iou(c, hd["box"]) < 0.2 for hd in hands):
                out.append(sh.features(g, *c))
    return np.array(out)


def main(clips, hold_s=12):
    from sklearn.linear_model import Ridge
    from sklearn.svm import LinearSVC
    total = sum(len(label(c)) for c in clips)
    cut = total - int(hold_s * FPS)
    print(f"{total} frames, training on the first {cut}, holding out the last {total - cut}")
    pos, fine, ptr, tx, ty, neg = build(itertools.islice(stream(clips), cut))
    print("positives", len(pos), "negatives", len(neg))
    for rnd in range(ROUNDS):  # round 0: random negatives; later rounds add what the previous detector got wrong
        X = np.vstack([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        det = LinearSVC(C=0.05, class_weight="balanced", max_iter=20000).fit(X, y)
        if rnd < ROUNDS - 1:
            hn = hard_negatives(itertools.islice(stream(clips), cut), det.coef_[0], det.intercept_[0])
            print("hard negatives found", len(hn))
            if len(hn):
                neg = np.vstack([neg, hn])
    pc = LinearSVC(C=0.01, class_weight="balanced", max_iter=20000).fit(fine, ptr)
    reg = Ridge(alpha=3000.0).fit(fine[ptr], np.c_[tx[ptr], ty[ptr]])  # strong ridge: a few hundred correlated frames overfit
    out = Path(sh.MODEL)
    out.parent.mkdir(exist_ok=True)
    np.savez(out, det_w=det.coef_[0], det_b=det.intercept_[0], ptr_w=pc.coef_[0], ptr_b=pc.intercept_[0],
             tip_w=reg.coef_.T, tip_b=reg.intercept_)
    print("saved", out)


if __name__ == "__main__":
    hold = float(sys.argv[sys.argv.index("--hold-out-seconds") + 1]) if "--hold-out-seconds" in sys.argv else 12
    main([a for a in sys.argv[1:] if a.endswith((".avi", ".mp4"))], hold)

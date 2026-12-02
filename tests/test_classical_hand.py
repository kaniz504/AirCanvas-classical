import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import cv2
import classical_hand as ch

def ck(n, c): print(("PASS " if c else "FAIL ") + n); assert c

SKIN = (140, 172, 224)  # BGR of a typical skin tone: inside the YCrCb skin box
W, H = 640, 480
PALM = (320, 330)

def scene(fingers=None, with_face=True, shift=0):
    """A grey room with a static skin-coloured 'face', and optionally a hand: palm, forearm leaving the frame at the
    bottom, and fingers at the given angles (degrees from straight up)."""
    f = np.full((H, W, 3), (90, 95, 100), np.uint8)
    f += np.random.RandomState(0).randint(0, 4, f.shape, dtype=np.uint8)  # a little sensor noise
    if with_face:
        cv2.ellipse(f, (120, 110), (50, 65), 0, 0, 360, SKIN, -1)
    if fingers is not None:
        cx, cy = PALM[0] + shift, PALM[1]
        cv2.rectangle(f, (cx - 32, cy), (cx + 32, H), SKIN, -1)               # forearm, runs off the bottom edge
        cv2.circle(f, (cx, cy), 48, SKIN, -1)                                  # palm
        for a in fingers:
            r = np.radians(a)
            tip = (int(cx + 135 * np.sin(r)), int(cy - 135 * np.cos(r)))
            cv2.line(f, (cx, cy), tip, SKIN, 22)                               # a finger, 135 px from the palm centre
            cv2.circle(f, tip, 11, SKIN, -1)
    return f

def detect(fingers, **kw):
    d = ch.ClassicalHand()
    for _ in range(5): d.process(scene(None, **kw))                           # learn the empty room first
    return d, d.process(scene(fingers, **kw))

d, hand = detect(None)
ck("no hand in the picture: nothing found (the static 'face' is background)", hand is None)
for name, angles, count in [("fist", [], 0), ("one finger", [0], 1), ("two fingers", [-12, 12], 2),
                            ("three fingers", [-25, 0, 25], 3), ("open hand", [-62, -32, 0, 32, 62], 5)]:
    d, hand = detect(angles)
    ck(f"{name}: found, finger count {count}", hand is not None and hand.count == count)
    ck(f"{name}: gesture label", hand.gesture == {0: "fist", 1: "point", 2: "two", 3: "three", 5: "open"}[count])
d, hand = detect([0])
ck("one finger: the tip is at the end of the finger (within 15 px)", np.hypot(hand.tip[0] - 320, hand.tip[1] - (330 - 135 - 11)) < 15)
ck("palm centre and radius are about right", np.hypot(hand.centre[0] - 320, hand.centre[1] - 330) < 20 and 35 < hand.radius < 60)
ck("the forearm leaving the frame is not counted as a finger", hand.count == 1)
d, hand = detect([30])
ck("a slanted finger gives the tip on that side", hand.count == 1 and hand.tip[0] > 320 + 40)

# the face alone, with the hand out of the picture, must never be reported as a hand, even right after start-up
d = ch.ClassicalHand()
ck("static face from the very first frame is background", all(d.process(scene(None)) is None for _ in range(8)))
# a hand that stays still is not absorbed into the background
d, hand = detect([0]); still = [d.process(scene([0])) is not None for _ in range(60)]
ck("a hand held still for 60 frames is still found", all(still))
# slow lighting change is followed, a sudden hand still stands out
d = ch.ClassicalHand()
for i in range(30): d.process((scene(None).astype(np.int16) + i // 3).clip(0, 255).astype(np.uint8))
ck("slow brightening of the room does not create a phantom hand", d.process((scene(None).astype(np.int16) + 10).clip(0, 255).astype(np.uint8)) is None)
d.reset_background()
ck("reset_background forgets the room", d.bg is None)

# a skin-coloured arm that appears and then stays (someone walks in and sits down) must not stay a "hand" for ever
def with_arm(img):
    img = img.copy(); cv2.rectangle(img, (400, 250), (470, H), SKIN, -1); return img
d = ch.ClassicalHand()
for _ in range(10): d.process(scene(None))
early = d.process(with_arm(scene(None)))
for _ in range(900): last = d.process(with_arm(scene(None)))  # ... and stays for 30 s
ck("a new skin-coloured arm entering from the bottom is reported at first", early is not None)
ck("... but is absorbed into the background after a while (about 15 s)", last is None)

# the hand must reach the edge of the picture (the forearm); a skin-coloured blob floating in mid-air is not a hand
d = ch.ClassicalHand()
for _ in range(10): d.process(scene(None))
floating = scene(None); cv2.circle(floating, (450, 200), 60, SKIN, -1)
ck("a skin-coloured blob that does not reach the edge of the picture is not reported (e.g. a head that moved)", d.process(floating) is None)

# a short thumb sticking out is not a finger (it must reach 60% of the longest finger)
def with_thumb(angles):
    f = scene(angles); cx, cy = PALM
    cv2.line(f, (cx, cy), (int(cx - 74 * np.sin(np.radians(70))), int(cy - 74 * np.cos(np.radians(70)))), SKIN, 22)  # short thumb
    return f
d = ch.ClassicalHand()
for _ in range(5): d.process(scene(None))
h = d.process(with_thumb([0]))
ck("one long finger plus a short thumb counts as one finger (pointing)", h is not None and h.count == 1)

# auto-exposure: the whole picture gets brighter or darker by more than the foreground threshold
def exposed(img, delta): return (img.astype(np.int16) + delta).clip(0, 255).astype(np.uint8)
d = ch.ClassicalHand()
for _ in range(10): d.process(scene(None))
phantoms = [d.process(exposed(scene(None), 45)) for _ in range(5)]
ck("a sudden +45 exposure jump creates no phantom hand", all(h is None for h in phantoms))
ck("... and a hand is still found right after it", d.process(exposed(scene([0]), 45)) is not None)
d = ch.ClassicalHand()
for _ in range(10): d.process(scene(None))
h = d.process(exposed(scene([0]), -40))
ck("a hand entering at the same time as an exposure drop (-40) is still found, one finger", h is not None and h.count == 1)
d = ch.ClassicalHand()
for _ in range(10): d.process(scene(None))
other = np.roll(scene(None), 120, axis=1)  # the camera was knocked: most of the picture changes
for _ in range(3): d.process(other)
ck("a scene change (camera moved) is relearned, so a hand is found afterwards", d.process(np.roll(scene([0]), 120, axis=1)) is not None)

# keep-out zone: a fingertip over the static skin (the face) is flagged; one over the room is not
d = ch.ClassicalHand()
for _ in range(10): d.process(scene(None))
over_face = d.process(scene([0], shift=-170))   # palm to the left: the finger tip lands on the face
ck("a fingertip over the face is flagged in_face", over_face is not None and over_face.in_face)
d, away = detect([0])
ck("a fingertip over the room is not flagged", away is not None and not away.in_face)

# a small skin-coloured thing that never moves (a pink cloth, a mirror) is not the face: no keep-out zone over it
def with_cloth(img):
    img = img.copy(); cv2.rectangle(img, (400, 60), (440, 120), SKIN, -1); return img
d = ch.ClassicalHand()
for _ in range(10): d.process(with_cloth(scene(None)))
h = d.process(with_cloth(scene([0], shift=290)))   # finger tip lands on the cloth
ck("a fingertip over a static cloth (not the face) is not flagged in_face", h is not None and not h.in_face)

# the demo montage
d, hand = detect([0]); m = ch.montage(d.stages)
ck("montage shows the four stages", m.shape == (320, 426, 3) and m.any())
print("ALL PASS")

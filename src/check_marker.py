"""Day 1: find the HSV range of your marker.

Click the marker in the Camera window: the trackbars jump to a range around
its colour. Check the Mask, fine-tune the trackbars if it shows more than the
marker, then press p to save. q quits.
"""
import cv2
import numpy as np

from track_marker import CAM_INDEX, LOWER, UPPER, range_from_patch, save_range

hsv_frame = None


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and hsv_frame is not None:
        # only moves the trackbars; p saves, so a stray click (e.g. to focus the window) cannot wipe the saved range
        lo, hi = range_from_patch(hsv_frame, x, y)
        print(f"Clicked ({x},{y}): HSV={hsv_frame[y, x].tolist()}  - check the Mask, then press p to save")
        for name, val in zip(("H min", "S min", "V min", "H max", "S max", "V max"), [*lo, *hi]):
            cv2.setTrackbarPos(name, "Controls", int(val))


cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise SystemExit(f"Could not open camera {CAM_INDEX}.")

cv2.namedWindow("Camera")
cv2.namedWindow("Mask")
cv2.namedWindow("Controls", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Controls", 400, 250)
cv2.setMouseCallback("Camera", on_click)

# OpenCV hue is 0-179; saturation and value are 0-255. Starts from the saved range (green if none).
for name, init, maxv in [("H min", LOWER[0], 179), ("H max", UPPER[0], 179),
                         ("S min", LOWER[1], 255), ("S max", UPPER[1], 255),
                         ("V min", LOWER[2], 255), ("V max", UPPER[2], 255)]:
    cv2.createTrackbar(name, "Controls", int(init), maxv, lambda _: None)

kernel = np.ones((5, 5), np.uint8)
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read a frame from the camera.")
            break
        frame = cv2.flip(frame, 1)
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv_frame = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        lo = np.array([cv2.getTrackbarPos(n, "Controls") for n in ("H min", "S min", "V min")])
        hi = np.array([cv2.getTrackbarPos(n, "Controls") for n in ("H max", "S max", "V max")])
        mask = cv2.inRange(hsv_frame, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # remove small specks

        white_pct = 100.0 * cv2.countNonZero(mask) / mask.size
        cv2.putText(frame, f"white: {white_pct:.2f}%", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "Click the marker, then press p to save", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Camera", frame)
        cv2.imshow("Mask", mask)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("p"):
            save_range(lo, hi)
        elif key == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()

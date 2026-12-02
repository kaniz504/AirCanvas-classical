"""Day 1: check the webcam works and measure resolution and FPS. Press q to quit."""
import time
import cv2

CAM_INDEX = 0  # try 1 if the wrong camera opens

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise SystemExit(f"Could not open camera {CAM_INDEX}. Close other apps using it, or try another index.")

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Resolution: {w}x{h}")

frames, start, fps = 0, time.time(), 0.0
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read a frame.")
            break
        frame = cv2.flip(frame, 1)  # mirror view, feels natural for drawing
        frames += 1
        elapsed = time.time() - start
        if elapsed >= 1.0:
            fps = frames / elapsed
            print(f"FPS: {fps:.1f}")
            frames, start = 0, time.time()
        cv2.putText(frame, f"{w}x{h}  FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Webcam test (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()

import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import track_marker
# never touch the real data/ file; test frames use a pure green marker
track_marker.HSV_FILE = Path(tempfile.mkdtemp()) / "marker_hsv.json"
track_marker.LOWER, track_marker.UPPER = np.array([35, 100, 100]), np.array([85, 255, 255])
import sys, numpy as np, cv2, tempfile
from pathlib import Path
import track_marker as tm
K = np.ones((5, 5), np.uint8)
blue = np.zeros((480, 640, 3), np.uint8); cv2.circle(blue, (200, 240), 30, (200, 60, 20), -1)
hsv = cv2.cvtColor(cv2.GaussianBlur(cv2.flip(blue, 1), (5, 5), 0), cv2.COLOR_BGR2HSV)
assert tm.find_marker(hsv, K)[0] is None, "blue should NOT match default green"
# the click-to-calibrate used by check_marker.py: click the blue circle (mirrored x = 640-200)
tm.set_range_from_click(hsv, 440, 240)
assert tm.find_marker(hsv, K)[0] is not None, "blue should match after calibration"
assert tm.HSV_FILE.exists(); print("saved range:", tm.HSV_FILE.read_text())
print("CLICK-TO-CALIBRATE OK")

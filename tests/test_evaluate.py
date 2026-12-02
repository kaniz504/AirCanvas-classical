import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import track_marker
# never touch the real data/ file; test frames use a pure green marker
track_marker.HSV_FILE = Path(tempfile.mkdtemp()) / "marker_hsv.json"
track_marker.LOWER, track_marker.UPPER = np.array([35, 100, 100]), np.array([85, 255, 255])
import sys, csv, tempfile, subprocess, numpy as np, cv2
from pathlib import Path
import evaluate as ev
tmp = Path(tempfile.mkdtemp()); ev.RESULTS_DIR = tmp
rng = np.random.default_rng(1)
def circ(c):
    f = np.zeros((480, 640, 3), np.uint8)
    if c: cv2.circle(f, (int(c[0]), int(c[1])), 25, (0, 255, 0), -1)
    return f
def make(n, miss=()):
    return [circ(None if i in miss else (320 + rng.normal(0, 3), 240 + rng.normal(0, 3))) for i in range(n)]
clock = [0.0]
ev.time.perf_counter = lambda: clock[0]
def run(frames, label, seconds=1.0, qat=None):
    st = {'i': 0}
    class Cap:
        def isOpened(s): return True
        def read(s):
            if st['i'] >= len(frames): return False, None
            clock[0] += 1/30; st['i'] += 1; return True, frames[st['i']-1].copy()
        def release(s): st['rel'] = True
    cv2.VideoCapture = lambda *a: Cap(); cv2.imshow = lambda *a: None
    cv2.waitKey = lambda d: ord('q') if st['i'] == qat else -1
    cv2.destroyAllWindows = lambda: None
    clock[0] = 0.0
    sys.argv = ['evaluate.py', '--label', label, '--seconds', str(seconds)]
    ev.main(); assert st.get('rel')
def rd(p): return list(csv.reader(open(p)))
# 1 normal run, 30 frames, misses at 5 frames
run(make(60, miss={3, 4, 10, 20, 21}), 'a')
f = list(tmp.glob('eval_a_*.csv'))[0]; r = rd(f)
assert r[0] == ev.FRAME_COLS and len(r) == 1 + 31, len(r)   # 1s at 30fps -> loop stops ~30
assert r[4][2] == '0' and r[4][3] == '' and r[4][5] == ''
det = sum(row[2] == '1' for row in r[1:]); print('rows', len(r)-1, 'det', det)
run(make(60), 'b')
s = rd(tmp / 'summary.csv'); assert len(s) == 3 and s[0] == ev.SUMMARY_COLS, s
d = dict(zip(s[0], s[1]))
expected = 100 * (len(r)-1-5) / (len(r)-1)
assert abs(float(d['detection_rate_pct']) - expected) < 0.1, (d['detection_rate_pct'], expected)
assert float(d['smoothed_jitter_rms_px']) < float(d['raw_jitter_rms_px']); print(d)
assert 0 < float(d['smoothing_reduction_pct']) < 100
# 2 zero detections
run([circ(None)] * 60, 'z', seconds=1.0)
z = dict(zip(s[0], rd(tmp / 'summary.csv')[3])); assert z['raw_jitter_rms_px'] == '' and z['detection_rate_pct'] == '0.0', z
# 3 q abort
run(make(300), 'q', seconds=10, qat=7)
q = rd(list(tmp.glob('eval_q_*.csv'))[0]); assert len(q) == 1 + 7, len(q)
assert len(rd(tmp / 'summary.csv')) == 5
print('ALL PASS')

import io, json, sys, tempfile
from contextlib import redirect_stdout
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import dip_extras as dx
import tune_snap as ts

def ck(n, c): print(("PASS " if c else "FAIL ") + n); assert c

rng = np.random.default_rng(0)
t = np.linspace(0, 2 * np.pi, 60)
circle = [[200 + 80 * np.cos(a) + rng.normal(0, 1), 200 + 80 * np.sin(a) + rng.normal(0, 1)] for a in t]
line = [[50 + 4 * i, 50 + 2 * i + rng.normal(0, 1)] for i in range(60)]
dot = [[10, 10], [11, 11]]
tmp = Path(tempfile.mkdtemp())
for label, pts in (("circle", circle), ("line", line), ("rectangle", circle)):  # the "rectangle" strokes are really circles: must score 0%
    (tmp / f"strokes_{label}_x.json").write_text(json.dumps({"label": label, "strokes": [{"points": pts, "shape": None}, {"points": dot, "shape": None}]}))
ts.RESULTS = tmp

def report(*args):
    sys.argv = ["tune_snap.py", *args]
    out = io.StringIO()
    with redirect_stdout(out): ts.main()
    return out.getvalue()

out = report()
ck("circle strokes score 100%", "== circle: 2 strokes (1 too short, ignored)" in out and "correct snap rate: 1/1 = 100%" in out)
ck("line strokes score 100%", "== line:" in out and out.split("== line:")[1].split("overall")[0].count("= 100%") == 2)  # now and before
ck("circles labelled rectangle score 0% and show what they became", "snapped to: circle 1" in out.split("== rectangle")[1] and "= 0%" in out)
ck("the before (basic rules) rate is printed next to it", "before, basic rules: 1/1 = 100%" in out and "before, basic rules:" in out.split("overall")[1])
ck("overall rate is printed", "overall: 2/3 correct = 67%" in out)
old = dx.CIRCLE
out = report("CIRCLE=0.0001")
ck("CIRCLE=... previews a stricter threshold (circles no longer snap) without editing the file",
   "== circle" in out and "correct snap rate: 0/1 = 0%" in out.split("== circle")[1].split("==")[0])
dx.CIRCLE = old
print("ALL PASS")

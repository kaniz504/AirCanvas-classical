import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import air_canvas as ac, ui

w, h = 320, 240
top = ui.render_top(w, ac.BAR_H, ac.TOOLS, "pink")
bot = ui.render_bottom(w, ac.BOT_H, ac.STRIP_H, "DRAWING", (80, 180, 60), "pink", (200, 170, 255), 0.3, 28.0, ("hello", (60, 60, 230)))
img = np.full((h, w, 3), 200, np.uint8)
ui.blend(img, top, 0); ui.blend(img, bot, h - ac.BOT_H)
assert (img[ac.BAR_H + 5: h - ac.BOT_H - 5] == 200).all(), "UI must not touch the middle of the frame"
assert (img[:ac.BAR_H] != 200).any() and (img[h - ac.STRIP_H:] != 200).any(), "bars were not drawn"
assert top[0].shape == (ac.BAR_H, w, 3) and bot[0].shape == (ac.BOT_H, w, 3)
print("ALL PASS")

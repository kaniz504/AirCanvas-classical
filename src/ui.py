"""Modern on-screen UI for Air Canvas: anti-aliased glass panels and real fonts (Pillow).

The panels are rendered at 2x and shrunk (smooth edges), cached, and only re-rendered when what they show
changes. Each frame then costs one small alpha blend of the top and bottom strips.
"""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = 2  # supersampling factor
GLASS = (18, 20, 28, 150)  # RGBA of the dark glass panels
HINT = "point to draw · space pause · 1-5 ink · e eraser · c clear · s save · q quit"


@lru_cache(maxsize=None)
def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), ("arialbd.ttf" if bold else "arial.ttf")):
        try:
            return ImageFont.truetype(name, size * S)
        except OSError:
            pass
    return ImageFont.load_default(size * S)  # shortcut: plain fallback font, only on machines with neither


def _rgb(bgr):
    return bgr[2], bgr[1], bgr[0]


def _finish(im, w, h):
    """Downscale the 2x image; return (premultiplied BGR, 1 - alpha as 3 channels), both uint8, for blend()."""
    arr = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
    a = arr[..., 3:4] / 255
    pm = np.ascontiguousarray((arr[..., [2, 1, 0]] * a).astype(np.uint8))
    return pm, np.ascontiguousarray(np.repeat(((1 - a) * 255).astype(np.uint8), 3, axis=2))


def blend(out, layer, y0):
    """Alpha-blend a rendered layer onto the frame, rows y0 onwards (out = layer + frame * (1 - alpha))."""
    pm, inv = layer
    roi = out[y0:y0 + pm.shape[0]]
    cv2.add(pm, cv2.multiply(roi, inv, scale=1 / 255), dst=roi)


def render_top(w, h, tools, selected, k=1.0):
    """Floating glass tool bar: a round swatch per tool, the selected one lit and ringed.
    w, h are pixels; the drawing is laid out for a 640-wide frame and k (frame width / 640) scales it up."""
    W, H = w, h
    w, h = round(w / k), round(h / k)
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((8 * S, 5 * S, (w - 8) * S, (h - 5) * S), radius=22 * S, fill=GLASS,
                        outline=(255, 255, 255, 45), width=S)
    for i, (name, color) in enumerate(tools):
        x0, x1 = i * w // len(tools), (i + 1) * w // len(tools)
        cx, cy, sel = (x0 + x1) // 2, 22, name == selected
        if sel:
            d.rounded_rectangle(((x0 + 6) * S, 8 * S, (x1 - 6) * S, (h - 8) * S), radius=16 * S,
                                fill=(255, 255, 255, 40))
        r = 13 if sel else 11
        if sel:  # soft halo in the tool's own colour
            halo = (255, 255, 255) if name in ("eraser", "black") else _rgb(color)
            for grow, a in ((9, 40), (6, 70), (3, 110)):
                d.ellipse(((cx - r - grow) * S, (cy - r - grow) * S, (cx + r + grow) * S, (cy + r + grow) * S),
                          fill=halo + (a,))
        fill = (120, 124, 134) if name == "eraser" else _rgb(color)
        d.ellipse(((cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S), fill=fill + (255,),
                  outline=(255, 255, 255, 235 if sel else 120), width=(2 if sel else 1) * S)
        if name == "eraser":  # a slash through the disc
            d.line(((cx - 6) * S, (cy + 6) * S, (cx + 6) * S, (cy - 6) * S), fill=(255, 255, 255, 230), width=2 * S)
        d.text((cx * S, (h - 13) * S), name.capitalize(), font=font(11, sel), anchor="mm",
               fill=(255, 255, 255, 240 if sel else 165))
    return _finish(im, W, H)


def render_bottom(w, h, strip_h, state, badge, name, color, smooth, fps, toast, k=1.0):
    """Bottom layer: a toast (hint or warning) above a status pill (state badge, ink, smoothing, FPS).
    w, h are pixels; strip_h and the layout are for a 640-wide frame, scaled up by k."""
    W, H = w, h
    w, h = round(w / k), round(h / k)
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    top = h - strip_h  # the pill sits in the bottom strip_h rows
    cy = top + strip_h // 2
    d.rounded_rectangle((8 * S, (top + 6) * S, (w - 8) * S, (h - 6) * S), radius=21 * S, fill=GLASS,
                        outline=_rgb(color) + (150,), width=2 * S)  # rim lights up in the ink colour
    # state badge
    f = font(13, True)
    tw = d.textlength(state, font=f) / S
    d.rounded_rectangle((20 * S, (cy - 13) * S, (20 + tw + 24) * S, (cy + 13) * S), radius=13 * S, fill=_rgb(badge) + (255,))
    d.text(((20 + 12) * S, cy * S), state, font=f, anchor="lm", fill=(255, 255, 255, 255))
    # ink swatch, name, smoothing
    x = 20 + tw + 24 + 18
    d.ellipse((x * S, (cy - 8) * S, (x + 16) * S, (cy + 8) * S), fill=_rgb(color) + (255,),
              outline=(255, 255, 255, 200), width=S)
    d.text(((x + 24) * S, cy * S), name.capitalize(), font=font(14, True), anchor="lm", fill=(255, 255, 255, 255))
    nx = x + 24 + d.textlength(name.capitalize(), font=font(14, True)) / S + 16
    d.text((nx * S, cy * S), f"smooth {smooth:.2f}", font=font(12), anchor="lm", fill=(255, 255, 255, 150))
    d.text(((w - 22) * S, cy * S), f"{fps:.0f} FPS", font=font(13, True), anchor="rm", fill=(150, 255, 170, 255))
    # toast: a warning or hint pill above the status pill
    if toast:
        text, dot = toast
        f = font(13, True)
        tw = d.textlength(text, font=f) / S
        x0 = (w - tw - 44) / 2
        d.rounded_rectangle((x0 * S, 4 * S, (x0 + tw + 44) * S, 34 * S), radius=15 * S, fill=GLASS,
                            outline=(255, 255, 255, 45), width=S)
        d.ellipse(((x0 + 14) * S, 14 * S, (x0 + 24) * S, 24 * S), fill=_rgb(dot) + (255,))
        d.text(((x0 + 32) * S, 19 * S), text, font=f, anchor="lm", fill=(255, 255, 255, 255))
    return _finish(im, W, H)


def from_premult(bgra):
    """A premultiplied BGRA picture as a (pixels, 1 - alpha) layer for blend_at()."""
    return bgra, np.ascontiguousarray(np.repeat(255 - bgra[..., 3:4], 4, axis=2))


def blend_at(out, layer, x0, y0):
    """Alpha-blend a premultiplied BGRA layer onto a premultiplied BGRA frame at (x0, y0), clipped to the frame."""
    pm, inv = layer
    h, w = pm.shape[:2]
    H, W = out.shape[:2]
    x0, y0 = int(x0), int(y0)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sx, sy = cx0 - x0, cy0 - y0
    roi = out[cy0:cy1, cx0:cx1]
    sl = (slice(sy, sy + cy1 - cy0), slice(sx, sx + cx1 - cx0))
    roi[:] = cv2.add(pm[sl], cv2.multiply(roi, inv[sl], scale=1 / 255))


def render_pill(text, dot_rgb):
    """Small glass pill with a coloured dot and text (text '' gives just a dot), as a blend_at() layer."""
    f = font(14, True)
    tw = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textlength(text, font=f) / S if text else 0
    w, h = (round(tw) + 46, 30) if text else (22, 22)
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), radius=(h // 2) * S, fill=GLASS, outline=(255, 255, 255, 45), width=S)
    d.ellipse((((w - 10) // 2 if not text else 13) * S, (h // 2 - 5) * S,
               (((w - 10) // 2 if not text else 13) + 10) * S, (h // 2 + 5) * S), fill=dot_rgb + (255,))
    if text:
        d.text((30 * S, h // 2 * S), text, font=f, anchor="lm", fill=(255, 255, 255, 255))
    arr = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
    a = arr[..., 3:4]
    pm = np.concatenate([arr[..., [2, 1, 0]] * a / 255, a], axis=2).astype(np.uint8)
    return from_premult(np.ascontiguousarray(pm))

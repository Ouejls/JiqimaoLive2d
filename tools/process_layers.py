"""Layer processor & rig generator for the Gemini 2.5D Live2D web character.

Modes:
  - placeholder: Generates a cohesive, high-resolution, cel-shaded placeholder RGBA
    layer set + rig.json under public/models/gemini/ so Phase 1 can run and be
    visually tested immediately.
  - raw: Validates & normalizes Nano Banana 3 transparent RGBA PNGs from
    chara/gemini/raw_parts/, trims excess transparent padding, exports clean
    RGBA PNGs to public/models/gemini/layers/, and updates rig.json dimensions
    while preserving tuned offsets and physics parameters.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RAW_PARTS_DIR = ROOT / "chara" / "gemini" / "raw_parts"
OUT_DIR = ROOT / "public" / "models" / "gemini"
LAYERS_DIR = OUT_DIR / "layers"
RIG_PATH = OUT_DIR / "rig.json"

DESIGN_W = 3840
DESIGN_H = 2160
LEDGE_Y = 2005

# Palette sampled from chara/gemini/bust_ref.png
OUTLINE = (44, 32, 66, 255)
SKIN = (255, 237, 232, 255)
SKIN_SHADOW = (245, 210, 206, 255)
HAIR_TOP = (128, 134, 240, 255)
HAIR_MID = (164, 146, 245, 255)
HAIR_TIP = (232, 145, 232, 255)
HAIR_SHADOW = (96, 98, 198, 255)
HAIR_HILITE = (224, 232, 255, 210)
NAVY = (34, 36, 68, 255)
NAVY_LIGHT = (56, 58, 102, 255)
GOLD = (232, 196, 128, 255)
EAR_INNER = (244, 184, 208, 255)
EAR_FUR = (252, 248, 255, 255)
BLUSH_PINK = (255, 142, 168, 255)
IRIS_PINK_OUTER = (195, 28, 92, 255)
IRIS_PINK_INNER = (255, 92, 152, 255)
IRIS_GOLD_OUTER = (204, 132, 16, 255)
IRIS_GOLD_INNER = (255, 214, 68, 255)


def _ss_canvas(w: int, h: int, ss: int = 2) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _finish(img: Image.Image, w: int, h: int) -> Image.Image:
    return img.resize((w, h), Image.Resampling.LANCZOS)


def _draw_four_star(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    ss: int = 2,
    outline_w: int = 4,
) -> None:
    """Draw an iridescent 4-pointed Gemini star."""
    cx, cy, rx, ry = cx * ss, cy * ss, rx * ss, ry * ss
    ix, iy = rx * 0.24, ry * 0.24
    pts = [
        (cx, cy - ry),
        (cx + ix, cy - iy),
        (cx + rx, cy),
        (cx + ix, cy + iy),
        (cx, cy + ry),
        (cx - ix, cy + iy),
        (cx - rx, cy),
        (cx - ix, cy - iy),
    ]
    # 4 facets for iridescent look
    draw.polygon([pts[0], pts[1], (cx, cy), pts[7]], fill=(166, 224, 255, 255))
    draw.polygon([pts[1], pts[2], pts[3], (cx, cy)], fill=(198, 150, 255, 255))
    draw.polygon([(cx, cy), pts[3], pts[4], pts[5]], fill=(138, 164, 248, 255))
    draw.polygon([pts[7], (cx, cy), pts[5], pts[6]], fill=(242, 186, 248, 255))
    draw.line(pts + [pts[0]], fill=OUTLINE, width=outline_w * ss, joint="curve")


def _make_vertical_gradient(
    w: int, h: int, c_top: tuple[int, int, int], c_mid: tuple[int, int, int], c_bot: tuple[int, int, int]
) -> Image.Image:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    t1 = np.clip(y * 2.0, 0.0, 1.0)
    t2 = np.clip((y - 0.5) * 2.0, 0.0, 1.0)
    for ch in range(3):
        upper = c_top[ch] * (1.0 - t1) + c_mid[ch] * t1
        lower = c_mid[ch] * (1.0 - t2) + c_bot[ch] * t2
        val = np.where(y < 0.5, upper, lower)
        arr[:, :, ch] = np.clip(val, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def _apply_hair_gradient(mask_img: Image.Image) -> Image.Image:
    w, h = mask_img.size
    grad = _make_vertical_gradient(w, h, HAIR_TOP[:3], HAIR_MID[:3], HAIR_TIP[:3])
    alpha = mask_img.getchannel("A")
    r, g, b, _ = grad.split()
    return Image.merge("RGBA", (r, g, b, alpha))


def _make_floating_star(w: int = 240, h: int = 260) -> Image.Image:
    ss = 2
    img, draw = _ss_canvas(w, h, ss)
    _draw_four_star(draw, w / 2, h / 2, w * 0.42, h * 0.44, ss=ss, outline_w=5)
    return _finish(img, w, h)


def _make_cat_tail(w: int = 620, h: int = 1040) -> Image.Image:
    ss = 2
    mask = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    md = ImageDraw.Draw(mask)
    # S-curve tail spine from bottom-right base up to fluffy tip at top-left
    pts_center = []
    for i in range(60):
        t = i / 59.0
        px = (w * 0.72 - math.sin(t * math.pi * 1.15) * w * 0.36 - t * w * 0.28) * ss
        py = (h * 0.98 - t * h * 0.74 - math.sin(t * math.pi * 1.4) * h * 0.08) * ss
        pts_center.append((px, py, t))

    left_poly = []
    right_poly = []
    for px, py, t in pts_center:
        radius = (34 + 54 * math.sin(min(1.0, t * 1.1) * math.pi * 0.85)) * ss
        if t > 0.88:
            radius *= max(0.15, (1.0 - t) / 0.12)
        left_poly.append((px - radius * 0.8, py - radius * 0.45))
        right_poly.append((px + radius * 0.8, py + radius * 0.45))

    poly = left_poly + list(reversed(right_poly))
    md.polygon(poly, fill=(255, 255, 255, 255))

    grad = _make_vertical_gradient(w * ss, h * ss, HAIR_TIP[:3], HAIR_TOP[:3], HAIR_SHADOW[:3])
    alpha = mask.getchannel("A")
    r, g, b, _ = grad.split()
    body = Image.merge("RGBA", (r, g, b, alpha))
    bd = ImageDraw.Draw(body)
    bd.line(poly + [poly[0]], fill=OUTLINE, width=6 * ss, joint="curve")
    return _finish(body, w, h)


def _make_back_hair(side: str, w: int = 860, h: int = 1320) -> Image.Image:
    ss = 2
    mask = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    md = ImageDraw.Draw(mask)
    if side == "l":
        poly = [
            (w * 0.92, h * 0.06),
            (w * 0.56, h * 0.08),
            (w * 0.36, h * 0.30),
            (w * 0.16, h * 0.68),
            (w * 0.06, h * 0.94),
            (w * 0.24, h * 0.97),
            (w * 0.38, h * 0.78),
            (w * 0.46, h * 0.96),
            (w * 0.64, h * 0.96),
            (w * 0.78, h * 0.72),
            (w * 0.96, h * 0.94),
            (w * 0.98, h * 0.18),
        ]
    else:
        poly = [
            (w * 0.08, h * 0.06),
            (w * 0.44, h * 0.08),
            (w * 0.64, h * 0.30),
            (w * 0.84, h * 0.68),
            (w * 0.94, h * 0.94),
            (w * 0.76, h * 0.97),
            (w * 0.62, h * 0.78),
            (w * 0.54, h * 0.96),
            (w * 0.36, h * 0.96),
            (w * 0.22, h * 0.72),
            (w * 0.04, h * 0.94),
            (w * 0.02, h * 0.18),
        ]
    scaled = [(x * ss, y * ss) for x, y in poly]
    md.polygon(scaled, fill=(255, 255, 255, 255))
    colored = _apply_hair_gradient(mask)
    cd = ImageDraw.Draw(colored)
    cd.line(scaled + [scaled[0]], fill=OUTLINE, width=6 * ss, joint="curve")
    return _finish(colored, w, h)


def _make_body(w: int = 980, h: int = 720) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    cx = w * 0.5 * ss
    # Shoulders & upper torso skin
    shoulder_poly = [
        (cx - 82 * ss, 0),
        (cx + 82 * ss, 0),
        (cx + 95 * ss, 180 * ss),
        (cx + 340 * ss, 300 * ss),
        (cx + 420 * ss, 690 * ss),
        (cx - 420 * ss, 690 * ss),
        (cx - 340 * ss, 300 * ss),
        (cx - 95 * ss, 180 * ss),
    ]
    d.polygon(shoulder_poly, fill=SKIN, outline=OUTLINE, width=6 * ss)

    # Neck shadow
    d.polygon(
        [(cx - 72 * ss, 90 * ss), (cx + 72 * ss, 90 * ss), (cx, 195 * ss)],
        fill=SKIN_SHADOW,
    )

    # Dark navy high-collar halter top
    halter = [
        (cx - 88 * ss, 115 * ss),
        (cx + 88 * ss, 115 * ss),
        (cx + 108 * ss, 225 * ss),
        (cx + 265 * ss, 440 * ss),
        (cx + 310 * ss, 690 * ss),
        (cx - 310 * ss, 690 * ss),
        (cx - 265 * ss, 440 * ss),
        (cx - 108 * ss, 225 * ss),
    ]
    d.polygon(halter, fill=NAVY, outline=GOLD, width=6 * ss)

    # Diamond skin cutout on chest
    diamond = [
        (cx, 330 * ss),
        (cx + 105 * ss, 455 * ss),
        (cx, 585 * ss),
        (cx - 105 * ss, 455 * ss),
    ]
    d.polygon(diamond, fill=SKIN, outline=GOLD, width=5 * ss)

    # Purple sleeve cuffs on left/right edges
    for sign in (-1, 1):
        cuff = [
            (cx + sign * 290 * ss, 550 * ss),
            (cx + sign * 440 * ss, 520 * ss),
            (cx + sign * 465 * ss, 690 * ss),
            (cx + sign * 280 * ss, 690 * ss),
        ]
        d.polygon(cuff, fill=NAVY_LIGHT, outline=GOLD, width=5 * ss)

    # Double iridescent chest stars
    _draw_four_star(d, w * 0.5, 340, 62, 74, ss=ss, outline_w=4)
    _draw_four_star(d, w * 0.5, 515, 68, 80, ss=ss, outline_w=4)

    return _finish(img, w, h)


def _make_hand(side: str, w: int = 300, h: int = 240) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    # Palm + 4 curled fingers gripping downward over ledge
    d.rounded_rectangle(
        [52 * ss, 36 * ss, 248 * ss, 130 * ss],
        radius=44 * ss,
        fill=SKIN,
        outline=OUTLINE,
        width=5 * ss,
    )
    finger_x = [64, 108, 154, 200] if side == "l" else [56, 102, 148, 194]
    finger_h = [182, 206, 200, 174] if side == "l" else [174, 200, 206, 182]
    for fx, fh in zip(finger_x, finger_h):
        d.rounded_rectangle(
            [fx * ss, 86 * ss, (fx + 42) * ss, fh * ss],
            radius=20 * ss,
            fill=SKIN,
            outline=OUTLINE,
            width=5 * ss,
        )
    # Thumb tucked slightly inside
    tx = 216 if side == "l" else 42
    d.rounded_rectangle(
        [tx * ss, 72 * ss, (tx + 44) * ss, 152 * ss],
        radius=20 * ss,
        fill=SKIN_SHADOW,
        outline=OUTLINE,
        width=5 * ss,
    )
    return _finish(img, w, h)


def _make_face_base(w: int = 680, h: int = 660) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    cx, cy = w * 0.5 * ss, h * 0.48 * ss
    # Rounded anime face silhouette with gentle chin
    pts = [
        (cx - 255 * ss, cy - 45 * ss),
        (cx - 245 * ss, cy - 185 * ss),
        (cx - 140 * ss, cy - 265 * ss),
        (cx, cy - 280 * ss),
        (cx + 140 * ss, cy - 265 * ss),
        (cx + 245 * ss, cy - 185 * ss),
        (cx + 255 * ss, cy - 45 * ss),
        (cx + 225 * ss, cy + 115 * ss),
        (cx + 125 * ss, cy + 215 * ss),
        (cx, cy + 255 * ss),
        (cx - 125 * ss, cy + 215 * ss),
        (cx - 225 * ss, cy + 115 * ss),
    ]
    d.polygon(pts, fill=SKIN, outline=OUTLINE, width=6 * ss)
    # Soft forehead shadow & subtle nose dot
    d.ellipse([cx - 6 * ss, cy + 56 * ss, cx + 6 * ss, cy + 68 * ss], fill=(190, 128, 126, 200))
    return _finish(img, w, h)


def _make_blush(w: int = 560, h: int = 160) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    for cx in (110, w - 110):
        d.ellipse(
            [(cx - 72) * ss, 36 * ss, (cx + 72) * ss, 124 * ss],
            fill=(255, 138, 168, 115),
        )
    img = img.filter(ImageFilter.GaussianBlur(radius=14 * ss))
    d = ImageDraw.Draw(img)
    for cx in (110, w - 110):
        for offset in (-26, 0, 26):
            d.line(
                [(cx + offset - 10) * ss, 96 * ss, (cx + offset + 12) * ss, 62 * ss],
                fill=(255, 108, 146, 175),
                width=4 * ss,
            )
    return _finish(img, w, h)


def _make_sclera(w: int = 152, h: int = 128) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    d.ellipse([12 * ss, 14 * ss, (w - 12) * ss, (h - 14) * ss], fill=(255, 255, 255, 255))
    return _finish(img, w, h)


def _make_iris(color_outer: tuple[int, int, int, int], color_inner: tuple[int, int, int, int], w: int = 126, h: int = 136) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    cx, cy = w * 0.5 * ss, h * 0.5 * ss
    d.ellipse([10 * ss, 10 * ss, (w - 10) * ss, (h - 10) * ss], fill=color_outer, outline=OUTLINE, width=4 * ss)
    d.ellipse([22 * ss, 26 * ss, (w - 22) * ss, (h - 18) * ss], fill=color_inner)
    # Dark pupil
    d.ellipse([cx - 18 * ss, cy - 22 * ss, cx + 18 * ss, cy + 20 * ss], fill=(42, 24, 52, 255))
    # Specular highlights
    d.ellipse([cx - 28 * ss, cy - 34 * ss, cx - 8 * ss, cy - 12 * ss], fill=(255, 255, 255, 245))
    d.ellipse([cx + 12 * ss, cy + 16 * ss, cx + 26 * ss, cy + 30 * ss], fill=(255, 255, 255, 230))
    return _finish(img, w, h)


def _make_eyes_open_frame(w: int = 520, h: int = 210) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    for cx in (125, w - 125):
        # Upper lash arc
        d.arc(
            [(cx - 72) * ss, 62 * ss, (cx + 72) * ss, 178 * ss],
            start=190,
            end=350,
            fill=OUTLINE,
            width=12 * ss,
        )
        # Subtle lower lash arc
        d.arc(
            [(cx - 60) * ss, 98 * ss, (cx + 60) * ss, 184 * ss],
            start=18,
            end=162,
            fill=(86, 62, 104, 210),
            width=5 * ss,
        )
        # Eyebrow
        d.arc(
            [(cx - 58) * ss, 18 * ss, (cx + 58) * ss, 72 * ss],
            start=200,
            end=340,
            fill=(74, 54, 108, 255),
            width=5 * ss,
        )
    return _finish(img, w, h)


def _make_eyes_closed(w: int = 520, h: int = 210) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    for cx in (125, w - 125):
        d.arc(
            [(cx - 66) * ss, 86 * ss, (cx + 66) * ss, 160 * ss],
            start=12,
            end=168,
            fill=OUTLINE,
            width=10 * ss,
        )
        d.arc(
            [(cx - 58) * ss, 24 * ss, (cx + 58) * ss, 76 * ss],
            start=200,
            end=340,
            fill=(74, 54, 108, 255),
            width=5 * ss,
        )
    return _finish(img, w, h)


def _make_eyes_happy(w: int = 520, h: int = 210) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    for cx in (125, w - 125):
        d.arc(
            [(cx - 64) * ss, 76 * ss, (cx + 64) * ss, 166 * ss],
            start=194,
            end=346,
            fill=OUTLINE,
            width=11 * ss,
        )
        d.arc(
            [(cx - 54) * ss, 12 * ss, (cx + 54) * ss, 66 * ss],
            start=202,
            end=338,
            fill=(74, 54, 108, 255),
            width=5 * ss,
        )
    return _finish(img, w, h)


def _make_mouth_default(w: int = 160, h: int = 90) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    cx = w * 0.5
    d.arc([(cx - 42) * ss, 18 * ss, cx * ss, 62 * ss], start=15, end=175, fill=OUTLINE, width=6 * ss)
    d.arc([cx * ss, 18 * ss, (cx + 42) * ss, 62 * ss], start=5, end=165, fill=OUTLINE, width=6 * ss)
    return _finish(img, w, h)


def _make_mouth_happy(w: int = 170, h: int = 110) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    cx = w * 0.5
    d.chord(
        [(cx - 48) * ss, 16 * ss, (cx + 48) * ss, 92 * ss],
        start=0,
        end=180,
        fill=(242, 126, 152, 255),
        outline=OUTLINE,
        width=6 * ss,
    )
    return _finish(img, w, h)


def _make_side_hair(side: str, w: int = 380, h: int = 920) -> Image.Image:
    ss = 2
    mask = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    md = ImageDraw.Draw(mask)
    # Twin bun at upper outer corner + cheek-framing wavy lock
    bun_cx = w * (0.34 if side == "l" else 0.66)
    md.ellipse(
        [(bun_cx - 105) * ss, 20 * ss, (bun_cx + 105) * ss, 230 * ss],
        fill=(255, 255, 255, 255),
    )
    if side == "l":
        lock = [
            (w * 0.58, h * 0.14),
            (w * 0.80, h * 0.16),
            (w * 0.88, h * 0.52),
            (w * 0.64, h * 0.94),
            (w * 0.34, h * 0.78),
            (w * 0.24, h * 0.36),
        ]
    else:
        lock = [
            (w * 0.42, h * 0.14),
            (w * 0.20, h * 0.16),
            (w * 0.12, h * 0.52),
            (w * 0.36, h * 0.94),
            (w * 0.66, h * 0.78),
            (w * 0.76, h * 0.36),
        ]
    scaled = [(x * ss, y * ss) for x, y in lock]
    md.polygon(scaled, fill=(255, 255, 255, 255))
    colored = _apply_hair_gradient(mask)
    cd = ImageDraw.Draw(colored)
    cd.ellipse(
        [(bun_cx - 105) * ss, 20 * ss, (bun_cx + 105) * ss, 230 * ss],
        outline=OUTLINE,
        width=6 * ss,
    )
    cd.line(scaled + [scaled[0]], fill=OUTLINE, width=6 * ss, joint="curve")
    if side == "r":
        _draw_four_star(cd, w * 0.74, h * 0.62, 26, 36, ss=ss, outline_w=3)
    return _finish(colored, w, h)


def _make_front_hair(w: int = 860, h: int = 580) -> Image.Image:
    ss = 2
    mask = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    md = ImageDraw.Draw(mask)
    poly = [
        (w * 0.14, h * 0.66),
        (w * 0.08, h * 0.34),
        (w * 0.26, h * 0.08),
        (w * 0.50, h * 0.04),
        (w * 0.74, h * 0.08),
        (w * 0.92, h * 0.34),
        (w * 0.86, h * 0.70),
        (w * 0.74, h * 0.56),
        (w * 0.68, h * 0.76),
        (w * 0.57, h * 0.56),
        (w * 0.50, h * 0.74),
        (w * 0.43, h * 0.56),
        (w * 0.32, h * 0.76),
        (w * 0.26, h * 0.56),
    ]
    scaled = [(x * ss, y * ss) for x, y in poly]
    md.polygon(scaled, fill=(255, 255, 255, 255))
    colored = _apply_hair_gradient(mask)
    cd = ImageDraw.Draw(colored)
    cd.line(scaled + [scaled[0]], fill=OUTLINE, width=6 * ss, joint="curve")
    # Star hairclip on viewer's right
    _draw_four_star(cd, w * 0.80, h * 0.38, 108, 128, ss=ss, outline_w=5)
    _draw_four_star(cd, w * 0.71, h * 0.52, 34, 42, ss=ss, outline_w=3)
    return _finish(colored, w, h)


def _make_ear(side: str, w: int = 340, h: int = 380) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    if side == "l":
        outer = [(w * 0.18, h * 0.94), (w * 0.12, h * 0.12), (w * 0.88, h * 0.56), (w * 0.82, h * 0.96)]
        inner = [(w * 0.28, h * 0.86), (w * 0.24, h * 0.30), (w * 0.72, h * 0.64), (w * 0.68, h * 0.88)]
    else:
        outer = [(w * 0.82, h * 0.94), (w * 0.88, h * 0.12), (w * 0.12, h * 0.56), (w * 0.18, h * 0.96)]
        inner = [(w * 0.72, h * 0.86), (w * 0.76, h * 0.30), (w * 0.28, h * 0.64), (w * 0.32, h * 0.88)]
    d.polygon([(x * ss, y * ss) for x, y in outer], fill=HAIR_TOP, outline=OUTLINE, width=6 * ss)
    d.polygon([(x * ss, y * ss) for x, y in inner], fill=EAR_INNER)
    # Fluffy fur tufts
    fx = w * (0.48 if side == "l" else 0.52)
    d.ellipse([(fx - 56) * ss, h * 0.64 * ss, (fx + 56) * ss, h * 0.92 * ss], fill=EAR_FUR)
    return _finish(img, w, h)


def _make_ahoge(w: int = 240, h: int = 320) -> Image.Image:
    ss = 2
    img, d = _ss_canvas(w, h, ss)
    poly = [
        (w * 0.44, h * 0.96),
        (w * 0.34, h * 0.56),
        (w * 0.52, h * 0.20),
        (w * 0.84, h * 0.08),
        (w * 0.64, h * 0.32),
        (w * 0.52, h * 0.62),
        (w * 0.54, h * 0.96),
    ]
    scaled = [(x * ss, y * ss) for x, y in poly]
    d.polygon(scaled, fill=HAIR_TOP, outline=OUTLINE, width=5 * ss)
    return _finish(img, w, h)


def build_default_rig_config(layer_sizes: dict[str, tuple[int, int]]) -> dict[str, Any]:
    """Build rig.json matching the 3840x2160 4K design coordinate system."""
    def layer_entry(
        layer_id: str,
        x: float,
        y: float,
        anchor: tuple[float, float] = (0.5, 0.5),
        scale: float = 1.0,
        parallax: tuple[float, float] = (0.0, 0.0),
        spring: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        w, h = layer_sizes[layer_id]
        entry: dict[str, Any] = {
            "id": layer_id,
            "file": f"layers/{layer_id}.png",
            "width": w,
            "height": h,
            "x": x,
            "y": y,
            "scale": scale,
            "anchor": [anchor[0], anchor[1]],
            "parallax": [parallax[0], parallax[1]],
        }
        if spring is not None:
            entry["spring"] = spring
        return entry

    layers = [
        layer_entry("floating_star_l", 1060, 740, (0.5, 0.5), 1.0, (-0.35, -0.25)),
        layer_entry("floating_star_r", 2820, 1140, (0.5, 0.5), 1.0, (-0.35, -0.25)),
        layer_entry(
            "cat_tail",
            1020,
            2035,
            (0.68, 0.96),
            1.0,
            (-0.45, -0.20),
            {"cols": 6, "rows": 12, "pin": "bottom", "stiffness": 95, "damping": 7.5, "maxOffset": 160, "wind": 18},
        ),
        layer_entry(
            "back_hair_l",
            1550,
            820,
            (0.60, 0.08),
            1.0,
            (-0.65, -0.35),
            {"cols": 6, "rows": 10, "pin": "top", "stiffness": 115, "damping": 8.5, "maxOffset": 135, "wind": 36},
        ),
        layer_entry(
            "back_hair_r",
            2290,
            820,
            (0.40, 0.08),
            1.0,
            (-0.65, -0.35),
            {"cols": 6, "rows": 10, "pin": "top", "stiffness": 115, "damping": 8.5, "maxOffset": 135, "wind": 36},
        ),
        layer_entry("body", 1920, 1690, (0.5, 0.5), 1.0, (0.20, 0.12)),
        # Head-local coordinates (headGroup centered at 1920, 1140)
        layer_entry("face_base", 0, 0, (0.5, 0.5), 1.0, (0.45, 0.35)),
        layer_entry("blush", 0, 62, (0.5, 0.5), 1.0, (0.55, 0.42)),
        layer_entry("eye_l_sclera", -132, -8, (0.5, 0.5), 1.0, (0.60, 0.45)),
        layer_entry("eye_r_sclera", 132, -8, (0.5, 0.5), 1.0, (0.60, 0.45)),
        layer_entry("eye_l_iris", -132, -8, (0.5, 0.5), 1.0, (0.60, 0.45)),
        layer_entry("eye_r_iris", 132, -8, (0.5, 0.5), 1.0, (0.60, 0.45)),
        layer_entry("eyes_open_frame", 0, -24, (0.5, 0.5), 1.0, (0.65, 0.48)),
        layer_entry("eyes_closed", 0, -22, (0.5, 0.5), 1.0, (0.65, 0.48)),
        layer_entry("eyes_happy", 0, -24, (0.5, 0.5), 1.0, (0.65, 0.48)),
        layer_entry("mouth_default", 0, 148, (0.5, 0.5), 1.0, (0.62, 0.46)),
        layer_entry("mouth_happy", 0, 152, (0.5, 0.5), 1.0, (0.62, 0.46)),
        layer_entry(
            "side_hair_l",
            -295,
            -210,
            (0.55, 0.10),
            1.0,
            (0.75, 0.52),
            {"cols": 5, "rows": 10, "pin": "top", "stiffness": 135, "damping": 9.0, "maxOffset": 105, "wind": 28},
        ),
        layer_entry(
            "side_hair_r",
            295,
            -210,
            (0.45, 0.10),
            1.0,
            (0.75, 0.52),
            {"cols": 5, "rows": 10, "pin": "top", "stiffness": 135, "damping": 9.0, "maxOffset": 105, "wind": 28},
        ),
        layer_entry(
            "front_hair",
            0,
            -425,
            (0.5, 0.08),
            1.0,
            (0.88, 0.60),
            {"cols": 7, "rows": 8, "pin": "top", "stiffness": 165, "damping": 10.5, "maxOffset": 65, "wind": 16},
        ),
        layer_entry(
            "ear_l",
            -230,
            -265,
            (0.55, 0.92),
            1.0,
            (0.82, 0.58),
            {"cols": 5, "rows": 6, "pin": "bottom", "stiffness": 190, "damping": 10.0, "maxOffset": 48, "wind": 7},
        ),
        layer_entry(
            "ear_r",
            230,
            -265,
            (0.45, 0.92),
            1.0,
            (0.82, 0.58),
            {"cols": 5, "rows": 6, "pin": "bottom", "stiffness": 190, "damping": 10.0, "maxOffset": 48, "wind": 7},
        ),
        layer_entry(
            "ahoge",
            0,
            -425,
            (0.48, 0.95),
            1.0,
            (0.95, 0.65),
            {"cols": 4, "rows": 7, "pin": "bottom", "stiffness": 120, "damping": 6.0, "maxOffset": 105, "wind": 34},
        ),
        layer_entry("hand_l", 1435, LEDGE_Y + 30, (0.5, 0.5), 1.0, (0.12, 0.08)),
        layer_entry("hand_r", 2405, LEDGE_Y + 30, (0.5, 0.5), 1.0, (0.12, 0.08)),
    ]

    return {
        "source": "placeholder",
        "modelName": "gemini",
        "designWidth": DESIGN_W,
        "designHeight": DESIGN_H,
        "modelScale": 1.19,
        "ledgeY": LEDGE_Y,
        "headCenter": [1920, 1140],
        "bottomBar": {"color": "#DDE1E6", "heightRatio": 0.072},
        "eyeBounds": {"maxOffsetX": 26, "maxOffsetY": 16},
        "headpatZone": {"x": 1680, "y": 640, "width": 480, "height": 240},
        "layers": {entry["id"]: entry for entry in layers},
    }


def build_raw_rig_config(
    layer_sizes: dict[str, tuple[int, int]],
    eye_offsets: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """Build calibrated rig.json for the real high-resolution Nano Banana 3 split layers."""
    def layer_entry(
        layer_id: str,
        x: float,
        y: float,
        anchor: tuple[float, float] = (0.5, 0.5),
        scale: float = 1.0,
        parallax: tuple[float, float] = (0.0, 0.0),
        spring: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        w, h = layer_sizes[layer_id]
        entry: dict[str, Any] = {
            "id": layer_id,
            "file": f"layers/{layer_id}.png",
            "width": w,
            "height": h,
            "x": x,
            "y": y,
            "scale": scale,
            "anchor": [anchor[0], anchor[1]],
            "parallax": [parallax[0], parallax[1]],
        }
        if spring is not None:
            entry["spring"] = spring
        return entry

    eye_frame_scale = 0.565
    eye_frame_x = 0.0
    eye_frame_y = 16.0
    l_dx, l_dy = eye_offsets["l"]
    r_dx, r_dy = eye_offsets["r"]
    l_cx = eye_frame_x + l_dx * eye_frame_scale + 8.0
    l_cy = eye_frame_y + l_dy * eye_frame_scale
    r_cx = eye_frame_x + r_dx * eye_frame_scale - 8.0
    r_cy = eye_frame_y + r_dy * eye_frame_scale

    layers = [
        layer_entry("floating_star_l", 920, 580, (0.5, 0.5), 0.72, (-0.35, -0.25)),
        layer_entry("floating_star_r", 2880, 1050, (0.5, 0.5), 0.62, (-0.35, -0.25)),
        layer_entry(
            "cat_tail",
            980,
            2045,
            (0.76, 0.96),
            0.57,
            (-0.45, -0.20),
            {"cols": 6, "rows": 12, "pin": "bottom", "stiffness": 95, "damping": 7.5, "maxOffset": 170, "wind": 18},
        ),
        layer_entry(
            "back_hair_l",
            1720,
            760,
            (0.86, 0.08),
            1.02,
            (-0.65, -0.35),
            {"cols": 6, "rows": 10, "pin": "top", "stiffness": 115, "damping": 8.5, "maxOffset": 140, "wind": 36},
        ),
        layer_entry(
            "back_hair_r",
            2120,
            760,
            (0.14, 0.08),
            1.02,
            (-0.65, -0.35),
            {"cols": 6, "rows": 10, "pin": "top", "stiffness": 115, "damping": 8.5, "maxOffset": 140, "wind": 36},
        ),
        layer_entry("body", 1920, 1695, (0.5, 0.5), 0.56, (0.20, 0.12)),
        # Head-local coordinates (headGroup centered at 1920, 1068)
        layer_entry("face_base", 0, -25, (0.5, 0.5), 0.54, (0.45, 0.35)),
        layer_entry("blush", 0, 145, (0.5, 0.5), 0.64, (0.55, 0.42)),
        layer_entry("eye_l_sclera", round(l_cx - 8.0, 1), round(l_cy, 1), (0.5, 0.5), eye_frame_scale, (0.65, 0.48)),
        layer_entry("eye_r_sclera", round(r_cx + 8.0, 1), round(r_cy, 1), (0.5, 0.5), eye_frame_scale, (0.65, 0.48)),
        layer_entry("eye_l_iris", round(l_cx, 1), round(l_cy, 1), (0.5, 0.5), 0.61, (0.60, 0.45)),
        layer_entry("eye_r_iris", round(r_cx, 1), round(r_cy, 1), (0.5, 0.5), 0.61, (0.60, 0.45)),
        layer_entry("eyes_open_frame", eye_frame_x, eye_frame_y, (0.5, 0.5), eye_frame_scale, (0.65, 0.48)),
        layer_entry("eyes_closed", eye_frame_x, eye_frame_y - 2, (0.5, 0.5), eye_frame_scale, (0.65, 0.48)),
        layer_entry("eyes_happy", eye_frame_x, eye_frame_y - 4, (0.5, 0.5), eye_frame_scale, (0.65, 0.48)),
        layer_entry("mouth_default", 0, 204, (0.5, 0.5), 0.62, (0.62, 0.46)),
        layer_entry("mouth_happy", 0, 222, (0.5, 0.5), 0.60, (0.62, 0.46)),
        layer_entry(
            "ear_l",
            -232,
            -285,
            (0.66, 0.92),
            0.98,
            (0.82, 0.58),
            {"cols": 5, "rows": 6, "pin": "bottom", "stiffness": 190, "damping": 10.0, "maxOffset": 52, "wind": 7},
        ),
        layer_entry(
            "ear_r",
            232,
            -285,
            (0.34, 0.92),
            0.98,
            (0.82, 0.58),
            {"cols": 5, "rows": 6, "pin": "bottom", "stiffness": 190, "damping": 10.0, "maxOffset": 52, "wind": 7},
        ),
        layer_entry(
            "side_hair_l",
            -300,
            -360,
            (0.78, 0.14),
            1.05,
            (0.75, 0.52),
            {"cols": 5, "rows": 10, "pin": "top", "stiffness": 135, "damping": 9.0, "maxOffset": 115, "wind": 28},
        ),
        layer_entry(
            "side_hair_r",
            300,
            -360,
            (0.22, 0.14),
            1.05,
            (0.75, 0.52),
            {"cols": 5, "rows": 10, "pin": "top", "stiffness": 135, "damping": 9.0, "maxOffset": 115, "wind": 28},
        ),
        layer_entry(
            "front_hair",
            16,
            -575,
            (0.47, 0.08),
            1.54,
            (0.88, 0.60),
            {
                "cols": 12,
                "rows": 12,
                "pin": "top",
                "stiffness": 165,
                "damping": 10.5,
                "maxOffset": 72,
                "wind": 16,
                "rigidRegion": {"u0": 0.68, "v0": 0.19, "u1": 1.0, "v1": 0.70, "sway": 0.05, "feather": 0.15},
            },
        ),
        layer_entry(
            "ahoge",
            10,
            -555,
            (0.24, 0.92),
            0.88,
            (0.95, 0.65),
            {"cols": 4, "rows": 7, "pin": "bottom", "stiffness": 120, "damping": 6.0, "maxOffset": 110, "wind": 34},
        ),
        layer_entry("hand_l", 1295, LEDGE_Y + 26, (0.5, 0.42), 0.76, (0.12, 0.08)),
        layer_entry("hand_r", 2545, LEDGE_Y + 26, (0.5, 0.42), 0.76, (0.12, 0.08)),
    ]

    return {
        "source": "raw",
        "modelName": "gemini",
        "designWidth": DESIGN_W,
        "designHeight": DESIGN_H,
        "modelScale": 1.0,
        "ledgeY": LEDGE_Y,
        "headCenter": [1920, 1068],
        "bottomBar": {"color": "#DDE1E6", "heightRatio": 0.072},
        "eyeBounds": {"maxOffsetX": 26, "maxOffsetY": 16},
        "headpatZone": {"x": 1670, "y": 440, "width": 500, "height": 230},
        "layers": {entry["id"]: entry for entry in layers},
    }


def generate_placeholders() -> dict[str, tuple[int, int]]:
    LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    generators: dict[str, Image.Image] = {
        "floating_star_l": _make_floating_star(),
        "floating_star_r": _make_floating_star(),
        "cat_tail": _make_cat_tail(),
        "back_hair_l": _make_back_hair("l"),
        "back_hair_r": _make_back_hair("r"),
        "body": _make_body(),
        "face_base": _make_face_base(),
        "blush": _make_blush(),
        "eye_l_sclera": _make_sclera(),
        "eye_r_sclera": _make_sclera(),
        "eye_l_iris": _make_iris(IRIS_PINK_OUTER, IRIS_PINK_INNER),
        "eye_r_iris": _make_iris(IRIS_GOLD_OUTER, IRIS_GOLD_INNER),
        "eyes_open_frame": _make_eyes_open_frame(),
        "eyes_closed": _make_eyes_closed(),
        "eyes_happy": _make_eyes_happy(),
        "mouth_default": _make_mouth_default(),
        "mouth_happy": _make_mouth_happy(),
        "side_hair_l": _make_side_hair("l"),
        "side_hair_r": _make_side_hair("r"),
        "front_hair": _make_front_hair(),
        "ear_l": _make_ear("l"),
        "ear_r": _make_ear("r"),
        "ahoge": _make_ahoge(),
        "hand_l": _make_hand("l"),
        "hand_r": _make_hand("r"),
    }
    sizes: dict[str, tuple[int, int]] = {}
    for layer_id, img in generators.items():
        out_path = LAYERS_DIR / f"{layer_id}.png"
        img.save(out_path, "PNG")
        sizes[layer_id] = img.size
    return sizes


def split_spritesheet(src_path: Path, output_names: list[str], padding: int = 8) -> list[Path]:
    """Slice a transparent RGBA sprite sheet into individual tight-cropped PNGs by connected components."""
    im = Image.open(src_path).convert("RGBA")
    arr = np.array(im)
    mask = arr[:, :, 3] > 20
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    boxes: list[tuple[int, int, int, int, int]] = []

    for y in range(h):
        for x in range(w):
            if mask[y, x] and not visited[y, x]:
                q = deque([(y, x)])
                visited[y, x] = True
                min_x = max_x = x
                min_y = max_y = y
                area = 0
                while q:
                    cy, cx = q.popleft()
                    area += 1
                    min_x = min(min_x, cx)
                    max_x = max(max_x, cx)
                    min_y = min(min_y, cy)
                    max_y = max(max_y, cy)
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                if area > 120:
                    boxes.append((min_x, min_y, max_x + 1, max_y + 1, area))

    boxes.sort(key=lambda b: (b[1] // 200, b[0]))
    saved: list[Path] = []
    for name, (x0, y0, x1, y1, _) in zip(output_names, boxes):
        crop = im.crop((max(0, x0 - padding), max(0, y0 - padding), min(w, x1 + padding), min(h, y1 + padding)))
        out = RAW_PARTS_DIR / f"{name}.png"
        crop.save(out, "PNG")
        saved.append(out)
    return saved


SHEET_LAYOUTS: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "sheet_side_hair.png": {
        "side_hair_l": (0.0, 0.0, 0.5, 1.0),
        "side_hair_r": (0.5, 0.0, 1.0, 1.0),
    },
    "sheet_ears_ahoge_stars.png": {
        "ear_l": (0.0, 0.0, 620 / 2720, 1.0),
        "ear_r": (620 / 2720, 0.0, 1200 / 2720, 1.0),
        "ahoge": (1200 / 2720, 0.0, 1720 / 2720, 1.0),
        "floating_star_l": (1720 / 2720, 0.0, 2100 / 2720, 1.0),
        "floating_star_r": (2100 / 2720, 0.0, 1.0, 1.0),
    },
    "sheet_hands_mouth_blush.png": {
        "hand_l": (0.0, 0.0, 900 / 2720, 800 / 1530),
        "hand_r": (900 / 2720, 0.0, 1750 / 2720, 800 / 1530),
        "blush": (1750 / 2720, 0.0, 1.0, 800 / 1530),
        "mouth_default": (0.0, 800 / 1530, 0.5, 1.0),
        "mouth_happy": (0.5, 800 / 1530, 1.0, 1.0),
    },
    "sheet_eyes.png": {
        "eye_l_iris": (0.0, 0.0, 720 / 2720, 0.5),
        "eye_r_iris": (720 / 2720, 0.0, 0.5, 0.5),
        "eyes_open_frame": (0.5, 0.0, 1.0, 0.5),
        "eyes_closed": (0.0, 0.5, 0.5, 1.0),
        "eyes_happy": (0.5, 0.5, 1.0, 1.0),
    },
}


def _clean_and_crop(im: Image.Image, alpha_thresh: int = 8, pad: int = 12) -> Image.Image:
    arr = np.array(im.convert("RGBA"))
    alpha = arr[:, :, 3]
    if int((alpha == 0).sum()) == 0:
        raise ValueError("Image has no transparent background pixels (alpha == 0 count is 0)")
    arr[alpha < alpha_thresh, 3] = 0
    cleaned = Image.fromarray(arr, mode="RGBA")
    bbox = cleaned.getchannel("A").point(lambda v: 255 if v > alpha_thresh else 0).getbbox()
    if bbox:
        w, h = cleaned.size
        cleaned = cleaned.crop(
            (max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(w, bbox[2] + pad), min(h, bbox[3] + pad))
        )
    return cleaned


def _clean_face_base(im: Image.Image) -> Image.Image:
    """Preserve full cheeks while surgically removing outer human ear lobes & upper bald dome."""
    arr = np.array(im.convert("RGBA"))
    h, w = arr.shape[:2]
    alpha = arr[:, :, 3].astype(np.float32)

    # 1. Softly fade upper scalp dome (y_frac < 0.28)
    top_cut = int(h * 0.21)
    fade_end = int(h * 0.28)
    alpha[:top_cut, :] = 0.0
    for y in range(top_cut, fade_end):
        t = (y - top_cut) / max(1, fade_end - top_cut)
        alpha[y, :] *= t

    # 2. Surgically erase only pixels outside the smooth cheek-jawline curve in ear band (0.49..0.74)
    y_knots = [0.49, 0.53, 0.58, 0.63, 0.69, 0.74]
    x_knots = [0.214, 0.230, 0.248, 0.264, 0.285, 0.306]
    feather = 4.0
    xs = np.arange(w, dtype=np.float32)
    y_start = int(h * 0.49)
    y_end = min(h, int(h * 0.74) + 1)
    for y in range(y_start, y_end):
        cut_l = float(np.interp(y / max(1, h), y_knots, x_knots)) * w
        cut_r = w - cut_l
        mask_l = np.clip((xs - (cut_l - feather)) / feather, 0.0, 1.0)
        mask_r = np.clip(((cut_r + feather) - xs) / feather, 0.0, 1.0)
        alpha[y, :] *= np.minimum(mask_l, mask_r)

    arr[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def _derive_scleras_from_frame(frame_img: Image.Image) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[float, float]]]:
    """Derive curved almond eye_l_sclera and eye_r_sclera masks hugging the actual lash contours."""
    arr = np.array(frame_img.convert("RGBA"))
    a = arr[:, :, 3]
    h, w = a.shape
    frame_cx, frame_cy = w * 0.5, h * 0.5
    brow_cutoff = int(h * 0.29)

    sizes: dict[str, tuple[int, int]] = {}
    offsets: dict[str, tuple[float, float]] = {}

    for side, x_start, x_end in (("l", 0, w // 2), ("r", w // 2, w)):
        sub = a[brow_cutoff:, x_start:x_end]
        _, xs_all = np.where(sub > 80)
        sx0 = x_start + int(xs_all.min())
        sx1 = x_start + int(xs_all.max())
        span = max(1, sx1 - sx0)
        if side == "l":
            in_x0 = int(round(sx0 + span * 0.19))
            in_x1 = int(round(sx1 - span * 0.04))
        else:
            in_x0 = int(round(sx0 + span * 0.04))
            in_x1 = int(round(sx1 - span * 0.19))

        # Sample per-column upper lash inner edge and lower lash inner edge
        upper_curve: list[tuple[float, float]] = []
        lower_curve: list[tuple[float, float]] = []
        for x in range(in_x0, in_x1 + 1):
            col_ys = np.where(a[brow_cutoff:, x] > 100)[0] + brow_cutoff
            if len(col_ys) == 0:
                continue
            diffs = np.diff(col_ys)
            splits = np.where(diffs > 55)[0]
            if len(splits):
                bi = int(splits[np.argmax(diffs[splits])])
                upper_curve.append((float(x), float(col_ys[bi]) - 4.0))
                lower_curve.append((float(x), float(col_ys[bi + 1]) + 2.0))
            else:
                # Only upper lash present near corners; estimate upper arch
                if col_ys.min() < h * 0.72:
                    upper_curve.append((float(x), float(col_ys.max()) - 4.0))

        top_min_y = min(p[1] for p in upper_curve) if upper_curve else float(brow_cutoff + 45)
        bot_max_y = max(p[1] for p in lower_curve) if lower_curve else float(h - 18)
        cy_eye = (top_min_y + bot_max_y) * 0.5
        rx = (in_x1 - in_x0) * 0.5
        ry = (bot_max_y - top_min_y) * 0.5
        cx_eye = (in_x0 + in_x1) * 0.5

        pad = 8
        sw = (in_x1 - in_x0) + pad * 2
        sh = int(round(bot_max_y - top_min_y)) + pad * 2
        # Build per-pixel curved almond mask inside upper & lower lash curves
        yy_grid, xx_grid = np.mgrid[0:sh, 0:sw].astype(np.float32)
        gx = xx_grid - pad + in_x0
        gy = yy_grid - pad + top_min_y

        # Smooth cosine/superellipse almond contour (narrower at corners so zero corner poke-out)
        nx = np.clip((gx - cx_eye) / max(1.0, rx), -1.2, 1.2)
        # Upper arch rises gently; lower eyelid tapers tighter at outer/inner corners
        arch = np.sqrt(np.clip(1.0 - nx * nx, 0.0, 1.0))
        y_top_col = cy_eye - ry * np.power(arch, 0.85)
        y_bot_col = cy_eye + ry * np.power(arch, 1.15)
        dist_inside = np.minimum(gy - y_top_col, y_bot_col - gy)
        alpha_arr = np.where(np.abs(nx) < 1.0, np.clip((dist_inside + 1.5) / 2.5, 0.0, 1.0) * 255.0, 0.0)

        s_arr = np.zeros((sh, sw, 4), dtype=np.uint8)
        y_norm = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
        shade = np.clip((0.28 - y_norm) / 0.28, 0.0, 1.0)
        s_arr[:, :, 0] = np.clip(255 - shade * 18, 0, 255).astype(np.uint8)
        s_arr[:, :, 1] = np.clip(255 - shade * 22, 0, 255).astype(np.uint8)
        s_arr[:, :, 2] = np.clip(255 - shade * 4, 0, 255).astype(np.uint8)
        s_arr[:, :, 3] = alpha_arr.astype(np.uint8)

        sclera_final = Image.fromarray(s_arr, mode="RGBA")
        sclera_final.save(LAYERS_DIR / f"eye_{side}_sclera.png", "PNG")

        sizes[f"eye_{side}_sclera"] = sclera_final.size
        offsets[side] = (cx_eye - frame_cx, cy_eye - frame_cy)

    return sizes, offsets


def process_raw_parts() -> tuple[dict[str, tuple[int, int]], dict[str, tuple[float, float]]]:
    """Slice sprite sheets, validate RGBA transparency, deduplicate hair, and derive eye scleras."""
    LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_PARTS_DIR.exists():
        raise FileNotFoundError(f"Raw parts directory not found: {RAW_PARTS_DIR}")

    raw_images: dict[str, Image.Image] = {}

    # 1. Slice known sprite sheets first
    for sheet_name, regions in SHEET_LAYOUTS.items():
        sheet_path = RAW_PARTS_DIR / sheet_name
        if not sheet_path.exists():
            continue
        sheet_im = Image.open(sheet_path).convert("RGBA")
        sw, sh = sheet_im.size
        for layer_id, (fx0, fy0, fx1, fy1) in regions.items():
            box = (int(round(fx0 * sw)), int(round(fy0 * sh)), int(round(fx1 * sw)), int(round(fy1 * sh)))
            raw_images[layer_id] = sheet_im.crop(box)

    # 2. Standalone PNGs take priority over sheet slices (ignore non-canonical backup files)
    valid_ids = {
        "floating_star_l", "floating_star_r", "cat_tail", "back_hair_l", "back_hair_r", "body",
        "face_base", "blush", "eye_l_sclera", "eye_r_sclera", "eye_l_iris", "eye_r_iris",
        "eyes_open_frame", "eyes_closed", "eyes_happy", "mouth_default", "mouth_happy",
        "side_hair_l", "side_hair_r", "front_hair", "ear_l", "ear_r", "ahoge", "hand_l", "hand_r",
    }
    for png in sorted(RAW_PARTS_DIR.glob("*.png")):
        if png.name in SHEET_LAYOUTS or png.name.startswith("sheet_") or png.stem not in valid_ids:
            continue
        raw_images[png.stem] = Image.open(png).convert("RGBA")

    # Prefer symmetric clean back_hair.png for both back_hair_l and mirrored back_hair_r
    sym_back_hair = RAW_PARTS_DIR / "back_hair.png"
    if sym_back_hair.exists():
        bh_im = Image.open(sym_back_hair).convert("RGBA")
        raw_images["back_hair_l"] = bh_im
        raw_images["back_hair_r"] = bh_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    sizes: dict[str, tuple[int, int]] = {}
    cleaned_map: dict[str, Image.Image] = {}
    for layer_id, im in raw_images.items():
        if layer_id == "face_base":
            im = _clean_face_base(im)
        thresh = 2 if layer_id == "blush" else 8
        cleaned = _clean_and_crop(im, alpha_thresh=thresh, pad=12)
        cleaned.save(LAYERS_DIR / f"{layer_id}.png", "PNG")
        sizes[layer_id] = cleaned.size
        cleaned_map[layer_id] = cleaned

    eye_offsets: dict[str, tuple[float, float]] = {"l": (-185.0, 0.0), "r": (185.0, 0.0)}
    if "eyes_open_frame" in cleaned_map:
        sclera_sizes, eye_offsets = _derive_scleras_from_frame(cleaned_map["eyes_open_frame"])
        sizes.update(sclera_sizes)
    else:
        for fallback in ("eye_l_sclera", "eye_r_sclera"):
            if fallback not in sizes and (LAYERS_DIR / f"{fallback}.png").exists():
                sizes[fallback] = Image.open(LAYERS_DIR / f"{fallback}.png").size

    return sizes, eye_offsets


def render_preview(rig: dict[str, Any], out_path: Path, happy: bool = False) -> Image.Image:
    """Render a static composite preview of rig.json including the bottom blue bar."""
    canvas = Image.new("RGBA", (DESIGN_W, DESIGN_H), (255, 255, 255, 255))
    hx, hy = rig["headCenter"]
    head_layers = {
        "face_base",
        "blush",
        "eye_l_sclera",
        "eye_r_sclera",
        "eye_l_iris",
        "eye_r_iris",
        "eyes_open_frame",
        "eyes_happy",
        "mouth_default",
        "mouth_happy",
        "ear_l",
        "ear_r",
        "side_hair_l",
        "side_hair_r",
        "front_side_hair_l",
        "front_side_hair_r",
        "front_hair",
        "ahoge",
    }
    back_order = ["floating_star_l", "floating_star_r", "cat_tail", "back_hair_l", "back_hair_r"]
    if happy:
        head_order = [
            "face_base",
            "blush",
            "eyes_happy",
            "mouth_happy",
            "front_side_hair_l",
            "front_side_hair_r",
            "ear_l",
            "ear_r",
            "front_hair",
            "ahoge",
        ]
    else:
        head_order = [
            "face_base",
            "eye_l_sclera",
            "eye_r_sclera",
            "eye_l_iris",
            "eye_r_iris",
            "eyes_open_frame",
            "mouth_default",
            "front_side_hair_l",
            "front_side_hair_r",
            "ear_l",
            "ear_r",
            "front_hair",
            "ahoge",
        ]
    front_order = ["hand_l", "hand_r"]

    def compute_box(lid: str, offset_x: float = 0.0, offset_y: float = 0.0) -> tuple[Image.Image, int, int] | None:
        cfg = rig["layers"].get(lid)
        if not cfg:
            return None
        model_scale = float(rig.get("modelScale", 1.0))
        origin_x = DESIGN_W * 0.5 * (1.0 - model_scale)
        origin_y = rig["ledgeY"] * (1.0 - model_scale)
        im = Image.open(OUT_DIR / cfg["file"]).convert("RGBA")
        if lid == "blush":
            arr = np.array(im)
            arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * 0.85).astype(np.uint8)
            im = Image.fromarray(arr, mode="RGBA")
        sx_total = float(cfg.get("scaleX", cfg["scale"])) * model_scale
        sy_total = float(cfg.get("scaleY", cfg["scale"])) * model_scale
        if sx_total != 1.0 or sy_total != 1.0:
            im = im.resize(
                (max(1, int(round(im.width * sx_total))), max(1, int(round(im.height * sy_total)))),
                Image.Resampling.LANCZOS,
            )
        ax, ay = cfg["anchor"]
        px = int(round(origin_x + (offset_x + cfg["x"]) * model_scale - im.width * ax))
        py = int(round(origin_y + (offset_y + cfg["y"]) * model_scale - im.height * ay))
        return im, px, py

    def paste_layer(lid: str, offset_x: float = 0.0, offset_y: float = 0.0) -> None:
        res = compute_box(lid, offset_x, offset_y)
        if res is None:
            return
        im, px, py = res
        canvas.alpha_composite(im, (px, py))

    for lid in back_order:
        paste_layer(lid)
    for lid in ("side_hair_l", "side_hair_r"):
        paste_layer(lid, hx, hy)
    paste_layer("body")
    for lid in head_order:
        if lid in ("eye_l_iris", "eye_r_iris"):
            side = "l" if lid == "eye_l_iris" else "r"
            scl_res = compute_box(f"eye_{side}_sclera", hx, hy)
            iris_res = compute_box(lid, hx, hy)
            if scl_res and iris_res:
                scl_im, sx, sy = scl_res
                iris_im, ix, iy = iris_res
                buf = Image.new("RGBA", (DESIGN_W, DESIGN_H), (0, 0, 0, 0))
                buf.alpha_composite(iris_im, (ix, iy))
                m_buf = Image.new("L", (DESIGN_W, DESIGN_H), 0)
                m_buf.paste(scl_im.getchannel("A"), (sx, sy))
                barr = np.array(buf)
                barr[:, :, 3] = np.minimum(barr[:, :, 3], np.array(m_buf))
                canvas.alpha_composite(Image.fromarray(barr, mode="RGBA"), (0, 0))
            continue
        if lid in head_layers:
            paste_layer(lid, hx, hy)

    # Blue bottom bar between shoulders/tail and gripping hands
    bar_draw = ImageDraw.Draw(canvas)
    bar_hex = rig["bottomBar"]["color"].lstrip("#")
    bar_rgb = tuple(int(bar_hex[i : i + 2], 16) for i in (0, 2, 4)) + (255,)
    bar_draw.rectangle([0, rig["ledgeY"], DESIGN_W, DESIGN_H], fill=bar_rgb)

    for lid in front_order:
        paste_layer(lid)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    preview = canvas.resize((1280, 720), Image.Resampling.LANCZOS)
    preview.save(out_path, "PNG")
    return preview


def render_comparison(rig: dict[str, Any], out_path: Path) -> None:
    """Save side-by-side comparison: bust_ref.png on blue bar (left) vs assembled rig (right)."""
    assembled = render_preview(rig, out_path, happy=False)
    ref_path = ROOT / "chara" / "gemini" / "bust_ref.png"
    if not ref_path.exists():
        return

    ref_canvas = Image.new("RGBA", (1280, 720), (255, 255, 255, 255))
    ref_im = Image.open(ref_path).convert("RGBA").resize((1280, 720), Image.Resampling.LANCZOS)
    bar_hex = rig["bottomBar"]["color"].lstrip("#")
    bar_rgb = tuple(int(bar_hex[i : i + 2], 16) for i in (0, 2, 4)) + (255,)
    ledge_y_720 = int(round(720 * (1.0 - rig["bottomBar"]["heightRatio"])))
    ImageDraw.Draw(ref_canvas).rectangle([0, ledge_y_720, 1280, 720], fill=bar_rgb)
    ref_canvas.alpha_composite(ref_im, (0, 0))

    side_by_side = Image.new("RGBA", (2560, 720), (255, 255, 255, 255))
    side_by_side.alpha_composite(ref_canvas, (0, 0))
    side_by_side.alpha_composite(assembled, (1280, 0))
    ImageDraw.Draw(side_by_side).line([(1280, 0), (1280, 720)], fill=(180, 180, 200, 255), width=3)
    side_by_side.save(out_path, "PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process layers and generate rig.json for Gemini 2.5D")
    parser.add_argument("--mode", choices=("placeholder", "raw"), default="placeholder")
    parser.add_argument("--reset-rig", action="store_true", help="Regenerate rig.json defaults for the selected mode")
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument("--compare-ref", action="store_true")
    parser.add_argument("--happy-preview", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "placeholder":
        sizes = generate_placeholders()
        rig = build_default_rig_config(sizes)
    else:
        sizes, eye_offsets = process_raw_parts()
        existing_source = None
        if RIG_PATH.exists():
            existing = json.loads(RIG_PATH.read_text(encoding="utf-8"))
            existing_source = existing.get("source")
        if args.reset_rig or not RIG_PATH.exists() or existing_source != "raw":
            rig = build_raw_rig_config(sizes, eye_offsets)
        else:
            rig = existing
            for lid, (w, h) in sizes.items():
                if lid in rig["layers"]:
                    rig["layers"][lid]["width"] = w
                    rig["layers"][lid]["height"] = h

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RIG_PATH.write_text(json.dumps(rig, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exported {len(sizes)} layers to {LAYERS_DIR} and wrote {RIG_PATH}")

    if args.preview is not None:
        if args.compare_ref:
            render_comparison(rig, args.preview)
        else:
            render_preview(rig, args.preview)
        print(f"Saved preview image to {args.preview}")
    if args.happy_preview is not None:
        render_preview(rig, args.happy_preview, happy=True)
        print(f"Saved happy preview image to {args.happy_preview}")


if __name__ == "__main__":
    main()

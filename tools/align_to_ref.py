"""Programmatic evaluator & coordinate-descent optimizer aligning rig.json to bust_ref.png.

Outputs:
  - Quantitative BEFORE vs AFTER alignment scorecard (IoUs, SSIM, RGB MAE, NCC,
    hair redundancy %, and 4K landmark deltas)
  - Updated public/models/gemini/rig.json
  - Visual 3-panel diff map (reference | assembled | Green/Red/Blue error heatmap)
  - Happy headpat expression preview
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
REF_PATH = ROOT / "chara" / "gemini" / "bust_ref.png"
OUT_DIR = ROOT / "public" / "models" / "gemini"
RIG_PATH = OUT_DIR / "rig.json"
SCRATCH_DIR = Path(
    r"C:\Users\31056\.gemini\antigravity\brain\8713d919-112a-4441-8730-d190e947dbe7\scratch"
)

DESIGN_W = 3840
DESIGN_H = 2160


def load_layer_images(rig: dict[str, Any]) -> dict[str, Image.Image]:
    imgs: dict[str, Image.Image] = {}
    for lid, cfg in rig["layers"].items():
        imgs[lid] = Image.open(OUT_DIR / cfg["file"]).convert("RGBA")
    return imgs


def prepare_reference_rgba(out_w: int, out_h: int) -> tuple[np.ndarray, float]:
    """Load bust_ref.png centered horizontally at x = out_w / 2 (matching symmetrical rig)."""
    ref_raw = Image.open(REF_PATH).convert("RGBA")
    rw, rh = ref_raw.size
    arr = np.array(ref_raw)
    a = arr[:, :, 3] > 20
    # Estimate true face center X using warm skin around face region (y=35%..62%)
    band_rgba = arr[int(rh * 0.35) : int(rh * 0.62), int(rw * 0.38) : int(rw * 0.62)]
    face_band = a[int(rh * 0.35) : int(rh * 0.62), int(rw * 0.38) : int(rw * 0.62)]
    br = band_rgba[:, :, 0].astype(np.int32)
    bg = band_rgba[:, :, 1].astype(np.int32)
    bb = band_rgba[:, :, 2].astype(np.int32)
    skin = (br > 220) & (bg > 165) & (bb > 160) & ((br - bb) > 12) & face_band
    _, xs = np.where(skin)
    face_cx_raw = int(rw * 0.38) + float(xs.mean()) if len(xs) else rw * 0.5
    shift_4k = DESIGN_W * 0.5 - face_cx_raw * (DESIGN_W / rw)

    ref_4k = ref_raw.resize((DESIGN_W, DESIGN_H), Image.Resampling.LANCZOS)
    centered_4k = Image.new("RGBA", (DESIGN_W, DESIGN_H), (0, 0, 0, 0))
    centered_4k.alpha_composite(ref_4k, (int(round(shift_4k)), 0))
    scaled = centered_4k.resize((out_w, out_h), Image.Resampling.LANCZOS)
    return np.array(scaled), shift_4k


class FastCompositor:
    def __init__(self, layer_imgs: dict[str, Image.Image]) -> None:
        self.layer_imgs = layer_imgs
        self._resize_cache: dict[tuple[str, int, int], Image.Image] = {}

    def get_resized(self, lid: str, w: int, h: int) -> Image.Image:
        key = (lid, w, h)
        cached = self._resize_cache.get(key)
        if cached is not None:
            return cached
        im = self.layer_imgs[lid].resize((max(1, w), max(1, h)), Image.Resampling.BILINEAR)
        if len(self._resize_cache) > 600:
            self._resize_cache.clear()
        self._resize_cache[key] = im
        return im

    def render(
        self,
        rig: dict[str, Any],
        out_w: int,
        out_h: int,
        happy: bool = False,
        only_layers: set[str] | None = None,
    ) -> np.ndarray:
        s = out_w / DESIGN_W
        model_scale = float(rig.get("modelScale", 1.0)) * s
        origin_x = out_w * 0.5 - DESIGN_W * 0.5 * model_scale
        ledge_screen_y = rig["ledgeY"] * s
        origin_y = ledge_screen_y - rig["ledgeY"] * model_scale
        hx, hy = rig["headCenter"]

        canvas = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))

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

        def compute_box(lid: str, ox: float, oy: float) -> tuple[Image.Image, int, int] | None:
            cfg = rig["layers"].get(lid)
            if not cfg or lid not in self.layer_imgs:
                return None
            base_im = self.layer_imgs[lid]
            sx_l = cfg.get("scaleX", cfg["scale"]) * model_scale
            sy_l = cfg.get("scaleY", cfg["scale"]) * model_scale
            tw = max(1, int(round(base_im.width * sx_l)))
            th = max(1, int(round(base_im.height * sy_l)))
            im = self.get_resized(lid, tw, th)
            ax, ay = cfg["anchor"]
            px = int(round(origin_x + (ox + cfg["x"]) * model_scale - im.width * ax))
            py = int(round(origin_y + (oy + cfg["y"]) * model_scale - im.height * ay))
            return im, px, py

        def paste_onto(dst: Image.Image, lid: str, ox: float = 0.0, oy: float = 0.0) -> None:
            if only_layers is not None and lid not in only_layers:
                return
            res = compute_box(lid, ox, oy)
            if res is None:
                return
            im, px, py = res
            if lid == "blush":
                arr = np.array(im)
                arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * 0.85).astype(np.uint8)
                im = Image.fromarray(arr, mode="RGBA")
            dst.alpha_composite(im, (px, py))

        for lid in back_order:
            paste_onto(canvas, lid)
        for lid in ("side_hair_l", "side_hair_r"):
            paste_onto(canvas, lid, hx, hy)
        paste_onto(canvas, "body")

        for lid in head_order:
            if only_layers is not None and lid not in only_layers:
                continue
            if lid in ("eye_l_iris", "eye_r_iris"):
                side = "l" if lid == "eye_l_iris" else "r"
                scl_res = compute_box(f"eye_{side}_sclera", hx, hy)
                iris_res = compute_box(lid, hx, hy)
                if scl_res and iris_res:
                    scl_im, sx, sy = scl_res
                    iris_im, ix, iy = iris_res
                    buf = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
                    buf.alpha_composite(iris_im, (ix, iy))
                    m_buf = Image.new("L", (out_w, out_h), 0)
                    m_buf.paste(scl_im.getchannel("A"), (sx, sy))
                    barr = np.array(buf)
                    barr[:, :, 3] = np.minimum(barr[:, :, 3], np.array(m_buf))
                    canvas.alpha_composite(Image.fromarray(barr, mode="RGBA"), (0, 0))
                continue
            if lid in head_layers:
                paste_onto(canvas, lid, hx, hy)

        # Clip back & head layers at ledgeY (behind bottom blue bar)
        arr = np.array(canvas)
        ledge_row = int(round(ledge_screen_y))
        if 0 <= ledge_row < out_h:
            arr[ledge_row:, :, :] = 0
        canvas = Image.fromarray(arr, mode="RGBA")

        for lid in ("hand_l", "hand_r"):
            paste_onto(canvas, lid)

        return np.array(canvas)


def _composite_over_white(rgba: np.ndarray) -> np.ndarray:
    al = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return rgba[:, :, :3].astype(np.float32) * al + 255.0 * (1.0 - al)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy sRGB (0..255 float32) -> D65 CIE-Lab conversion."""
    srgb = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, np.power((srgb + 0.055) / 1.055, 2.4))
    r, g, b = lin[:, :, 0], lin[:, :, 1], lin[:, :, 2]

    # sRGB to D65 XYZ, normalized directly by D65 reference white (0.95047, 1.00000, 1.08883)
    xn = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    yn = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    zn = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(xn), f(yn), f(zn)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack((l_star, a_star, b_star), axis=-1).astype(np.float32)


def _compute_grad_mag(rgb: np.ndarray) -> np.ndarray:
    gray = rgb[:, :, 0].astype(np.float32) * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    return np.clip(gx + gy, 0.0, 255.0)


def _region_loss(
    assembled: np.ndarray,
    ref: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
    alpha_only: bool = False,
    ref_lab: np.ndarray | None = None,
) -> float:
    if roi is not None:
        x0, y0, x1, y1 = roi
        a_sub = assembled[y0:y1, x0:x1]
        r_sub = ref[y0:y1, x0:x1]
        r_lab_sub = ref_lab[y0:y1, x0:x1] if ref_lab is not None else None
    else:
        a_sub = assembled
        r_sub = ref
        r_lab_sub = ref_lab

    ma = a_sub[:, :, 3] > 20
    mr = r_sub[:, :, 3] > 20
    inter_m = ma & mr
    fg = ma | mr
    fg_sum = max(1, int(fg.sum()))
    alpha_iou = int(inter_m.sum()) / fg_sum
    if alpha_only:
        return 1.0 - alpha_iou

    a_rgb = _composite_over_white(a_sub)
    r_rgb = _composite_over_white(r_sub)
    a_lab = rgb_to_lab(a_rgb)
    if r_lab_sub is None:
        r_lab_sub = rgb_to_lab(r_rgb)
    dE = np.linalg.norm(a_lab - r_lab_sub, axis=-1)

    if fg.any():
        lab_dE_fg = float(dE[fg].mean())
        rgb_mae_fg = float(np.abs(a_rgb[fg] - r_rgb[fg]).mean())
        color_iou = float((inter_m & (dE < 24.0)).sum() / fg_sum)
        ga = _compute_grad_mag(a_rgb)
        gr = _compute_grad_mag(r_rgb)
        grad_mae_fg = float(np.abs(ga[fg] - gr[fg]).mean())
    else:
        lab_dE_fg = 100.0
        rgb_mae_fg = 255.0
        color_iou = 0.0
        grad_mae_fg = 255.0

    return (
        0.40 * (lab_dE_fg / 100.0)
        + 0.25 * (rgb_mae_fg / 255.0)
        + 0.20 * (1.0 - color_iou)
        + 0.10 * (grad_mae_fg / 255.0)
        + 0.05 * (1.0 - alpha_iou)
    )


def _ssim_bbox(a_rgba: np.ndarray, r_rgba: np.ndarray) -> float:
    ma = a_rgba[:, :, 3] > 20
    mr = r_rgba[:, :, 3] > 20
    ys, xs = np.where(ma | mr)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    def to_luma(im: np.ndarray) -> np.ndarray:
        sub = im[y0:y1, x0:x1]
        al = sub[:, :, 3:4].astype(np.float32) / 255.0
        rgb = sub[:, :, :3].astype(np.float32) * al + 255.0 * (1.0 - al)
        return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    x = to_luma(a_rgba)
    y = to_luma(r_rgba)
    # 8x8 block SSIM approximation (fast pure numpy)
    bh, bw = (x.shape[0] // 8) * 8, (x.shape[1] // 8) * 8
    xb = x[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    yb = y[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_x = xb.mean(axis=1)
    mu_y = yb.mean(axis=1)
    var_x = xb.var(axis=1)
    var_y = yb.var(axis=1)
    cov_xy = ((xb - mu_x[:, None]) * (yb - mu_y[:, None])).mean(axis=1)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    )
    return float(ssim_map.mean())


def _detect_landmarks(rgba: np.ndarray) -> dict[str, Any]:
    h, w = rgba.shape[:2]
    sx = DESIGN_W / w
    sy = DESIGN_H / h
    a = rgba[:, :, 3] > 20

    # 1. Pink left eye & gold right eye centers (restricted tightly to face eye band!)
    pink = (rgba[:, :, 0] > 165) & (rgba[:, :, 1] < 100) & (rgba[:, :, 2] > 60) & (rgba[:, :, 2] < 165) & a
    pink[: int(h * 0.42), :] = False
    pink[int(h * 0.56) :, :] = False
    pink[:, : int(w * 0.41)] = False
    pink[:, int(w * 0.50) :] = False
    py, px = np.where(pink)
    eye_l = (float(px.mean() * sx), float(py.mean() * sy)) if len(px) else (0.0, 0.0)

    gold = (rgba[:, :, 0] > 190) & (rgba[:, :, 1] > 130) & (rgba[:, :, 2] < 95) & a
    gold[: int(h * 0.42), :] = False
    gold[int(h * 0.56) :, :] = False
    gold[:, : int(w * 0.50)] = False
    gold[:, int(w * 0.59) :] = False
    gy, gx = np.where(gold)
    eye_r = (float(gx.mean() * sx), float(gy.mean() * sy)) if len(gx) else (0.0, 0.0)

    # 2. Face skin width (warm skin chroma excluding white sclera) & true chin bottom (up to 0.68*h in central strip)
    r_c = rgba[:, :, 0].astype(np.int32)
    g_c = rgba[:, :, 1].astype(np.int32)
    b_c = rgba[:, :, 2].astype(np.int32)
    warm_skin = (r_c > 220) & (g_c > 165) & (b_c > 160) & ((r_c - b_c) > 12) & a

    skin_w = warm_skin.copy()
    skin_w[: int(h * 0.49), :] = False
    skin_w[int(h * 0.62) :, :] = False
    skin_w[:, : int(w * 0.40)] = False
    skin_w[:, int(w * 0.60) :] = False
    _, fx = np.where(skin_w)
    face_w = float((fx.max() - fx.min()) * sx) if len(fx) else 0.0

    bright_chin = (r_c > 235) & (g_c > 205) & (b_c > 195) & ((r_c - b_c) > 12) & a
    skin_chin = bright_chin.copy()
    skin_chin[: int(h * 0.55), :] = False
    skin_chin[int(h * 0.68) :, :] = False
    skin_chin[:, : int(w * 0.48)] = False
    skin_chin[:, int(w * 0.52) :] = False
    fy_c, _ = np.where(skin_chin)
    chin_y = float(fy_c.max() * sy) if len(fy_c) else 0.0

    # 3. Body collar top Y (central dark navy) & bare shoulder top Y (outer left/right shoulders)
    navy = (rgba[:, :, 0] < 60) & (rgba[:, :, 1] < 60) & (rgba[:, :, 2] > 35) & (rgba[:, :, 2] < 115) & a
    navy[: int(h * 0.60), :] = False
    navy[int(h * 0.85) :, :] = False
    navy[:, : int(w * 0.45)] = False
    navy[:, int(w * 0.55) :] = False
    ny, _ = np.where(navy)
    collar_y = float(ny.min() * sy) if len(ny) else 0.0

    sh_skin = (rgba[:, :, 0] > 230) & (rgba[:, :, 1] > 195) & (rgba[:, :, 2] > 185) & a
    sh_skin[: int(h * 0.66), :] = False
    sh_skin[int(h * 0.90) :, :] = False
    sh_mask_x = np.zeros(w, dtype=bool)
    sh_mask_x[int(w * 0.35) : int(w * 0.44)] = True
    sh_mask_x[int(w * 0.56) : int(w * 0.65)] = True
    sh_skin[:, ~sh_mask_x] = False
    shy, _ = np.where(sh_skin)
    shoulder_y = float(shy.min() * sy) if len(shy) else 0.0

    # 4. Gripping hands top Y (y > 0.86 * h)
    hands = a[int(h * 0.87) :, int(w * 0.25) : int(w * 0.43)]
    hy, _ = np.where(hands)
    hand_y = float((int(h * 0.87) + hy.min()) * sy) if len(hy) else 0.0

    return {
        "eye_l": eye_l,
        "eye_r": eye_r,
        "face_width_px": face_w,
        "chin_y": chin_y,
        "collar_y": collar_y,
        "shoulder_y": shoulder_y,
        "hand_y": hand_y,
    }


def evaluate_metrics(
    assembled: np.ndarray,
    ref: np.ndarray,
    rig: dict[str, Any],
    comp: FastCompositor,
) -> dict[str, Any]:
    h, w = ref.shape[:2]
    ma = assembled[:, :, 3] > 20
    mr = ref[:, :, 3] > 20

    def iou_mask(y0f: float, y1f: float, x0f: float, x1f: float) -> float:
        x0, x1 = int(x0f * w), int(x1f * w)
        y0, y1 = int(y0f * h), int(y1f * h)
        a_sub = ma[y0:y1, x0:x1]
        r_sub = mr[y0:y1, x0:x1]
        return float((a_sub & r_sub).sum() / max(1, (a_sub | r_sub).sum()))

    overall_iou = float((ma & mr).sum() / max(1, (ma | mr).sum()))

    # Foreground RGB MAE, CIE-Lab DeltaE, color-aware IoU & NCC
    a_rgb = _composite_over_white(assembled)
    r_rgb = _composite_over_white(ref)
    a_lab = rgb_to_lab(a_rgb)
    r_lab = rgb_to_lab(r_rgb)
    dE = np.linalg.norm(a_lab - r_lab, axis=-1)

    fg = ma | mr
    fg_mae = float(np.abs(a_rgb[fg] - r_rgb[fg]).mean())
    fg_lab_de = float(dE[fg].mean())
    overall_color_iou = float(((ma & mr) & (dE < 24.0)).sum() / max(1, fg.sum()))
    va = a_rgb[fg] - a_rgb[fg].mean()
    vr = r_rgb[fg] - r_rgb[fg].mean()
    fg_ncc = float((va * vr).sum() / max(1e-6, np.sqrt((va ** 2).sum() * (vr ** 2).sum())))

    def color_iou_mask(y0f: float, y1f: float, x0f: float, x1f: float) -> float:
        x0, x1 = int(x0f * w), int(x1f * w)
        y0, y1 = int(y0f * h), int(y1f * h)
        a_sub = ma[y0:y1, x0:x1]
        r_sub = mr[y0:y1, x0:x1]
        de_sub = dE[y0:y1, x0:x1]
        return float(((a_sub & r_sub) & (de_sub < 24.0)).sum() / max(1, (a_sub | r_sub).sum()))

    def rgb_mae_mask(y0f: float, y1f: float, x0f: float, x1f: float) -> float:
        x0, x1 = int(x0f * w), int(x1f * w)
        y0, y1 = int(y0f * h), int(y1f * h)
        fg_sub = (ma | mr)[y0:y1, x0:x1]
        if not fg_sub.any():
            return 0.0
        return float(np.abs(a_rgb[y0:y1, x0:x1][fg_sub] - r_rgb[y0:y1, x0:x1][fg_sub]).mean())

    # Hair excess & redundancy metrics
    hair_only = comp.render(rig, w, h, only_layers={"front_hair", "side_hair_l", "side_hair_r", "back_hair_l", "back_hair_r"})
    hair_m = hair_only[:, :, 3] > 20
    hair_excess_pct = float((hair_m & (~mr)).sum() / max(1, hair_m.sum()) * 100.0)

    side_m = comp.render(rig, w, h, only_layers={"side_hair_l", "side_hair_r"})[:, :, 3] > 20
    back_m = comp.render(rig, w, h, only_layers={"back_hair_l", "back_hair_r"})[:, :, 3] > 20
    y_cut = int(h * 0.55)
    lower_side = side_m[y_cut:, :]
    lower_back = back_m[y_cut:, :]
    hair_lower_overlap_pct = float((lower_side & lower_back).sum() / max(1, lower_side.sum()) * 100.0)

    lm_a = _detect_landmarks(assembled)
    lm_r = _detect_landmarks(ref)

    return {
        "overall_silhouette_iou": round(overall_iou, 4),
        "overall_color_iou": round(overall_color_iou, 4),
        "fg_lab_delta_e": round(fg_lab_de, 2),
        "region_iou": {
            "ears_ahoge": round(iou_mask(0.04, 0.36, 0.32, 0.68), 4),
            "face_eyes": round(iou_mask(0.36, 0.64, 0.38, 0.62), 4),
            "hair": round(iou_mask(0.22, 0.92, 0.22, 0.78), 4),
            "body": round(iou_mask(0.58, 0.93, 0.34, 0.66), 4),
            "hands": round(iou_mask(0.86, 1.00, 0.24, 0.76), 4),
            "tail": round(iou_mask(0.40, 0.93, 0.08, 0.32), 4),
            "stars": round((iou_mask(0.18, 0.42, 0.16, 0.32) + iou_mask(0.38, 0.65, 0.68, 0.86)) * 0.5, 4),
        },
        "region_color_iou": {
            "ears_ahoge": round(color_iou_mask(0.04, 0.36, 0.32, 0.68), 4),
            "face_eyes": round(color_iou_mask(0.36, 0.64, 0.38, 0.62), 4),
            "hair": round(color_iou_mask(0.22, 0.92, 0.22, 0.78), 4),
            "body": round(color_iou_mask(0.58, 0.93, 0.34, 0.66), 4),
            "hands": round(color_iou_mask(0.86, 1.00, 0.24, 0.76), 4),
            "tail": round(color_iou_mask(0.40, 0.93, 0.08, 0.32), 4),
            "stars": round((color_iou_mask(0.18, 0.42, 0.16, 0.32) + color_iou_mask(0.38, 0.65, 0.68, 0.86)) * 0.5, 4),
        },
        "region_rgb_mae": {
            "ears_ahoge": round(rgb_mae_mask(0.04, 0.36, 0.32, 0.68), 2),
            "face_eyes": round(rgb_mae_mask(0.36, 0.64, 0.38, 0.62), 2),
            "hair": round(rgb_mae_mask(0.22, 0.92, 0.22, 0.78), 2),
            "body": round(rgb_mae_mask(0.58, 0.93, 0.34, 0.66), 2),
            "hands": round(rgb_mae_mask(0.86, 1.00, 0.24, 0.76), 2),
            "tail": round(rgb_mae_mask(0.40, 0.93, 0.08, 0.32), 2),
            "stars": round((rgb_mae_mask(0.18, 0.42, 0.16, 0.32) + rgb_mae_mask(0.38, 0.65, 0.68, 0.86)) * 0.5, 2),
        },
        "fg_rgb_mae": round(fg_mae, 2),
        "fg_ncc": round(fg_ncc, 4),
        "bbox_ssim": round(_ssim_bbox(assembled, ref), 4),
        "hair_excess_outside_ref_pct": round(hair_excess_pct, 2),
        "hair_lower_overlap_pct": round(hair_lower_overlap_pct, 2),
        "landmarks_4k_err": {
            "eye_l_err_px": round(float(np.hypot(lm_a["eye_l"][0] - lm_r["eye_l"][0], lm_a["eye_l"][1] - lm_r["eye_l"][1])), 1),
            "eye_r_err_px": round(float(np.hypot(lm_a["eye_r"][0] - lm_r["eye_r"][0], lm_a["eye_r"][1] - lm_r["eye_r"][1])), 1),
            "face_width_diff_px": round(lm_a["face_width_px"] - lm_r["face_width_px"], 1),
            "chin_y_diff_px": round(lm_a["chin_y"] - lm_r["chin_y"], 1),
            "body_collar_y_diff_px": round(lm_a["collar_y"] - lm_r["collar_y"], 1),
            "shoulders_y_diff_px": round(lm_a["shoulder_y"] - lm_r["shoulder_y"], 1),
            "hands_y_diff_px": round(lm_a["hand_y"] - lm_r["hand_y"], 1),
        },
    }


def _coord_search(
    rig: dict[str, Any],
    comp: FastCompositor,
    ref_opt: np.ndarray,
    roi_frac: tuple[float, float, float, float],
    params: list[tuple[Any, Any, list[float]]],
    opt_w: int,
    opt_h: int,
    only_layers: set[str] | None = None,
    extra_penalty: Any = None,
    ref_lab: np.ndarray | None = None,
) -> None:
    x0 = int(roi_frac[0] * opt_w)
    y0 = int(roi_frac[1] * opt_h)
    x1 = int(roi_frac[2] * opt_w)
    y1 = int(roi_frac[3] * opt_h)
    roi = (x0, y0, x1, y1)

    def eval_loss() -> float:
        img = comp.render(rig, opt_w, opt_h, only_layers=only_layers)
        base = _region_loss(img, ref_opt, roi, ref_lab=ref_lab)
        if extra_penalty is not None:
            base += float(extra_penalty(rig, img))
        return base

    best_loss = eval_loss()
    for getter, setter, deltas in params:
        for delta in deltas:
            improved = True
            while improved:
                improved = False
                cur = getter(rig)
                for sign in (-1.0, 1.0):
                    setter(rig, cur + sign * delta)
                    loss = eval_loss()
                    if loss + 1e-5 < best_loss:
                        best_loss = loss
                        improved = True
                        break
                    else:
                        setter(rig, cur)


def optimize_rig(rig: dict[str, Any], comp: FastCompositor, ref_opt: np.ndarray) -> dict[str, Any]:
    opt_h, opt_w = ref_opt.shape[:2]
    rig = copy.deepcopy(rig)
    ref_lm = _detect_landmarks(ref_opt)
    ref_lab = rgb_to_lab(_composite_over_white(ref_opt))
    ref_m_opt = ref_opt[:, :, 3] > 20

    # First lock face_base scale to match reference cheek width (~85% of temple-to-temple width)
    face_w_ref = ref_lm["face_width_px"]
    fb_img_w = rig["layers"]["face_base"]["width"]
    fb_img_h = rig["layers"]["face_base"]["height"]
    init_fb_sx = round(max(0.52, min(0.66, (face_w_ref * 1.03) / (fb_img_w * 0.85))), 4) if face_w_ref > 300 else 0.60
    init_fb_sy = round(max(0.50, min(0.62, init_fb_sx / 1.12)), 4)
    rig["layers"]["face_base"]["scaleX"] = init_fb_sx
    rig["layers"]["face_base"]["scaleY"] = init_fb_sy
    rig["layers"]["face_base"]["scale"] = round((init_fb_sx + init_fb_sy) * 0.5, 4)

    # Lock eye centers directly to bust_ref eye centers!
    ref_eye_y = 0.5 * (ref_lm["eye_l"][1] + ref_lm["eye_r"][1])
    ref_eye_span = abs(ref_lm["eye_r"][0] - ref_lm["eye_l"][0])
    rig["headCenter"][1] = round(ref_eye_y - 20.0, 1)
    # Place face_base so its chin touches true ref chin_y (~1417)
    rig["layers"]["face_base"]["y"] = round(
        (ref_lm["chin_y"] - rig["headCenter"][1]) - fb_img_h * init_fb_sy * 0.5,
        1,
    )

    # Match eye_l/r_sclera horizontal spacing to ref_eye_span
    cur_span = abs(rig["layers"]["eye_r_sclera"]["x"] - rig["layers"]["eye_l_sclera"]["x"])
    if cur_span > 50 and ref_eye_span > 150:
        eye_ratio = ref_eye_span / cur_span
        old_s = rig["layers"]["eyes_open_frame"]["scale"]
        new_s = round(max(0.48, min(0.64, old_s * eye_ratio)), 4)
        s_mul = new_s / old_s
        for lid in ("eyes_open_frame", "eyes_closed", "eyes_happy", "eye_l_sclera", "eye_r_sclera"):
            rig["layers"][lid]["scale"] = new_s
        for lid in ("eye_l_sclera", "eye_r_sclera", "eye_l_iris", "eye_r_iris"):
            rig["layers"][lid]["x"] = round(rig["layers"][lid]["x"] * s_mul, 1)
            rig["layers"][lid]["scale"] = round(rig["layers"][lid]["scale"] * (1.0 if "sclera" in lid else s_mul), 4)
        # Align eye iris Y directly with ref_eye_y
        cur_iris_y = rig["headCenter"][1] + 0.5 * (rig["layers"]["eye_l_iris"]["y"] + rig["layers"]["eye_r_iris"]["y"])
        dy_eye = ref_eye_y - cur_iris_y
        for lid in ("eyes_open_frame", "eyes_closed", "eyes_happy", "eye_l_sclera", "eye_r_sclera", "eye_l_iris", "eye_r_iris", "blush"):
            rig["layers"][lid]["y"] = round(rig["layers"][lid]["y"] + dy_eye, 1)

    face_only_set = {
        "face_base", "eye_l_sclera", "eye_r_sclera", "eye_l_iris", "eye_r_iris",
        "eyes_open_frame", "mouth_default",
    }

    rig["layers"]["body"].setdefault("scaleX", rig["layers"]["body"]["scale"])
    rig["layers"]["body"].setdefault("scaleY", rig["layers"]["body"]["scale"])

    for sweep_idx, (d_pos, d_scale) in enumerate((([24, 12], [0.04, 0.02]), ([10, 5], [0.015, 0.008]), ([3, 1.5], [0.005]))):
        # 1. Body: strict central torso ROI + shoulder/collar landmark lock + bottom >= ledgeY
        def body_penalty(r: dict[str, Any], img: np.ndarray) -> float:
            b = r["layers"]["body"]
            bh = b["height"] * b.get("scaleY", b["scale"])
            bot_gap = max(0.0, r["ledgeY"] - (b["y"] + bh * 0.5))
            lm = _detect_landmarks(img)
            sh_err = abs(lm["shoulder_y"] - ref_lm["shoulder_y"]) if lm["shoulder_y"] > 0 else 200.0
            col_err = abs(lm["collar_y"] - ref_lm["collar_y"]) if lm["collar_y"] > 0 else 200.0
            ratio_pen = max(0.0, abs(b["scaleX"] / max(1e-4, b["scaleY"]) - 1.0) - 0.12) * 2.0
            return bot_gap * 0.01 + sh_err * 0.002 + col_err * 0.002 + ratio_pen

        def set_body_sx(r: dict[str, Any], v: float) -> None:
            b = r["layers"]["body"]
            sy_v = b["scaleY"]
            v = round(max(0.50, min(0.72, max(sy_v * 0.92, min(sy_v * 1.12, v)))), 4)
            b["scaleX"] = v
            b["scale"] = round((v + sy_v) * 0.5, 4)

        def set_body_sy(r: dict[str, Any], v: float) -> None:
            b = r["layers"]["body"]
            sx_v = b["scaleX"]
            v = round(max(0.50, min(0.72, max(sx_v / 1.12, min(sx_v / 0.92, v)))), 4)
            b["scaleY"] = v
            b["scale"] = round((sx_v + v) * 0.5, 4)

        _coord_search(
            rig, comp, ref_opt, (0.36, 0.65, 0.64, 0.93),
            [
                (lambda r: r["layers"]["body"]["y"], lambda r, v: r["layers"]["body"].__setitem__("y", round(max(1620, min(1820, v)), 1)), d_pos),
                (lambda r: r["layers"]["body"]["scaleX"], set_body_sx, d_scale),
                (lambda r: r["layers"]["body"]["scaleY"], set_body_sy, d_scale),
            ],
            opt_w, opt_h, only_layers={"body"}, extra_penalty=body_penalty, ref_lab=ref_lab,
        )

        # 2. Face base cheek width & chin fine polish (measure actual rendered cheek width!)
        def face_penalty(r: dict[str, Any], _img: np.ndarray) -> float:
            fb = r["layers"]["face_base"]
            lm = _detect_landmarks(_img)
            chin_est = r["headCenter"][1] + fb["y"] + fb["height"] * fb["scaleY"] * 0.5
            chin_err = abs((lm["chin_y"] if lm["chin_y"] > 0 else chin_est) - ref_lm["chin_y"])
            fw_err = abs(lm["face_width_px"] - face_w_ref) if lm["face_width_px"] > 0 else abs(fb["width"] * 0.85 * fb["scaleX"] - face_w_ref)
            ratio_pen = max(0.0, abs(fb["scaleX"] / max(1e-4, fb["scaleY"]) - 1.0) - 0.18) * 2.0
            return chin_err * 0.003 + fw_err * 0.003 + ratio_pen

        def set_fb_sx(r: dict[str, Any], v: float) -> None:
            fb = r["layers"]["face_base"]
            sy_v = fb["scaleY"]
            v = round(max(0.50, min(0.68, max(sy_v * 0.90, min(sy_v * 1.18, v)))), 4)
            fb["scaleX"] = v
            fb["scale"] = round((v + sy_v) * 0.5, 4)

        def set_fb_sy(r: dict[str, Any], v: float) -> None:
            fb = r["layers"]["face_base"]
            sx_v = fb["scaleX"]
            v = round(max(0.50, min(0.66, max(sx_v / 1.18, min(sx_v / 0.90, v)))), 4)
            fb["scaleY"] = v
            fb["scale"] = round((sx_v + v) * 0.5, 4)

        _coord_search(
            rig, comp, ref_opt, (0.39, 0.42, 0.61, 0.67),
            [
                (lambda r: r["layers"]["face_base"]["y"], lambda r, v: r["layers"]["face_base"].__setitem__("y", round(max(-140, min(40, v)), 1)), d_pos),
                (lambda r: r["layers"]["face_base"]["scaleX"], set_fb_sx, d_scale),
                (lambda r: r["layers"]["face_base"]["scaleY"], set_fb_sy, d_scale),
            ],
            opt_w, opt_h, only_layers=None, extra_penalty=face_penalty, ref_lab=ref_lab,
        )

        # 3. Eyes & Iris polish (front_hair hidden, strict eye landmark penalty!)
        def eye_penalty(r: dict[str, Any], _img: np.ndarray) -> float:
            lm = _detect_landmarks(_img)
            err_l = np.hypot(lm["eye_l"][0] - ref_lm["eye_l"][0], lm["eye_l"][1] - ref_lm["eye_l"][1])
            err_r = np.hypot(lm["eye_r"][0] - ref_lm["eye_r"][0], lm["eye_r"][1] - ref_lm["eye_r"][1])
            return (err_l + err_r) * 0.002

        def get_eye_y(r: dict[str, Any]) -> float:
            return float(r["layers"]["eyes_open_frame"]["y"])

        def set_eye_y(r: dict[str, Any], v: float) -> None:
            v = max(-85.0, min(60.0, v))
            dy = v - r["layers"]["eyes_open_frame"]["y"]
            for lid in ("eyes_open_frame", "eyes_closed", "eyes_happy", "eye_l_sclera", "eye_r_sclera", "eye_l_iris", "eye_r_iris", "blush"):
                r["layers"][lid]["y"] = round(r["layers"][lid]["y"] + dy, 1)

        def get_eye_scale(r: dict[str, Any]) -> float:
            return float(r["layers"]["eyes_open_frame"]["scale"])

        def set_eye_scale(r: dict[str, Any], v: float) -> None:
            v = round(max(0.50, min(0.66, v)), 4)
            old_s = r["layers"]["eyes_open_frame"]["scale"]
            ratio = v / max(1e-4, old_s)
            fy = r["layers"]["eyes_open_frame"]["y"]
            for lid in ("eyes_open_frame", "eyes_closed", "eyes_happy", "eye_l_sclera", "eye_r_sclera"):
                r["layers"][lid]["scale"] = v
            for lid in ("eye_l_sclera", "eye_r_sclera", "eye_l_iris", "eye_r_iris"):
                r["layers"][lid]["x"] = round(r["layers"][lid]["x"] * ratio, 1)
                r["layers"][lid]["y"] = round(fy + (r["layers"][lid]["y"] - fy) * ratio, 1)
                if "iris" in lid:
                    r["layers"][lid]["scale"] = round(r["layers"][lid]["scale"] * ratio, 4)

        _coord_search(
            rig, comp, ref_opt, (0.41, 0.43, 0.59, 0.55),
            [
                (get_eye_y, set_eye_y, d_pos),
                (get_eye_scale, set_eye_scale, d_scale),
                (
                    lambda r: r["layers"]["eye_l_iris"]["scale"],
                    lambda r, v: (
                        r["layers"]["eye_l_iris"].__setitem__("scale", round(max(0.52, min(0.68, v)), 4)),
                        r["layers"]["eye_r_iris"].__setitem__("scale", round(max(0.52, min(0.68, v)), 4)),
                    )[-1],
                    d_scale,
                ),
            ],
            opt_w, opt_h, only_layers=face_only_set, extra_penalty=eye_penalty, ref_lab=ref_lab,
        )

        # Mouth (sync default & happy, front_hair hidden)
        _coord_search(
            rig, comp, ref_opt, (0.46, 0.52, 0.54, 0.60),
            [
                (
                    lambda r: r["layers"]["mouth_default"]["y"],
                    lambda r, v: (
                        r["layers"]["mouth_happy"].__setitem__("y", round(r["layers"]["mouth_happy"]["y"] + (max(140, min(240, v)) - r["layers"]["mouth_default"]["y"]), 1)),
                        r["layers"]["mouth_default"].__setitem__("y", round(max(140, min(240, v)), 1)),
                    )[-1],
                    d_pos,
                ),
            ],
            opt_w, opt_h, only_layers=face_only_set, ref_lab=ref_lab,
        )

        # 4. Front hair (strict crown/bangs ROI above eyes & realistic scale [1.38, 1.72]!)
        _coord_search(
            rig, comp, ref_opt, (0.37, 0.19, 0.63, 0.44),
            [
                (lambda r: r["layers"]["front_hair"]["x"], lambda r, v: r["layers"]["front_hair"].__setitem__("x", round(max(-30, min(60, v)), 1)), d_pos),
                (lambda r: r["layers"]["front_hair"]["y"], lambda r, v: r["layers"]["front_hair"].__setitem__("y", round(max(-670, min(-510, v)), 1)), d_pos),
                (lambda r: r["layers"]["front_hair"]["scale"], lambda r, v: r["layers"]["front_hair"].__setitem__("scale", round(max(1.38, min(1.72, v)), 4)), d_scale),
            ],
            opt_w, opt_h, ref_lab=ref_lab,
        )

        # 5. Cat ears (symmetric, realistic scale [0.88, 1.12])
        _coord_search(
            rig, comp, ref_opt, (0.34, 0.08, 0.66, 0.36),
            [
                (
                    lambda r: r["layers"]["ear_r"]["x"],
                    lambda r, v: (
                        r["layers"]["ear_r"].__setitem__("x", round(max(185, min(340, v)), 1)),
                        r["layers"]["ear_l"].__setitem__("x", round(-max(185, min(340, v)), 1)),
                    )[-1],
                    d_pos,
                ),
                (
                    lambda r: r["layers"]["ear_r"]["y"],
                    lambda r, v: (
                        r["layers"]["ear_r"].__setitem__("y", round(max(-340, min(-220, v)), 1)),
                        r["layers"]["ear_l"].__setitem__("y", round(max(-340, min(-220, v)), 1)),
                    )[-1],
                    d_pos,
                ),
                (
                    lambda r: r["layers"]["ear_r"]["scale"],
                    lambda r, v: (
                        r["layers"]["ear_r"].__setitem__("scale", round(max(0.88, min(1.12, v)), 4)),
                        r["layers"]["ear_l"].__setitem__("scale", round(max(0.88, min(1.12, v)), 4)),
                    )[-1],
                    d_scale,
                ),
            ],
            opt_w, opt_h, ref_lab=ref_lab,
        )

        # 6. Ahoge
        _coord_search(
            rig, comp, ref_opt, (0.43, 0.02, 0.57, 0.25),
            [
                (lambda r: r["layers"]["ahoge"]["x"], lambda r, v: r["layers"]["ahoge"].__setitem__("x", round(max(-90, min(50, v)), 1)), d_pos),
                (lambda r: r["layers"]["ahoge"]["y"], lambda r, v: r["layers"]["ahoge"].__setitem__("y", round(max(-620, min(-490, v)), 1)), d_pos),
                (lambda r: r["layers"]["ahoge"]["scale"], lambda r, v: r["layers"]["ahoge"].__setitem__("scale", round(max(0.70, min(1.05, v)), 4)), d_scale),
            ],
            opt_w, opt_h, ref_lab=ref_lab,
        )

        # 7. Uncut side hair (symmetric pair, wider ROI covering upper buns + full strands)
        _coord_search(
            rig, comp, ref_opt, (0.14, 0.16, 0.86, 0.93),
            [
                (
                    lambda r: r["layers"]["side_hair_r"]["x"],
                    lambda r, v: (
                        r["layers"]["side_hair_r"].__setitem__("x", round(max(140, min(440, v)), 1)),
                        r["layers"]["side_hair_l"].__setitem__("x", round(-max(140, min(440, v)), 1)),
                    )[-1],
                    d_pos,
                ),
                (
                    lambda r: r["layers"]["side_hair_r"]["y"],
                    lambda r, v: (
                        r["layers"]["side_hair_r"].__setitem__("y", round(max(-580, min(-160, v)), 1)),
                        r["layers"]["side_hair_l"].__setitem__("y", round(max(-580, min(-160, v)), 1)),
                    )[-1],
                    d_pos,
                ),
                (
                    lambda r: r["layers"]["side_hair_r"]["scale"],
                    lambda r, v: (
                        r["layers"]["side_hair_r"].__setitem__("scale", round(max(0.75, min(1.55, v)), 4)),
                        r["layers"]["side_hair_l"].__setitem__("scale", round(max(0.75, min(1.55, v)), 4)),
                    )[-1],
                    d_scale,
                ),
            ],
            opt_w, opt_h, ref_lab=ref_lab,
        )

        # 8. Back hair (symmetric around 1920; allow fuller natural scale behind shoulders & ledgeY clipping)
        occ_mask = (
            comp.render(
                rig,
                opt_w,
                opt_h,
                only_layers={
                    "body",
                    "face_base",
                    "side_hair_l",
                    "side_hair_r",
                    "front_hair",
                    "ear_l",
                    "ear_r",
                    "ahoge",
                    "hand_l",
                    "hand_r",
                },
            )[:, :, 3]
            > 20
        )

        def back_hair_penalty(r: dict[str, Any], img: np.ndarray) -> float:
            y0_v, y1_v = int(0.42 * opt_h), int(0.93 * opt_h)
            x0_v, x1_v = int(0.14 * opt_w), int(0.86 * opt_w)
            vis_m = (img[y0_v:y1_v, x0_v:x1_v, 3] > 20) & (~occ_mask[y0_v:y1_v, x0_v:x1_v])
            if vis_m.any():
                vis_rgb = _composite_over_white(img[y0_v:y1_v, x0_v:x1_v])
                vis_lab = rgb_to_lab(vis_rgb)
                vis_de = float(np.linalg.norm(vis_lab - ref_lab[y0_v:y1_v, x0_v:x1_v], axis=-1)[vis_m].mean())
                vis_de_pen = (vis_de / 100.0) * 0.25
            else:
                vis_de_pen = 0.25

            yu0, yu1 = int(0.36 * opt_h), int(0.62 * opt_h)
            vis_u = (img[yu0:yu1, x0_v:x1_v, 3] > 20) & (~occ_mask[yu0:yu1, x0_v:x1_v])
            ref_u = ref_m_opt[yu0:yu1, x0_v:x1_v]
            upper_excess_pen = float((vis_u & (~ref_u)).sum() / max(1, int(vis_u.sum()))) * 0.18
            return vis_de_pen + upper_excess_pen

        _coord_search(
            rig, comp, ref_opt, (0.14, 0.50, 0.86, 0.93),
            [
                (
                    lambda r: r["layers"]["back_hair_r"]["x"] - 1920.0,
                    lambda r, v: (
                        r["layers"]["back_hair_r"].__setitem__("x", round(1920.0 + max(80, min(380, v)), 1)),
                        r["layers"]["back_hair_l"].__setitem__("x", round(1920.0 - max(80, min(380, v)), 1)),
                    )[-1],
                    d_pos,
                ),
                (
                    lambda r: r["layers"]["back_hair_r"]["y"],
                    lambda r, v: (
                        r["layers"]["back_hair_r"].__setitem__("y", round(max(500, min(960, v)), 1)),
                        r["layers"]["back_hair_l"].__setitem__("y", round(max(500, min(960, v)), 1)),
                    )[-1],
                    d_pos,
                ),
                (
                    lambda r: r["layers"]["back_hair_r"]["scale"],
                    lambda r, v: (
                        r["layers"]["back_hair_r"].__setitem__("scale", round(max(0.85, min(1.38, v)), 4)),
                        r["layers"]["back_hair_l"].__setitem__("scale", round(max(0.85, min(1.38, v)), 4)),
                    )[-1],
                    d_scale,
                ),
            ],
            opt_w, opt_h, extra_penalty=back_hair_penalty, ref_lab=ref_lab,
        )

        # 9. Cat tail
        _coord_search(
            rig, comp, ref_opt, (0.08, 0.40, 0.34, 0.93),
            [
                (lambda r: r["layers"]["cat_tail"]["x"], lambda r, v: r["layers"]["cat_tail"].__setitem__("x", round(max(860, min(1150, v)), 1)), d_pos),
                (lambda r: r["layers"]["cat_tail"]["y"], lambda r, v: r["layers"]["cat_tail"].__setitem__("y", round(max(1950, min(2140, v)), 1)), d_pos),
                (lambda r: r["layers"]["cat_tail"]["scale"], lambda r, v: r["layers"]["cat_tail"].__setitem__("scale", round(max(0.45, min(0.75, v)), 4)), d_scale),
            ],
            opt_w, opt_h, ref_lab=ref_lab,
        )

        # 10. Hands (symmetric around 1920)
        _coord_search(
            rig, comp, ref_opt, (0.24, 0.85, 0.76, 1.00),
            [
                (
                    lambda r: r["layers"]["hand_r"]["x"] - 1920.0,
                    lambda r, v: (
                        r["layers"]["hand_r"].__setitem__("x", round(1920.0 + max(520, min(760, v)), 1)),
                        r["layers"]["hand_l"].__setitem__("x", round(1920.0 - max(520, min(760, v)), 1)),
                    )[-1],
                    d_pos,
                ),
                (
                    lambda r: r["layers"]["hand_r"]["y"],
                    lambda r, v: (
                        r["layers"]["hand_r"].__setitem__("y", round(max(1960, min(2090, v)), 1)),
                        r["layers"]["hand_l"].__setitem__("y", round(max(1960, min(2090, v)), 1)),
                    )[-1],
                    d_pos,
                ),
                (
                    lambda r: r["layers"]["hand_r"]["scale"],
                    lambda r, v: (
                        r["layers"]["hand_r"].__setitem__("scale", round(max(0.55, min(0.95, v)), 4)),
                        r["layers"]["hand_l"].__setitem__("scale", round(max(0.55, min(0.95, v)), 4)),
                    )[-1],
                    d_scale,
                ),
            ],
            opt_w, opt_h, ref_lab=ref_lab,
        )

        # 11. Floating stars
        for sid, roi_s in (("floating_star_l", (0.14, 0.16, 0.34, 0.44)), ("floating_star_r", (0.66, 0.36, 0.88, 0.66))):
            _coord_search(
                rig, comp, ref_opt, roi_s,
                [
                    (lambda r, s=sid: r["layers"][s]["x"], lambda r, v, s=sid: r["layers"][s].__setitem__("x", round(v, 1)), d_pos),
                    (lambda r, s=sid: r["layers"][s]["y"], lambda r, v, s=sid: r["layers"][s].__setitem__("y", round(v, 1)), d_pos),
                    (lambda r, s=sid: r["layers"][s]["scale"], lambda r, v, s=sid: r["layers"][s].__setitem__("scale", round(max(0.4, min(1.0, v)), 4)), d_scale),
                ],
                opt_w, opt_h, ref_lab=ref_lab,
            )

        print(f"Completed sweep {sweep_idx + 1}/3")

    # Center headpatZone neatly over optimized crown
    hc_y = rig["headCenter"][1]
    fh_y = hc_y + rig["layers"]["front_hair"]["y"]
    rig["headpatZone"] = {
        "x": 1670,
        "y": int(round(fh_y - 20)),
        "width": 500,
        "height": 230,
    }
    return rig


def save_diff_map(ref_rgba: np.ndarray, assembled_rgba: np.ndarray, rig: dict[str, Any], out_path: Path) -> None:
    h, w = ref_rgba.shape[:2]
    bar_hex = rig["bottomBar"]["color"].lstrip("#")
    bar_rgb = tuple(int(bar_hex[i : i + 2], 16) for i in (0, 2, 4)) + (255,)
    ledge_y = int(round(h * (1.0 - rig["bottomBar"]["heightRatio"])))

    def on_bar(fg_arr: np.ndarray) -> Image.Image:
        bg = Image.new("RGBA", (w, h), (255, 255, 255, 255))
        ImageDraw.Draw(bg).rectangle([0, ledge_y, w, h], fill=bar_rgb)
        bg.alpha_composite(Image.fromarray(fg_arr, mode="RGBA"), (0, 0))
        return bg

    left_panel = on_bar(ref_rgba)
    mid_panel = on_bar(assembled_rgba)

    # 4-Color Heatmap: Green = alpha+color match, Amber = color mismatch, Red = excess, Blue = missing
    ma = assembled_rgba[:, :, 3] > 20
    mr = ref_rgba[:, :, 3] > 20
    a_lab = rgb_to_lab(_composite_over_white(assembled_rgba))
    r_lab = rgb_to_lab(_composite_over_white(ref_rgba))
    dE = np.linalg.norm(a_lab - r_lab, axis=-1)
    heat = np.full((h, w, 4), (245, 246, 250, 255), dtype=np.uint8)
    heat[(ma & mr) & (dE < 24.0)] = (46, 204, 113, 255)   # Green: silhouette + color match
    heat[(ma & mr) & (dE >= 24.0)] = (241, 196, 15, 255)  # Amber: silhouette match, color mismatch
    heat[ma & (~mr)] = (231, 76, 60, 255)                 # Red: excess
    heat[(~ma) & mr] = (52, 152, 219, 255)                # Blue: missing
    right_panel = Image.fromarray(heat, mode="RGBA")

    out = Image.new("RGBA", (w * 3, h), (255, 255, 255, 255))
    out.alpha_composite(left_panel, (0, 0))
    out.alpha_composite(mid_panel, (w, 0))
    out.alpha_composite(right_panel, (w * 2, 0))
    d = ImageDraw.Draw(out)
    d.line([(w, 0), (w, h)], fill=(180, 180, 200, 255), width=2)
    d.line([(w * 2, 0), (w * 2, h)], fill=(180, 180, 200, 255), width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, "PNG")


def save_happy_preview(comp: FastCompositor, rig: dict[str, Any], out_path: Path) -> None:
    w, h = 1280, 720
    happy_fg = comp.render(rig, w, h, happy=True)
    bg = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    bar_hex = rig["bottomBar"]["color"].lstrip("#")
    bar_rgb = tuple(int(bar_hex[i : i + 2], 16) for i in (0, 2, 4)) + (255,)
    ledge_y = int(round(h * (1.0 - rig["bottomBar"]["heightRatio"])))
    ImageDraw.Draw(bg).rectangle([0, ledge_y, w, h], fill=bar_rgb)
    bg.alpha_composite(Image.fromarray(happy_fg, mode="RGBA"), (0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bg.save(out_path, "PNG")


def main() -> None:
    rig = json.loads(RIG_PATH.read_text(encoding="utf-8"))
    layer_imgs = load_layer_images(rig)
    comp = FastCompositor(layer_imgs)

    eval_w, eval_h = 960, 540
    opt_w, opt_h = 640, 360
    ref_eval, _ = prepare_reference_rgba(eval_w, eval_h)
    ref_opt, _ = prepare_reference_rgba(opt_w, opt_h)

    before_eval = comp.render(rig, eval_w, eval_h)
    before_metrics = evaluate_metrics(before_eval, ref_eval, rig, comp)
    print("=== BEFORE OPTIMIZATION ===")
    print(json.dumps(before_metrics, indent=2))

    opt_rig = optimize_rig(rig, comp, ref_opt)
    after_eval = comp.render(opt_rig, eval_w, eval_h)
    after_metrics = evaluate_metrics(after_eval, ref_eval, opt_rig, comp)
    print("=== AFTER OPTIMIZATION ===")
    print(json.dumps(after_metrics, indent=2))

    RIG_PATH.write_text(json.dumps(opt_rig, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    save_diff_map(ref_eval, after_eval, opt_rig, SCRATCH_DIR / "alignment_diff_map.png")
    save_happy_preview(comp, opt_rig, SCRATCH_DIR / "real_rig_happy.png")
    print(f"Saved optimized rig to {RIG_PATH}")
    print(f"Saved diff map to {SCRATCH_DIR / 'alignment_diff_map.png'}")
    print(f"Saved happy preview to {SCRATCH_DIR / 'real_rig_happy.png'}")


if __name__ == "__main__":
    main()

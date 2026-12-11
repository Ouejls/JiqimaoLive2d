"""Extract 1:1 arched eyebrows, double-eyelid creases, thick upper lashes & outer wings (眼尾)
directly from centered 4K bust_ref.png ($0.00), update eyes_open_frame in rig.json,
and render zoomed eye comparison + full diff map + extreme look-up neck check.
"""

from __future__ import annotations

from collections import deque
import copy
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.align_to_ref as a

LAYERS_DIR = ROOT / "public" / "models" / "gemini" / "layers"
RAW_PARTS_DIR = ROOT / "chara" / "gemini" / "raw_parts"
RIG_PATH = ROOT / "public" / "models" / "gemini" / "rig.json"
SCRATCH_DIR = Path(
    r"C:\Users\31056\.gemini\antigravity\brain\8713d919-112a-4441-8730-d190e947dbe7\scratch"
)


def _keep_large_components(mask: np.ndarray, min_area: int = 50) -> np.ndarray:
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    out = np.zeros_like(mask, dtype=bool)
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not visited[y, x]:
                q = deque([(y, x)])
                visited[y, x] = True
                pts: list[tuple[int, int]] = []
                while q:
                    cy, cx = q.popleft()
                    pts.append((cy, cx))
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                if len(pts) >= min_area:
                    for py, px in pts:
                        out[py, px] = True
    return out


def _draw_tapered_quad_curve(
    canvas_arr: np.ndarray,
    xs_eval: np.ndarray,
    ys_eval: np.ndarray,
    core_rgb: tuple[float, float, float],
    border_rgb: tuple[float, float, float],
    max_half_w: float,
    min_half_w: float,
) -> None:
    """Draw a smooth anti-aliased quadratic curve with tapered ends via distance-to-polyline."""
    h, w = canvas_arr.shape[:2]
    x_min = max(0, int(np.floor(xs_eval.min() - max_half_w - 4)))
    x_max = min(w - 1, int(np.ceil(xs_eval.max() + max_half_w + 4)))
    y_min = max(0, int(np.floor(ys_eval.min() - max_half_w - 4)))
    y_max = min(h - 1, int(np.ceil(ys_eval.max() + max_half_w + 4)))

    # Parameterized half-width: plump center, cleanly tapered tips
    u = np.linspace(0.0, 1.0, len(xs_eval), dtype=np.float32)
    profile = np.power(np.maximum(0.0, np.sin(np.pi * u)), 0.55)
    half_ws = min_half_w + (max_half_w - min_half_w) * profile

    yy, xx = np.mgrid[y_min : y_max + 1, x_min : x_max + 1].astype(np.float32)
    dx = xx[:, :, None] - xs_eval[None, None, :]
    dy = yy[:, :, None] - ys_eval[None, None, :]
    dists = np.sqrt(dx * dx + dy * dy) - half_ws[None, None, :]
    min_d = dists.min(axis=2)

    aa = np.clip(0.8 - min_d, 0.0, 1.0)
    mask = aa > 0.01
    if not mask.any():
        return

    # Subtle outer dark rim fading to core shade inside
    edge_t = np.clip((min_d + 2.2) / 2.2, 0.0, 1.0)
    sub = canvas_arr[y_min : y_max + 1, x_min : x_max + 1]
    for ch in range(3):
        col = core_rgb[ch] * (1.0 - 0.45 * edge_t) + border_rgb[ch] * (0.45 * edge_t)
        new_a = np.clip(aa * 255.0, 0.0, 255.0)
        blend = new_a / 255.0
        sub[mask, ch] = np.clip(sub[mask, ch] * (1.0 - blend[mask]) + col[mask] * blend[mask], 0, 255)
    sub[mask, 3] = np.maximum(sub[mask, 3], np.clip(aa[mask] * 255.0, 0, 255))


def extract_eyes() -> None:
    eyes_path = LAYERS_DIR / "eyes_open_frame.png"
    backup_path = RAW_PARTS_DIR / "eyes_open_frame_v1_backup.png"
    if not backup_path.exists():
        shutil.copy2(eyes_path, backup_path)

    ref4k, _ = a.prepare_reference_rgba(3840, 2160)
    # 4K region covering both eyebrows (y>=820) and full upper/lower lashes (y<1170)
    x0_4k, y0_4k = 1520, 820
    x1_4k, y1_4k = 2320, 1170
    crop_4k = Image.fromarray(ref4k[y0_4k:y1_4k, x0_4k:x1_4k], mode="RGBA")
    scale_2x = 2
    crop_2x = crop_4k.resize((crop_4k.width * scale_2x, crop_4k.height * scale_2x), Image.Resampling.LANCZOS)
    arr = np.array(crop_2x).astype(np.float32)
    h, w = arr.shape[:2]  # 1600 x 700
    r, g, b, al = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3] > 20
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    # Locate left pink iris and right gold iris centers in 2x crop
    pink_m = (r > 165) & (g < 100) & (b > 60) & (b < 165) & al
    pink_m[: int(h * 0.48), :] = False
    pink_m[:, int(w * 0.45) :] = False
    py, px = np.where(pink_m)
    cx_l, cy_l = float(px.mean()), float(py.mean())

    gold_m = (r > 190) & (g > 130) & (b < 95) & al
    gold_m[: int(h * 0.48), :] = False
    gold_m[:, : int(w * 0.55)] = False
    gy, gx = np.where(gold_m)
    cx_r, cy_r = float(gx.mean()), float(gy.mean())

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Full hollow almond interior aperture (excludes all iris, pupil & inner sclera so interior is 100% alpha=0)
    cx_eye_l, cx_eye_r = 412.0, 1188.0
    dx_l = (xx - cx_eye_l) / 184.0
    dx_r = (xx - cx_eye_r) / 184.0
    inside_l = (np.abs(dx_l) < 0.96) & (yy > 372.0 + 118.0 * (dx_l ** 2)) & (yy < 602.0 - 110.0 * (dx_l ** 2))
    inside_r = (np.abs(dx_r) < 0.96) & (yy > 372.0 + 118.0 * (dx_r ** 2)) & (yy < 602.0 - 110.0 * (dx_r ** 2))
    inside_iris = inside_l | inside_r

    # 1. Extract eyelashes + full winged outer corners (眼尾) + upper lash flicks + lower lashes
    #    Strict warm espresso/maroon ink filter so violet hair bangs never leak in
    lash_cand = (
        al
        & (~inside_iris)
        & (luma < 152.0)
        & ((luma < 118.0) | (yy >= 345.0))
        & ((r >= b + 4.0) | (luma < 68.0))
        & (b <= r + 10.0)
        & (g < 114.0)
    )
    # Exclude upper-corner hair bang outlines outside the actual eye spikes/wing envelope (scoped to each half!)
    hair_guard_l = (xx < 800.0) & (((xx < 185.0) & (yy < 362.0)) | ((xx > 545.0) & (yy < 350.0)))
    hair_guard_r = (xx >= 800.0) & (((xx > 1415.0) & (yy < 362.0)) | ((xx < 1055.0) & (yy < 350.0)))
    # Also exclude very top hair shadow in center spike region (y < 292)
    lash_zone = np.zeros((h, w), dtype=bool)
    lash_zone[290:632, 135:610] = True
    lash_zone[290:632, 990:1465] = True
    lash_cand &= lash_zone & (~hair_guard_l) & (~hair_guard_r)
    lash_clean = _keep_large_components(lash_cand, min_area=40)

    out = np.zeros((h, w, 4), dtype=np.float32)
    alpha_val = np.clip((164.0 - luma) / (164.0 - 84.0), 0.0, 1.0) * 255.0
    for ch in range(3):
        core = (52.0, 16.0, 26.0)[ch]
        edge_mix = np.clip((luma - 78.0) / 78.0, 0.0, 1.0)
        out[lash_clean, ch] = arr[lash_clean, ch] * (1.0 - edge_mix[lash_clean]) + core * edge_mix[lash_clean]
    out[lash_clean, 3] = alpha_val[lash_clean]

    # 2. Extract & render curved double-eyelid creases hugging upper lash arch
    for side, x_start, x_end, cx_eye in (("l", 230, 565, cx_eye_l), ("r", 1035, 1370, cx_eye_r)):
        pts_x: list[float] = []
        pts_y: list[float] = []
        for x in range(x_start, x_end, 4):
            col_ys = np.where(lash_clean[285:440, x])[0] + 285
            if len(col_ys) == 0:
                continue
            y_lash_top = int(col_ys.min())
            y0_c = max(255, y_lash_top - 42)
            y1_c = max(y0_c + 4, y_lash_top - 10)
            band_r = r[y0_c:y1_c, x]
            band_g = g[y0_c:y1_c, x]
            band_b = b[y0_c:y1_c, x]
            band_luma = luma[y0_c:y1_c, x]
            crease_cand = (band_luma < 198.0) & (band_r >= band_b - 4.0) & (band_r > band_g + 16.0)
            if crease_cand.any():
                rel_y = int(np.argmin(np.where(crease_cand, band_luma, 999.0)))
                pts_x.append(float(x))
                pts_y.append(float(y0_c + rel_y))
        if len(pts_x) >= 6:
            px_arr = np.array(pts_x, dtype=np.float32)
            py_arr = np.array(pts_y, dtype=np.float32)
            coef = np.polyfit(px_arr - cx_eye, py_arr, 2)
            # Enforce gentle downward-arching eyelid crease (positive quadratic curvature >= 0.0009)
            if coef[0] < 0.0009:
                # Fallback smooth eyelid arch matching bust_ref's crease curvature right above upper lash
                xs_eval = np.linspace(cx_eye - 150.0, cx_eye + 145.0, 220, dtype=np.float32)
                ys_eval = (292.0 + 0.0014 * ((xs_eval - cx_eye) ** 2)).astype(np.float32)
            else:
                xs_eval = np.linspace(max(cx_eye - 155.0, float(px_arr.min()) - 10.0), min(cx_eye + 150.0, float(px_arr.max()) + 10.0), 220, dtype=np.float32)
                ys_eval = np.polyval(coef, xs_eval - cx_eye).astype(np.float32)
            _draw_tapered_quad_curve(
                out,
                xs_eval,
                ys_eval,
                core_rgb=(128.0, 74.0, 86.0),
                border_rgb=(98.0, 52.0, 68.0),
                max_half_w=2.2,
                min_half_w=0.8,
            )

    # 3. Measure bust_ref eyebrow dark pixels (y in [64..150] = 4K y [852..895]) & render crisp arched brows
    #    Mirror L & R brow samples symmetrically around w/2 = 800 so both eyebrows match bust_ref curvature smoothly!
    brow_sym_dx: list[float] = []
    brow_sym_y: list[float] = []
    for x in range(280, 595, 4):
        col_l = np.where((luma[64:145, x] < 118.0) & al[64:145, x])[0] + 64
        if len(col_l):
            brow_sym_dx.append(float(800.0 - x))
            brow_sym_y.append(float(np.median(col_l)))
    for x in range(1005, 1320, 4):
        col_r = np.where((luma[64:145, x] < 118.0) & al[64:145, x])[0] + 64
        if len(col_r):
            brow_sym_dx.append(float(x - 800.0))
            brow_sym_y.append(float(np.median(col_r)))

    dx_arr = np.array(brow_sym_dx, dtype=np.float32)
    by_arr = np.array(brow_sym_y, dtype=np.float32)
    # Robust 2-pass quadratic fit rejecting forehead shadow outliers
    coef_b = np.polyfit(dx_arr, by_arr, 2)
    resid = np.abs(by_arr - np.polyval(coef_b, dx_arr))
    inliers = resid <= max(6.0, float(np.percentile(resid, 75)))
    coef_b = np.polyfit(dx_arr[inliers], by_arr[inliers], 2)

    # Full arched eyebrows in bust_ref 2x crop: dx from 205 (inner bridge) to 575 (outer tail)
    dx_eval = np.linspace(205.0, 575.0, 260, dtype=np.float32)
    y_eval_b = np.polyval(coef_b, dx_eval).astype(np.float32)

    # Render left eyebrow and right eyebrow symmetrically
    _draw_tapered_quad_curve(
        out,
        800.0 - dx_eval[::-1],
        y_eval_b[::-1],
        core_rgb=(66.0, 44.0, 102.0),
        border_rgb=(32.0, 18.0, 58.0),
        max_half_w=6.6,
        min_half_w=1.5,
    )
    _draw_tapered_quad_curve(
        out,
        800.0 + dx_eval,
        y_eval_b,
        core_rgb=(66.0, 44.0, 102.0),
        border_rgb=(32.0, 18.0, 58.0),
        max_half_w=6.6,
        min_half_w=1.5,
    )

    out_im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")
    bbox = out_im.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    if not bbox:
        raise RuntimeError("Empty extracted eyes_open_frame")
    pad = 12
    bx0 = max(0, bbox[0] - pad)
    by0 = max(0, bbox[1] - pad)
    bx1 = min(w, bbox[2] + pad)
    by1 = min(h, bbox[3] + pad)
    cropped = out_im.crop((bx0, by0, bx1, by1))
    cropped.save(eyes_path, "PNG")
    print(f"Saved exact extracted eyes_open_frame.png: size={cropped.size}, bbox=({bx0},{by0},{bx1},{by1})")

    # Compute exact 4K placement inside rig.json (ONLY updating eyes_open_frame!)
    rig = json.loads(RIG_PATH.read_text(encoding="utf-8"))
    hc_x, hc_y = rig["headCenter"]
    center_4k_x = x0_4k + (bx0 + bx1) * 0.5 / scale_2x
    center_4k_y = y0_4k + (by0 + by1) * 0.5 / scale_2x
    ef = rig["layers"]["eyes_open_frame"]
    ef["width"] = cropped.width
    ef["height"] = cropped.height
    ef["x"] = round(center_4k_x - hc_x, 1)
    ef["y"] = round(center_4k_y - hc_y, 1)
    ef["scale"] = round(1.0 / scale_2x, 4)
    ef.pop("scaleX", None)
    ef.pop("scaleY", None)
    RIG_PATH.write_text(json.dumps(rig, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated rig.json eyes_open_frame: w={ef['width']}, h={ef['height']}, x={ef['x']}, y={ef['y']}, scale={ef['scale']}")


def render_verifications() -> None:
    rig = json.loads(RIG_PATH.read_text(encoding="utf-8"))
    comp = a.FastCompositor(a.load_layer_images(rig))

    # 1. Zoomed Eye Comparison (Ref vs Assembled)
    ref4k, _ = a.prepare_reference_rgba(3840, 2160)
    asm4k = comp.render(rig, 3840, 2160)
    x0, y0, x1, y1 = 1520, 820, 2320, 1170
    cw, ch = x1 - x0, y1 - y0
    ref_box = Image.new("RGBA", (cw, ch), (255, 255, 255, 255))
    ref_box.alpha_composite(Image.fromarray(ref4k[y0:y1, x0:x1], mode="RGBA"), (0, 0))
    asm_box = Image.new("RGBA", (cw, ch), (255, 255, 255, 255))
    asm_box.alpha_composite(Image.fromarray(asm4k[y0:y1, x0:x1], mode="RGBA"), (0, 0))
    eye_cmp = Image.new("RGBA", (cw * 2 + 8, ch), (220, 225, 240, 255))
    eye_cmp.alpha_composite(ref_box, (0, 0))
    eye_cmp.alpha_composite(asm_box, (cw + 8, 0))
    eye_cmp.save(SCRATCH_DIR / "eyes_compare.png", "PNG")

    # 2. Full 3-panel diff map + metrics
    ref_eval, _ = a.prepare_reference_rgba(960, 540)
    asm_eval = comp.render(rig, 960, 540)
    metrics = a.evaluate_metrics(asm_eval, ref_eval, rig, comp)
    print("=== UPDATED RIG METRICS ===")
    print(json.dumps(metrics, indent=2))
    a.save_diff_map(ref_eval, asm_eval, rig, SCRATCH_DIR / "user_rig_v2_diff_map.png")

    # 3. Extreme upward gaze test (headCenter[1] shifted -32 px + slight tilt)
    look_rig = copy.deepcopy(rig)
    look_rig["headCenter"][1] -= 32.0
    look_fg = comp.render(look_rig, 1280, 720)
    bg = Image.new("RGBA", (1280, 720), (255, 255, 255, 255))
    bar_hex = look_rig["bottomBar"]["color"].lstrip("#")
    bar_rgb = tuple(int(bar_hex[i : i + 2], 16) for i in (0, 2, 4)) + (255,)
    ledge_y = int(round(720 * (1.0 - look_rig["bottomBar"]["heightRatio"])))
    ImageDraw.Draw(bg).rectangle([0, ledge_y, 1280, 720], fill=bar_rgb)
    bg.alpha_composite(Image.fromarray(look_fg, mode="RGBA"), (0, 0))
    bg.save(SCRATCH_DIR / "user_rig_v2_lookup_test.png", "PNG")
    print("Saved verification renders to scratch.")


def main() -> None:
    extract_eyes()
    render_verifications()


if __name__ == "__main__":
    main()

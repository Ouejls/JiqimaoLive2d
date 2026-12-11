"""Pure local ($0.00) fixes for:
1. Extending body.png neck upward by +120 px & filling the V-notch cutout (2267x1199 -> 2267x1319).
2. Extracting the two inner pink-tipped front-chest strands from sheet_side_hair_v2_backup.png
   into front_side_hair_l.png (949x1474) and front_side_hair_r.png (862x1471).
3. Saving a 3x zoomed eye/brow crop of bust_ref.png for eyes_open_frame reference.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
LAYERS_DIR = ROOT / "public" / "models" / "gemini" / "layers"
RAW_PARTS_DIR = ROOT / "chara" / "gemini" / "raw_parts"
BUST_REF_PATH = ROOT / "chara" / "gemini" / "bust_ref.png"
SCRATCH_DIR = Path(
    r"C:\Users\31056\.gemini\antigravity\brain\8713d919-112a-4441-8730-d190e947dbe7\scratch"
)


def extend_body_neck(pad_top: int = 120) -> None:
    body_path = LAYERS_DIR / "body.png"
    backup_path = RAW_PARTS_DIR / "body_layer_v1_backup.png"
    if not backup_path.exists():
        shutil.copy2(body_path, backup_path)

    orig = Image.open(backup_path).convert("RGBA")
    ow, oh = orig.size
    orig_arr = np.array(orig)

    # Sample clean neck outer outline & edge highlights from y=65..82 (no navy collar at these rows)
    band = orig_arr[65:82, :, :].astype(np.float32)
    alpha_mean = band[:, :, 3].mean(axis=0)
    rgb_mean = band[:, :, :3].mean(axis=0)

    # Left outline starts around x=942, inner skin reaches ~x=1015; right symmetrically ~1250..1325
    neck_xs = np.where(alpha_mean > 200)[0]
    base_lx = int(neck_xs.min())
    base_rx = int(neck_xs.max())

    # Build a full canonical symmetric neck row profile across u in [0, 1] using clean L/R wall samples
    wall_w = 55
    left_wall = np.concatenate([rgb_mean[base_lx : base_lx + wall_w], np.full((wall_w, 3), 255.0)], axis=0)[:wall_w]
    right_wall = rgb_mean[base_rx - wall_w + 1 : base_rx + 1]
    # Center skin tone sampled cleanly from y=70, x=980..1015 & mirrored
    center_skin = rgb_mean[980:1015].mean(axis=0)

    nw, nh = ow, oh + pad_top
    ext_arr = np.zeros((nh, nw, 4), dtype=np.uint8)
    # First paste original body at (0, pad_top)
    ext_arr[pad_top:, :, :] = orig_arr

    y_top = 18
    # Paint smooth neck column down to collar V-junction (pad_top + 128), completely erasing the V-cutout inner border
    y_blend_end = pad_top + 128
    for y in range(y_top, y_blend_end):
        t_up = max(0.0, min(1.0, (y_blend_end - y) / max(1.0, float(y_blend_end - y_top))))
        # Match actual outer neck outline at collar junction (x ~944..1323), slight upward taper
        lx = (base_lx + 2.0) + 3.0 * t_up
        rx = (base_rx - 2.0) - 3.0 * t_up
        ix0 = max(0, int(np.floor(lx)))
        ix1 = min(nw - 1, int(np.ceil(rx)))

        # Erase any stray horn spikes outside [ix0, ix1] in the upper neck rows above collar wrap
        if y < pad_top + 96:
            ext_arr[y, 900:ix0, 3] = 0
            ext_arr[y, ix1 + 1 : 1370, 3] = 0

        row = np.zeros((ix1 - ix0 + 1, 4), dtype=np.float32)
        for i, x in enumerate(range(ix0, ix1 + 1)):
            dl = x - lx
            dr = rx - x
            if 0 <= dl < wall_w and dl <= dr:
                k0 = int(np.floor(dl))
                k1 = min(wall_w - 1, k0 + 1)
                f = dl - k0
                rgb = left_wall[k0] * (1.0 - f) + left_wall[k1] * f
            elif 0 <= dr < wall_w and dr < dl:
                idx_r = wall_w - 1 - dr
                k0 = max(0, int(np.floor(idx_r)))
                k1 = min(wall_w - 1, k0 + 1)
                f = idx_r - k0
                rgb = right_wall[k0] * (1.0 - f) + right_wall[k1] * f
            else:
                rgb = center_skin

            row[i, :3] = rgb * (1.0 - 0.04 * t_up)
            edge_a = min(1.0, min(dl, dr) + 1.0)
            cap_a = min(1.0, (y - y_top + 1) / 14.0) if y < y_top + 14 else 1.0
            row[i, 3] = 255.0 * max(0.0, edge_a) * cap_a

        # Smooth transition into original neck skin & preserve navy collar below y = pad_top + 88
        if y >= pad_top + 88:
            orig_row = ext_arr[y, ix0 : ix1 + 1].astype(np.float32)
            # Keep navy collar pixels (and their dark edges) below collar rim
            is_collar = (orig_row[:, 3] > 200) & ((orig_row[:, 2] > orig_row[:, 0] + 4) | (orig_row[:, 0] < 95))
            if y < pad_top + 114:
                # Above collar V-bottom, navy collar only exists on the left/right edges, not center V-line
                mid_local = len(orig_row) // 2
                col_guard = np.zeros(len(orig_row), dtype=bool)
                col_guard[: max(0, mid_local - 90)] = True
                col_guard[min(len(orig_row), mid_local + 90) :] = True
                is_collar &= col_guard
            row[is_collar] = orig_row[is_collar]
            if y >= pad_top + 114:
                t_col = min(1.0, (y - (pad_top + 114)) / 14.0)
                bright_skin = (orig_row[:, 3] > 200) & (orig_row[:, 0] > 180) & (~is_collar)
                row[bright_skin, :3] = row[bright_skin, :3] * (1.0 - t_col) + orig_row[bright_skin, :3] * t_col
                row[bright_skin, 3] = 255.0

        ext_arr[y, ix0 : ix1 + 1] = np.clip(row, 0, 255).astype(np.uint8)

    ext_im = Image.fromarray(ext_arr, mode="RGBA")
    ext_im.save(body_path, "PNG")
    print(f"Extended body.png neck: {orig.size} -> {ext_im.size} (pad_top={pad_top})")


def _clean_and_crop(im: Image.Image, alpha_thresh: int = 8, pad: int = 12) -> Image.Image:
    arr = np.array(im.convert("RGBA"))
    alpha = arr[:, :, 3]
    arr[alpha < alpha_thresh, 3] = 0
    cleaned = Image.fromarray(arr, mode="RGBA")
    bbox = cleaned.getchannel("A").point(lambda v: 255 if v > alpha_thresh else 0).getbbox()
    if bbox:
        w, h = cleaned.size
        cleaned = cleaned.crop(
            (max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(w, bbox[2] + pad), min(h, bbox[3] + pad))
        )
    return cleaned


def extract_front_side_hair() -> None:
    bak_path = RAW_PARTS_DIR / "sheet_side_hair_v2_backup.png"
    if not bak_path.exists():
        raise FileNotFoundError(bak_path)

    sheet = Image.open(bak_path).convert("RGBA")
    sw, sh = sheet.size

    # Left half: extend root all the way up behind front_hair (y=0..), hug strand contour cleanly, and carve gap triangle
    l_crop = _clean_and_crop(sheet.crop((0, 0, sw // 2, sh)), alpha_thresh=8, pad=12)
    la = np.array(l_crop).astype(np.float32)
    lh, lw = la.shape[:2]
    ys_l_knots = [0, 160, 200, 240, 280, 320, 400, 440, 480, 520, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740, 760, 780, 800, 820, 840, 860, 880, 900, 920, 960, 1100, 1200, lh]
    xs_l_knots = [650, 650, 658, 660, 658, 662, 663, 662, 664, 668, 672, 674, 676, 677, 677, 676, 674, 672, 668, 663, 657, 651, 645, 640, 636, 634, 637, 635, 615, 590, 590, 595, 595]
    xs_grid_l = np.arange(lw, dtype=np.float32)
    for y in range(0, lh):
        x_cut = float(np.interp(y, ys_l_knots, xs_l_knots))
        keep_x = np.clip((xs_grid_l - x_cut) / 2.0, 0.0, 1.0)
        la[y, :, 3] *= keep_x
    gap_l_y = [662, 680, 700, 720, 740, 760, 780, 800, 820, 836]
    gap_l_x0 = [691, 689, 685, 679, 673, 665, 659, 653, 648, 646]
    gap_l_x1 = [691, 692, 695, 698, 700, 701, 701, 700, 699, 697]
    for y in range(662, 837):
        gx0 = float(np.interp(y, gap_l_y, gap_l_x0))
        gx1 = float(np.interp(y, gap_l_y, gap_l_x1))
        if gx1 > gx0:
            in_gap = np.clip((xs_grid_l - gx0) / 1.5, 0.0, 1.0) * np.clip((gx1 - xs_grid_l) / 1.5, 0.0, 1.0)
            la[y, :, 3] *= (1.0 - in_gap)
    out_l = Image.fromarray(np.clip(la, 0, 255).astype(np.uint8), mode="RGBA")
    out_l.save(LAYERS_DIR / "front_side_hair_l.png", "PNG")
    print(f"Saved front_side_hair_l.png: {out_l.size}")

    # Right half: extend root all the way up behind front_hair (y=0..), recover thin looping strand, and carve gap triangle
    r_crop = _clean_and_crop(sheet.crop((sw // 2, 0, sw, sh)), alpha_thresh=8, pad=12)
    ra = np.array(r_crop).astype(np.float32)
    rh, rw = ra.shape[:2]
    ys_r_knots = [0, 160, 200, 240, 280, 320, 400, 440, 480, 520, 560, 580, 600, 640, 660, 680, 700, 720, 740, 760, 780, 800, 820, 840, 860, 900, 960, 1040, 1100, 1200, rh]
    xs_r_knots = [285, 276, 266, 265, 271, 269, 269, 270, 271, 269, 266, 265, 266, 266, 267, 269, 271, 273, 275, 275, 272, 268, 262, 254, 250, 280, 325, 360, 365, 365, 365]
    xs_grid_r = np.arange(rw, dtype=np.float32)
    for y in range(0, rh):
        x_cut = float(np.interp(y, ys_r_knots, xs_r_knots))
        keep_x = np.clip(((x_cut + 2.0) - xs_grid_r) / 2.0, 0.0, 1.0)
        ra[y, :, 3] *= keep_x
    gap_r_y = [685, 700, 720, 740, 760, 780, 800, 820, 830]
    gap_r_x0 = [260, 259, 257, 254, 250, 245, 239, 233, 230]
    gap_r_x1 = [260, 262, 263, 263, 262, 259, 255, 249, 244]
    for y in range(685, 831):
        gx0 = float(np.interp(y, gap_r_y, gap_r_x0))
        gx1 = float(np.interp(y, gap_r_y, gap_r_x1))
        if gx1 > gx0:
            in_gap = np.clip((xs_grid_r - gx0) / 1.5, 0.0, 1.0) * np.clip((gx1 - xs_grid_r) / 1.5, 0.0, 1.0)
            ra[y, :, 3] *= (1.0 - in_gap)
    out_r = Image.fromarray(np.clip(ra, 0, 255).astype(np.uint8), mode="RGBA")
    out_r.save(LAYERS_DIR / "front_side_hair_r.png", "PNG")
    print(f"Saved front_side_hair_r.png: {out_r.size}")


def export_eyes_ref_crop() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    ref = Image.open(BUST_REF_PATH).convert("RGBA")
    rw, rh = ref.size
    crop = ref.crop((int(rw * 0.39), int(rh * 0.38), int(rw * 0.61), int(rh * 0.56)))
    zoom = crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.LANCZOS)
    out = SCRATCH_DIR / "bust_ref_eyes_crop.png"
    zoom.save(out, "PNG")
    print(f"Saved eye reference crop {out}: {zoom.size}")


def main() -> None:
    extend_body_neck(120)
    extract_front_side_hair()
    export_eyes_ref_crop()


if __name__ == "__main__":
    main()

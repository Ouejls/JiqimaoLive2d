"""Single-call OpenRouter Nano Banana 3 generator for clean uncut side_hair sprite sheet.

Usage:
  python tools/gen_side_hair_openrouter.py --list-models
  python tools/gen_side_hair_openrouter.py --generate --model <id> --endpoint <images|chat>
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BUST_REF_PATH = ROOT / "chara" / "gemini" / "bust_ref.png"
FRONT_HAIR_PATH = ROOT / "public" / "models" / "gemini" / "layers" / "front_hair.png"
RAW_PARTS_DIR = ROOT / "chara" / "gemini" / "raw_parts"
SCRATCH_DIR = Path(
    r"C:\Users\31056\.gemini\antigravity\brain\8713d919-112a-4441-8730-d190e947dbe7\scratch"
)
SHEET_PATH = RAW_PARTS_DIR / "sheet_side_hair.png"
SHEET_V2_BACKUP_PATH = RAW_PARTS_DIR / "sheet_side_hair_v2_backup.png"
OUT_PATH = RAW_PARTS_DIR / "sheet_side_hair_new.png"
COMPLETED_RAW_PATH = RAW_PARTS_DIR / "sheet_side_hair_completed_raw.png"
LAYERS_DIR = ROOT / "public" / "models" / "gemini" / "layers"
EYES_FRAME_PATH = LAYERS_DIR / "eyes_open_frame.png"
EYES_FRAME_V1_BACKUP = RAW_PARTS_DIR / "eyes_open_frame_v1_backup.png"
EYES_FRAME_V2_RAW = RAW_PARTS_DIR / "eyes_open_frame_v2_raw.png"
EYES_REF_CROP = SCRATCH_DIR / "bust_ref_eyes_crop.png"

EYES_REDRAW_PROMPT = """Generate a crisp 21:9 transparent PNG sprite of ONLY the character's open eye frames (upper eyelashes, double-eyelid creases, thin lower lash lines, and eyebrows), matching Reference 1 (bust_ref eye closeup) 100% faithfully in cel-shaded anime art style and exact hollow transparent format of Reference 2 (eyes_open_frame).

Study Reference 1 carefully for what needs improvement over Reference 2:
1. EYEBROWS: Match Reference 1's graceful arched brow curve cleanly (softly arched, smooth taper toward the outer ends).
2. UPPER EYELASHES & EYE CORNERS: Match Reference 1's NOTICEABLY THICKER, BOLDER, RICHER ARCHED upper eyelashes with warm deep plum-brown/black ink shading and noticeably THICKER winged outer eye corners (眼尾加厚、向上斜飞翘起，上睫毛整体弧度更饱满且更有厚重感) plus the distinct crisp outer upper lash flicks seen in Reference 1.
3. DOUBLE EYELID & LOWER LASH: Delicate thin curved eyelid fold lines right above each upper lash, and thin curved lower lash lines beneath each eye.

CRITICAL TRANSPARENCY RULES:
- Inside BOTH eyes MUST BE 100% EMPTY TRANSPARENT (alpha = 0): ZERO white sclera, ZERO pink or gold iris, ZERO pupils, ZERO eye highlights.
- NO skin, NO blush, NO nose, NO forehead bangs, NO purple hair.
- Background MUST BE 100% genuine transparent RGBA (alpha = 0), NO white background, NO checkerboard pattern.
- Align left & right eye spacing and overall horizontal framing cleanly like Reference 2."""

SHOULDER_COMPLETE_PROMPT = """Edit Reference 1 (the transparent PNG layer sheet containing two separated anime side-hair pieces: left piece side_hair_l and right piece side_hair_r).

Keep the EXACT canvas layout, scale, hair buns (odango), hanging gold beaded star charm on the right piece, outer curls, colors, dark purple-navy cel-shaded lineart, and ALL existing strands in Reference 1 UNCHANGED.

FIX ONLY ONE ISSUE:
Both the left hair piece and the right hair piece currently have a missing concave shoulder-shaped notch / flat diagonal cutout gap on their lower-inner side (around y = 45% to 75% where the character's shoulders previously occluded the hair).
Inpaint and seamlessly complete ONLY that concave shoulder-cutout notch on BOTH the left piece and the right piece so each side hair sheet forms a continuous, solid, natural curtain of long wavy hair flowing straight down and slightly inward behind the shoulders — using the exact same blue-violet upper hair shading smoothly transitioning to pastel lilac-pink lower strands and curls, with continuous natural hair lineart and zero flat horizontal cuts, zero straight diagonal edges, and zero shoulder-shaped holes.

Keep the middle gap (x = 45%..55%) completely empty and maintain a 100% genuine transparent RGBA background (alpha = 0)."""

PROMPT = """Generate a crisp 2K 16:9 anime Live2D layer sheet PNG with a 100% GENUINE TRANSPARENT BACKGROUND (alpha=0 everywhere outside the two hair parts, NO white background, NO checkerboard pattern).

Reference 1 is the master bust illustration (bust_ref.png) showing exact cel-shaded anime art style, dark purple-navy lineart, violet-blue-to-pastel-pink hair gradient, left/right side hair buns (odango), hanging gold beaded star charm on the right, and voluminous sweeping side hair locks.
Reference 2 is the front_hair layer that ALREADY exists and will be rendered ON TOP of these side hair layers.

CRITICAL EXCLUSION RULES:
- DO NOT draw ANY hair or accessory already in Reference 2 (front_hair.png):
  * NO top head crown / central hair parting arch
  * NO forehead bangs
  * NO inward-curving cheek-framing front bangs (the locks hugging the face cheeks are already in Reference 2!)
  * NO large metallic star hairclip
- DO NOT draw cat ears, face, eyes, neck, body, shoulders, tail, floating stars, or hands.

Draw ONLY TWO cleanly separated sprite pieces side by side:
1. LEFT HALF (strictly within the left 45% of image width): ONLY the character's left round hair bun (odango) with its small outer wispy curl + the full, voluminous left long wavy side hair locks flowing down and flaring outward from beneath the left bun (blue-violet upper strands transitioning smoothly into soft pink curled tips, matching Reference 1). Top inner edge of the bun may curve naturally cleanly without any forehead/cheek bangs attached.
2. RIGHT HALF (strictly within the right 45% of image width): ONLY the character's right round hair bun (odango) + the thin hanging gold beaded chain with small four-point gold star charm dangling beneath the bun + the full, voluminous right long wavy side hair locks flowing down and flaring outward from beneath the right bun (blue-violet upper strands transitioning smoothly into lilac-pink curled tips, matching Reference 1).

Leave a wide empty transparent vertical gap in the middle 10% (x = 45%..55%) so left and right parts do not touch or overlap. Output native RGBA transparent PNG."""


def _encode_png_data_url(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _api_request(url: str, api_key: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost",
        "X-Title": "Live2d-SideHair-Gen",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:1000]}") from exc


def list_models(api_key: str) -> None:
    print("=== GET /api/v1/images/models (filtered: gemini/banana/image) ===")
    try:
        img_models = _api_request("https://openrouter.ai/api/v1/images/models", api_key)
        for m in img_models.get("data", []):
            mid = m.get("id", "")
            if any(k in mid.lower() for k in ("gemini", "banana", "google")):
                print(
                    json.dumps(
                        {
                            "id": mid,
                            "name": m.get("name"),
                            "pricing": m.get("pricing"),
                            "supported_parameters": m.get("supported_parameters"),
                            "input_modalities": m.get("architecture", {}).get("input_modalities"),
                            "output_modalities": m.get("architecture", {}).get("output_modalities"),
                        },
                        ensure_ascii=False,
                    )
                )
    except Exception as exc:
        print(f"/images/models query note: {exc}")

    print("\n=== GET /api/v1/models (filtered: google & output image) ===")
    all_models = _api_request("https://openrouter.ai/api/v1/models", api_key)
    for m in all_models.get("data", []):
        mid = m.get("id", "")
        arch = m.get("architecture", {}) or {}
        out_mod = arch.get("output_modalities") or []
        if ("gemini" in mid.lower() or "banana" in mid.lower()) and ("image" in out_mod or "image" in mid.lower()):
            print(
                json.dumps(
                    {
                        "id": mid,
                        "name": m.get("name"),
                        "pricing": m.get("pricing"),
                        "supported_parameters": m.get("supported_parameters"),
                        "input_modalities": arch.get("input_modalities"),
                        "output_modalities": out_mod,
                    },
                    ensure_ascii=False,
                )
            )


def _decode_image_from_url_or_b64(val: str) -> bytes:
    if val.startswith("data:image/"):
        _, b64 = val.split(",", 1)
        return base64.b64decode(b64)
    if val.startswith("http://") or val.startswith("https://"):
        with urllib.request.urlopen(val, timeout=120) as resp:
            return resp.read()
    return base64.b64decode(val)


def _fetch_supported_params(api_key: str, model_id: str) -> list[str]:
    try:
        res = _api_request("https://openrouter.ai/api/v1/images/models", api_key)
        for m in res.get("data", []):
            if m.get("id") == model_id:
                return list(m.get("supported_parameters") or [])
    except Exception:
        pass
    return []


def generate(api_key: str, model_id: str, endpoint: str) -> None:
    if not BUST_REF_PATH.exists():
        raise FileNotFoundError(BUST_REF_PATH)
    if not FRONT_HAIR_PATH.exists():
        raise FileNotFoundError(FRONT_HAIR_PATH)

    ref1_url = _encode_png_data_url(BUST_REF_PATH)
    ref2_url = _encode_png_data_url(FRONT_HAIR_PATH)

    if endpoint == "images":
        supported = set(_fetch_supported_params(api_key, model_id))
        payload: dict[str, Any] = {
            "model": model_id,
            "prompt": PROMPT,
        }
        if not supported or "input_references" in supported:
            payload["input_references"] = [
                {"type": "image_url", "image_url": {"url": ref1_url}},
                {"type": "image_url", "image_url": {"url": ref2_url}},
            ]
        if "output_format" in supported:
            payload["output_format"] = "png"
        if "background" in supported:
            payload["background"] = "transparent"
        if "aspect_ratio" in supported or not supported:
            payload["aspect_ratio"] = "16:9"
        if "resolution" in supported:
            payload["resolution"] = "2K"
        print(f"POST /api/v1/images model={model_id} keys={sorted(payload.keys())} supported={sorted(supported)}")
        resp = _api_request("https://openrouter.ai/api/v1/images", api_key, payload)
        data = resp.get("data") or []
        if not data:
            raise RuntimeError(f"No image data returned: {json.dumps(resp)[:1200]}")
        item = data[0]
        raw_str = item.get("b64_json") or item.get("url")
        if not raw_str:
            raise RuntimeError(f"Missing b64_json/url in item: {list(item.keys())}")
        img_bytes = _decode_image_from_url_or_b64(raw_str)
    else:
        payload = {
            "model": model_id,
            "modalities": ["image", "text"],
            "image_config": {
                "aspect_ratio": "16:9",
                "image_size": "2K",
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": ref1_url}},
                        {"type": "image_url", "image_url": {"url": ref2_url}},
                    ],
                }
            ],
        }
        print(f"POST /api/v1/chat/completions model={model_id}")
        resp = _api_request("https://openrouter.ai/api/v1/chat/completions", api_key, payload)
        msg = (resp.get("choices") or [{}])[0].get("message", {}) or {}
        images = msg.get("images") or []
        img_url = None
        if images:
            first = images[0]
            if isinstance(first, dict):
                img_url = (first.get("image_url") or {}).get("url") or first.get("url")
            elif isinstance(first, str):
                img_url = first
        if not img_url and isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") in ("image_url", "output_image"):
                    img_url = (part.get("image_url") or {}).get("url") or part.get("url")
                    if img_url:
                        break
        if not img_url:
            raise RuntimeError(f"No image found in chat response: {json.dumps(resp)[:1200]}")
        img_bytes = _decode_image_from_url_or_b64(img_url)

    usage = resp.get("usage")
    if usage:
        print(f"Usage: {json.dumps(usage)}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_bytes(img_bytes)

    im = Image.open(OUT_PATH).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3]
    alpha_zero = int((alpha == 0).sum())
    mid_start = int(im.width * 0.45)
    mid_end = int(im.width * 0.55)
    mid_nonzero = int((alpha[:, mid_start:mid_end] > 15).sum())
    print(
        f"Saved {OUT_PATH}: size={im.size}, mode={Image.open(OUT_PATH).mode}, "
        f"alpha==0={alpha_zero}/{alpha.size}, mid_gap_nonzero(45%..55%)={mid_nonzero}"
    )


def complete_shoulder(api_key: str, model_id: str) -> None:
    if not SHEET_PATH.exists():
        raise FileNotFoundError(SHEET_PATH)
    ref_url = _encode_png_data_url(SHEET_PATH)
    supported = set(_fetch_supported_params(api_key, model_id))
    payload: dict[str, Any] = {
        "model": model_id,
        "prompt": SHOULDER_COMPLETE_PROMPT,
    }
    if not supported or "input_references" in supported:
        payload["input_references"] = [{"type": "image_url", "image_url": {"url": ref_url}}]
    if "output_format" in supported:
        payload["output_format"] = "png"
    if "background" in supported:
        payload["background"] = "transparent"
    if "aspect_ratio" in supported or not supported:
        payload["aspect_ratio"] = "16:9"
    if "resolution" in supported:
        payload["resolution"] = "2K"

    print(f"POST /api/v1/images (--complete-shoulder) model={model_id} keys={sorted(payload.keys())}")
    resp = _api_request("https://openrouter.ai/api/v1/images", api_key, payload)
    data = resp.get("data") or []
    if not data:
        raise RuntimeError(f"No image data returned: {json.dumps(resp)[:1200]}")
    item = data[0]
    raw_str = item.get("b64_json") or item.get("url")
    if not raw_str:
        raise RuntimeError(f"Missing b64_json/url in item: {list(item.keys())}")
    img_bytes = _decode_image_from_url_or_b64(raw_str)

    usage = resp.get("usage")
    if usage:
        print(f"Usage: {json.dumps(usage)}")

    COMPLETED_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMPLETED_RAW_PATH.write_bytes(img_bytes)

    im = Image.open(COMPLETED_RAW_PATH).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3]
    alpha_zero = int((alpha == 0).sum())
    mid_nonzero = int((alpha[:, int(im.width * 0.45) : int(im.width * 0.55)] > 15).sum())
    print(
        f"Saved {COMPLETED_RAW_PATH}: size={im.size}, mode={Image.open(COMPLETED_RAW_PATH).mode}, "
        f"alpha==0={alpha_zero}/{alpha.size}, mid_gap_nonzero={mid_nonzero}"
    )


def merge_shoulder() -> None:
    """Pixel-lock completed lower shoulder hair BEHIND existing layers/side_hair_l/r without changing dimensions."""
    if not COMPLETED_RAW_PATH.exists():
        raise FileNotFoundError(COMPLETED_RAW_PATH)
    if SHEET_PATH.exists() and not SHEET_V2_BACKUP_PATH.exists():
        shutil.copy2(SHEET_PATH, SHEET_V2_BACKUP_PATH)

    comp_sheet = Image.open(COMPLETED_RAW_PATH).convert("RGBA")
    cw, ch = comp_sheet.size

    merged_halves: list[Image.Image] = []
    for side, x0, x1 in (("l", 0, cw // 2), ("r", cw // 2, cw)):
        orig_path = LAYERS_DIR / f"side_hair_{side}.png"
        orig_im = Image.open(orig_path).convert("RGBA")
        ow, oh = orig_im.size
        orig_arr = np.array(orig_im)
        orig_mask_top = orig_arr[: int(oh * 0.45), :, 3] > 20

        sub = comp_sheet.crop((x0, 0, x1, ch))
        sub_arr = np.array(sub)
        sub_arr[sub_arr[:, :, 3] < 8, 3] = 0
        sub_clean = Image.fromarray(sub_arr, mode="RGBA")
        bbox = sub_clean.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
        if not bbox:
            raise RuntimeError(f"Empty completed half for side_hair_{side}")
        pad = 12
        tight = sub_clean.crop(
            (max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(sub.width, bbox[2] + pad), min(sub.height, bbox[3] + pad))
        )
        resized = tight.resize((ow, oh), Image.Resampling.LANCZOS)
        r_arr = np.array(resized)

        # Sub-pixel alignment via upper 45% bun/crown silhouette overlap
        best_score = -1
        best_dx, best_dy = 0, 0
        top_h = int(oh * 0.45)
        r_top = r_arr[:top_h, :, 3] > 20
        for dy in range(-20, 21, 2):
            for dx in range(-20, 21, 2):
                shifted = np.zeros_like(r_top)
                y_src0 = max(0, -dy)
                y_src1 = min(top_h, top_h - dy)
                y_dst0 = max(0, dy)
                y_dst1 = min(top_h, top_h + dy)
                x_src0 = max(0, -dx)
                x_src1 = min(ow, ow - dx)
                x_dst0 = max(0, dx)
                x_dst1 = min(ow, ow + dx)
                if y_src1 > y_src0 and x_src1 > x_src0:
                    shifted[y_dst0:y_dst1, x_dst0:x_dst1] = r_top[y_src0:y_src1, x_src0:x_src1]
                score = int((orig_mask_top & shifted).sum()) - int((orig_mask_top ^ shifted).sum()) // 2
                if score > best_score:
                    best_score = score
                    best_dx, best_dy = dx, dy
        # 1px fine refine around best_dx, best_dy
        for dy in range(best_dy - 2, best_dy + 3):
            for dx in range(best_dx - 2, best_dx + 3):
                shifted = np.zeros_like(r_top)
                y_src0, y_src1 = max(0, -dy), min(top_h, top_h - dy)
                y_dst0, y_dst1 = max(0, dy), min(top_h, top_h + dy)
                x_src0, x_src1 = max(0, -dx), min(ow, ow - dx)
                x_dst0, x_dst1 = max(0, dx), min(ow, ow + dx)
                if y_src1 > y_src0 and x_src1 > x_src0:
                    shifted[y_dst0:y_dst1, x_dst0:x_dst1] = r_top[y_src0:y_src1, x_src0:x_src1]
                score = int((orig_mask_top & shifted).sum()) - int((orig_mask_top ^ shifted).sum()) // 2
                if score > best_score:
                    best_score = score
                    best_dx, best_dy = dx, dy

        aligned = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
        aligned.paste(resized, (best_dx, best_dy))
        al_arr = np.array(aligned)

        # Restrict new completion to lower region (y >= 0.44*h with smooth 24px feather to 0.48*h)
        y_start = int(oh * 0.44)
        y_end = max(y_start + 24, int(oh * 0.48))
        al_arr[:y_start, :, 3] = 0
        for y in range(y_start, min(oh, y_end)):
            t = (y - y_start) / max(1, y_end - y_start)
            al_arr[y, :, 3] = np.round(al_arr[y, :, 3].astype(np.float32) * t).astype(np.uint8)

        # Composite ORIGINAL side_hair ON TOP OF aligned completed lower hair -> 0 drift, 0 loss of original lineart
        out_im = Image.fromarray(al_arr, mode="RGBA")
        out_im.alpha_composite(orig_im, (0, 0))
        out_im.save(orig_path, "PNG")
        merged_halves.append(out_im)
        print(f"Merged side_hair_{side}: size={out_im.size}, shift=({best_dx},{best_dy}), score={best_score}")

    # Rebuild sheet_side_hair.png (2720x1530) with completed halves so process_layers.py keeps the fix
    sheet_out = Image.new("RGBA", (2720, 1530), (0, 0, 0, 0))
    for idx, half_im in enumerate(merged_halves):
        half_x0 = 1360 * idx
        cx_pad = (1360 - half_im.width) // 2
        cy_pad = (1530 - half_im.height) // 2
        sheet_out.alpha_composite(half_im, (half_x0 + max(0, cx_pad), max(0, cy_pad)))
    sheet_out.save(SHEET_PATH, "PNG")
    print(f"Updated {SHEET_PATH}")


def redraw_eyes_frame(api_key: str, model_id: str) -> None:
    if not EYES_REF_CROP.exists():
        raise FileNotFoundError(EYES_REF_CROP)
    if not EYES_FRAME_PATH.exists():
        raise FileNotFoundError(EYES_FRAME_PATH)

    ref1_url = _encode_png_data_url(EYES_REF_CROP)
    ref2_url = _encode_png_data_url(EYES_FRAME_PATH)
    supported = set(_fetch_supported_params(api_key, model_id))
    payload: dict[str, Any] = {
        "model": model_id,
        "prompt": EYES_REDRAW_PROMPT,
    }
    if not supported or "input_references" in supported:
        payload["input_references"] = [
            {"type": "image_url", "image_url": {"url": ref1_url}},
            {"type": "image_url", "image_url": {"url": ref2_url}},
        ]
    if "output_format" in supported:
        payload["output_format"] = "png"
    if "background" in supported:
        payload["background"] = "transparent"
    if "aspect_ratio" in supported or not supported:
        payload["aspect_ratio"] = "21:9"
    if "resolution" in supported:
        payload["resolution"] = "2K"

    print(f"POST /api/v1/images (--redraw-eyes-frame) model={model_id} keys={sorted(payload.keys())}")
    resp = _api_request("https://openrouter.ai/api/v1/images", api_key, payload)
    data = resp.get("data") or []
    if not data:
        raise RuntimeError(f"No image data returned: {json.dumps(resp)[:1200]}")
    item = data[0]
    raw_str = item.get("b64_json") or item.get("url")
    if not raw_str:
        raise RuntimeError(f"Missing b64_json/url in item: {list(item.keys())}")
    img_bytes = _decode_image_from_url_or_b64(raw_str)

    usage = resp.get("usage")
    if usage:
        print(f"Usage: {json.dumps(usage)}")

    EYES_FRAME_V2_RAW.parent.mkdir(parents=True, exist_ok=True)
    EYES_FRAME_V2_RAW.write_bytes(img_bytes)

    im = Image.open(EYES_FRAME_V2_RAW).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3]
    alpha_zero = int((alpha == 0).sum())
    print(f"Saved {EYES_FRAME_V2_RAW}: size={im.size}, mode={Image.open(EYES_FRAME_V2_RAW).mode}, alpha==0={alpha_zero}/{alpha.size}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--complete-shoulder", action="store_true")
    parser.add_argument("--merge-shoulder", action="store_true")
    parser.add_argument("--redraw-eyes-frame", action="store_true")
    parser.add_argument("--model", default="google/gemini-nano-banana-3")
    parser.add_argument("--endpoint", choices=["images", "chat"], default="chat")
    args = parser.parse_args()

    if args.merge_shoulder:
        merge_shoulder()
        return

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set")

    if args.list_models:
        list_models(api_key)
    elif args.generate:
        if not args.model:
            raise ValueError("--model is required with --generate")
        generate(api_key, args.model, args.endpoint)
    elif args.complete_shoulder:
        complete_shoulder(api_key, args.model)
    elif args.redraw_eyes_frame:
        redraw_eyes_frame(api_key, args.model)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

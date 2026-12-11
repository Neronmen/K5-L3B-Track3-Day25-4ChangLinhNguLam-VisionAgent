"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    sx, sy = img_w / 1000.0, img_h / 1000.0
    px = [round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)]
    # Kẹp vào trong ảnh để box lệch biên vẫn vẽ được.
    return [min(max(px[0], 0), img_w), min(max(px[1], 0), img_h),
            min(max(px[2], 0), img_w), min(max(px[3], 0), img_h)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    width = max(3, round(min(w, h) / 150))
    font_size = max(12, round(min(w, h) / 30))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow cũ không nhận size
        font = ImageFont.load_default()

    # Vùng caption (góc trên trái) — nhãn box phải né vùng này để không bị che.
    cap_rect = None
    if caption:
        cl, ct, cr, cb = draw.textbbox((0, 0), caption, font=font)
        cap_rect = (0, 0, (cr - cl) + 12, (cb - ct) + 12)

    def _label(xy, text, color):
        x, y = xy
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        tw, th = r - l, b - t
        pad = 3
        tx = min(max(x, 0), max(w - tw - 2 * pad, 0))
        # Nhãn đặt ngay trên box; sát mép trên thì đặt vào trong box.
        ty = y - th - 2 * pad if y - th - 2 * pad >= 0 else y
        if cap_rect and tx < cap_rect[2] and ty < cap_rect[3]:
            ty = max(y, cap_rect[3])  # đẩy xuống dưới caption
        draw.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=color)
        draw.text((tx + pad - l, ty + pad - t), text, fill=(255, 255, 255), font=font)

    for box, color, name in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if box is None:
            continue
        px1, py1, px2, py2 = norm1000_to_pixels(box, w, h)
        # Pillow báo lỗi nếu góc bị đảo -> sắp lại cho chắc.
        x1, x2 = sorted((px1, px2))
        y1, y2 = sorted((py1, py2))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        _label((x1, y1), name, color)

    if cap_rect:
        draw.rectangle(list(cap_rect), fill=(0, 0, 0))
        draw.text((6 - cl, 6 - ct), caption, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path

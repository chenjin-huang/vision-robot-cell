"""Render the N4a post side-by-side image.

Inputs (only): posts/N4a/media/{n4a_gate_box_trial.png, n4a_gate_empty_trial.png,
n4a_gate_frames.json}. Output: posts/N4a/media/n4a_side_by_side.png (1208 px wide).

Both outlines (true and located) are projected with T_base_cam_true, the camera
that made the image. Outlines are the box top face (centre + R @ (+-sx/2, +-sy/2, +sz/2)).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "posts" / "N4a" / "media"
OUT = MEDIA / "n4a_side_by_side.png"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
TC_INDEX = 3  # face index of "Noto Sans CJK TC" inside the .ttc

PANEL_W, PANEL_H = 604, 453
TITLE_H, CAPTION_H = 40, 58
INSET_ZOOM = 4          # inset magnification relative to the full-res camera image
INSET_CROP = 56         # full-res pixels per side of the inset crop
EST_COL = (230, 0, 160)    # magenta, solid: located
TRUE_COL = (255, 225, 0)   # yellow, dashed: true
FRAME_COL = (255, 255, 255)


def font(size, bold=False):
    path = FONT_BOLD if bold and Path(FONT_BOLD).exists() else FONT
    try:
        return ImageFont.truetype(path, size, index=TC_INDEX)
    except OSError:
        return ImageFont.truetype(path, size)


def top_face_px(K, T_base_cam, T_base_obj, size):
    sx, sy, sz = size
    local = np.array([[sx / 2, sy / 2, sz / 2], [-sx / 2, sy / 2, sz / 2],
                      [-sx / 2, -sy / 2, sz / 2], [sx / 2, -sy / 2, sz / 2]])
    pts = (T_base_obj[:3, :3] @ local.T).T + T_base_obj[:3, 3]
    T_cam_base = np.linalg.inv(T_base_cam)
    pc = (T_cam_base[:3, :3] @ pts.T).T + T_cam_base[:3, 3]
    uv = (K @ pc.T).T
    return uv[:, :2] / uv[:, 2:3]


def poly(draw, pts, col, width, dashed=False, dash=7, gap=5):
    pts = [tuple(p) for p in pts] + [tuple(pts[0])]
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.array(a), np.array(b)
        if not dashed:
            draw.line([tuple(a), tuple(b)], fill=col, width=width)
            continue
        L = np.linalg.norm(b - a)
        d = (b - a) / max(L, 1e-9)
        s = 0.0
        while s < L:
            e = min(s + dash, L)
            draw.line([tuple(a + d * s), tuple(a + d * e)], fill=col, width=width)
            s = e + gap


def text_box(draw, xy, text, f, fill=(255, 255, 255), bg=(0, 0, 0, 170), pad=4):
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=f)
    draw.rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], fill=bg)
    draw.text(xy, text, font=f, fill=fill)


def box_panel(trial):
    img = Image.open(MEDIA / trial["file"]).convert("RGB")
    W, H = img.size
    K = np.array(trial["K"])
    Tc = np.array(trial["T_base_cam_true"])
    size = trial["object_size_m"]
    uv_t = top_face_px(K, Tc, np.array(trial["T_base_object_true"]), size)
    uv_e = top_face_px(K, Tc, np.array(trial["T_base_object_est"]), size)

    s = PANEL_W / W
    panel = img.resize((PANEL_W, PANEL_H), Image.LANCZOS)
    d = ImageDraw.Draw(panel, "RGBA")
    poly(d, uv_t * s, TRUE_COL, 1)
    poly(d, uv_e * s, EST_COL, 1)

    # Inset: nearest-neighbour 4x crop of the full-res image around the box.
    c = np.vstack([uv_t, uv_e]).mean(axis=0)
    x0 = int(round(c[0] - INSET_CROP / 2))
    y0 = int(round(c[1] - INSET_CROP / 2))
    crop = img.crop((x0, y0, x0 + INSET_CROP, y0 + INSET_CROP))
    Z = INSET_ZOOM
    inset = crop.resize((INSET_CROP * Z, INSET_CROP * Z), Image.NEAREST)
    di = ImageDraw.Draw(inset)
    off = np.array([x0, y0], float)
    # pixel centres: full-res pixel (i) covers inset [i*Z, (i+1)*Z)
    poly(di, (uv_e - off + 0.5) * Z, EST_COL, 4)
    poly(di, (uv_t - off + 0.5) * Z, TRUE_COL, 2, dashed=True, dash=8, gap=6)

    # Place inset in the panel corner farthest from the box.
    bx, by = c * s
    iw = inset.size[0]
    m = 8
    cands = [(m, TITLE_H * 0 + m), (PANEL_W - iw - m, m),
             (m, PANEL_H - iw - m), (PANEL_W - iw - m, PANEL_H - iw - m)]
    ix, iy = max(cands, key=lambda p: (p[0] + iw / 2 - bx) ** 2 + (p[1] + iw / 2 - by) ** 2)
    d.rectangle([bx - INSET_CROP * s / 2, by - INSET_CROP * s / 2,
                 bx + INSET_CROP * s / 2, by + INSET_CROP * s / 2], outline=FRAME_COL, width=1)
    # leader line from the box marker to the inset
    d.line([(bx, by), (ix + iw / 2, iy + iw / 2)], fill=(255, 255, 255, 140), width=1)
    panel.paste(inset, (int(ix), int(iy)))
    d.rectangle([ix - 1, iy - 1, ix + iw, iy + iw], outline=FRAME_COL, width=2)
    text_box(d, (ix + 4, iy + iw - 22), f"{Z}×", font(15))
    return panel, (ix, iy, iw)


def main():
    meta = json.loads((MEDIA / "n4a_gate_frames.json").read_text())
    box = next(t for t in meta["trials"] if t["has_box"])
    empty = next(t for t in meta["trials"] if not t["has_box"])

    left, _ = box_panel(box)
    right = Image.open(MEDIA / empty["file"]).convert("RGB").resize((PANEL_W, PANEL_H), Image.LANCZOS)
    dr = ImageDraw.Draw(right, "RGBA")
    f_big = font(26, bold=True)
    label = "no box / 沒有盒子"
    tw = dr.textlength(label, font=f_big)
    text_box(dr, ((PANEL_W - tw) / 2, PANEL_H - 80), label, f_big, pad=7)

    canvas = Image.new("RGB", (2 * PANEL_W, TITLE_H + PANEL_H + CAPTION_H), (255, 255, 255))
    canvas.paste(left, (0, TITLE_H))
    canvas.paste(right, (PANEL_W, TITLE_H))
    dc = ImageDraw.Draw(canvas)
    dc.line([(PANEL_W, 0), (PANEL_W, canvas.size[1])], fill=(255, 255, 255), width=4)

    f_title = font(21, bold=True)
    for i, t in enumerate(["Gate trial: box found / 關卡試驗：找到盒子",
                           "Gate trial: empty table / 關卡試驗：空桌"]):
        w = dc.textlength(t, font=f_title)
        dc.text((i * PANEL_W + (PANEL_W - w) / 2, 6), t, font=f_title, fill=(20, 20, 20))

    f_cap = font(18)
    y = TITLE_H + PANEL_H + 6
    x = 14
    dc.line([(x, y + 13), (x + 34, y + 13)], fill=EST_COL, width=4)
    dc.text((x + 42, y), "located / 定位結果", font=f_cap, fill=(20, 20, 20))
    x2 = x + 42 + dc.textlength("located / 定位結果", font=f_cap) + 26
    poly(dc, [(x2, y + 13), (x2 + 34, y + 13)], (200, 170, 0), 3, dashed=True, dash=7, gap=4)
    dc.text((x2 + 42, y), "true / 真實位置", font=f_cap, fill=(20, 20, 20))
    err = f"error / 誤差: {box['pos_err_mm']:.2f} mm, {box['yaw_err_deg']:.2f}°   (inset {INSET_ZOOM}× / 放大 {INSET_ZOOM} 倍)"
    dc.text((x, y + 26), err, font=f_cap, fill=(20, 20, 20))
    note = "Locator returned nothing / 定位器未回報任何盒子"
    dc.text((PANEL_W + 14, y + 13), note, font=f_cap, fill=(20, 20, 20))

    canvas.save(OUT, format="PNG")
    print(OUT, canvas.size)


if __name__ == "__main__":
    main()

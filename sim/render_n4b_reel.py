"""Render the N4b Reel: seven per-image cards plus an end card with the threshold chart.

Run from the repo root (vrc env):  python sim/render_n4b_reel.py [--stills DIR]
Inputs (only): posts/N4b/media/n4b_reel_cards.json (evaluator export, loop 2 run),
               posts/N4b/media/n4b_threshold_chart_vertical.png,
               the seven MVTec AD test images the JSON names, read from its dataset_root
               (never copied into the repo).
Output:        posts/N4b/media/n4b_reel.mp4 (1080x1920, 30 fps, H.264/yuv420p, +faststart, no audio)
Illustration only; not gate data. Every number on screen is copied from the JSON.

Timeline: 7 image cards x 2.0 s (JSON order), then a 3.0 s end card (chart). Hard cuts.
The end card is the chart's content (cropped to its non-white bounding box) scaled down, aspect kept,
into the safe band and centred horizontally on white. The chart already carries the dataset credit
in its own footer, so the end card adds nothing.
Defective cards whose JSON entry names a ground-truth mask get a thin outline of the mask contour
(mask SHA-256 checked against the JSON; mask resized to the displayed image with nearest neighbour)
and a caption line saying the outline is the dataset annotation, not the detector.
Layout keeps all content between y = 200 and y = 1670 (Instagram UI zones at top and bottom).
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "posts/N4b/media"
CARDS = MEDIA / "n4b_reel_cards.json"
CHART = MEDIA / "n4b_threshold_chart_vertical.png"
OUT = MEDIA / "n4b_reel.mp4"
FFMPEG = "/usr/bin/ffmpeg"

W, H = 1080, 1920
FPS = 30
CARD_S, END_S = 2.0, 3.0
SAFE_TOP, SAFE_BOTTOM = 200, H - 250          # content stays inside [200, 1670]
MARGIN = 90
IMG_SIDE = W - 2 * MARGIN                       # 900 px square

BG = (255, 255, 255)
TEXT = (25, 25, 25)                             # #191919
SECOND = (102, 102, 102)                        # #666666
RULE = (220, 220, 220)
OUTLINE = (0, 190, 255)                         # cyan-blue: neutral (not red/green), visible on grey and dark
OUTLINE_NOTE = "outline: dataset annotation, not the detector"

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def load_font(path, size):
    """Noto Sans CJK TC face from the collection."""
    for idx in range(10):
        try:
            f = ImageFont.truetype(path, size, index=idx)
        except OSError:
            break
        if "TC" in " ".join(f.getname()):
            return f
    raise RuntimeError(f"Noto Sans CJK TC not found in {path}")


def load_mask(dataset_root, card):
    """Ground-truth mask as bool array; fails if the file's SHA-256 differs from the JSON."""
    path = dataset_root / card["mask"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != card["mask_sha256"]:
        raise RuntimeError(f"mask SHA-256 mismatch for {card['mask']}: {digest} != {card['mask_sha256']}")
    return Image.open(path).convert("L")


def mask_outline(mask_img, size):
    """Boundary band (~2 px: one px each side of the contour) of the mask resized (nearest) to size."""
    m = np.asarray(mask_img.resize(size, Image.NEAREST)) > 127
    st = np.ones((3, 3), bool)
    pad = np.pad(m, 1, mode="edge")             # no contour along the image frame
    band = ndimage.binary_dilation(pad, st) & ~ndimage.binary_erosion(pad, st)
    return band[1:-1, 1:-1]


def image_card(card, credit, dataset_root, fonts):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    # 1. header: category
    y = SAFE_TOP + 10
    d.text((MARGIN, y), card["category"], font=fonts["header"], fill=SECOND, anchor="lt")

    # 2. image, square, aspect kept, fit to IMG_SIDE
    src = Image.open(dataset_root / card["file"]).convert("RGB")
    s = IMG_SIDE / max(src.size)
    src = src.resize((round(src.width * s), round(src.height * s)), Image.LANCZOS)
    img_top = y + 70
    box_x = MARGIN + (IMG_SIDE - src.width) // 2
    box_y = img_top + (IMG_SIDE - src.height) // 2
    if card.get("mask"):
        band = mask_outline(load_mask(dataset_root, card), src.size)
        arr = np.asarray(src).copy()
        arr[band] = OUTLINE
        src = Image.fromarray(arr)
    im.paste(src, (box_x, box_y))
    d.rectangle([MARGIN - 1, img_top - 1, MARGIN + IMG_SIDE, img_top + IMG_SIDE], outline=RULE, width=1)

    # 2b. outline note (defective cards with a mask only); same layout on every card
    if card.get("mask"):
        d.text((MARGIN, img_top + IMG_SIDE + 14), OUTLINE_NOTE, font=fonts["footer"], fill=SECOND, anchor="lt")

    # 3-5. truth, score, rule line
    y = img_top + IMG_SIDE + 80
    defect = card["defect_type"].replace("_", " ")
    truth = "good" if card["truth"] == "good" else f"defective: {defect}"
    d.text((MARGIN, y), truth, font=fonts["truth"], fill=TEXT, anchor="lt")
    y += 80
    d.text((MARGIN, y), f"score {card['score']:.2f}", font=fonts["body"], fill=TEXT, anchor="lt")
    y += 62
    d.text((MARGIN, y), card["card_text_rule_line"], font=fonts["body"], fill=SECOND, anchor="lt")

    # 6. verdict: neutral, same weight/colour on every card
    y += 70
    d.line([MARGIN, y, W - MARGIN, y], fill=RULE, width=2)
    y += 28
    d.text((MARGIN, y), card["verdict"], font=fonts["verdict"], fill=TEXT, anchor="lt")

    # 7. footer, just above the bottom safe zone
    d.text((MARGIN, SAFE_BOTTOM - 10), credit, font=fonts["footer"], fill=SECOND, anchor="lb")
    return im


def end_card():
    rgba = Image.open(CHART).convert("RGBA")
    chart = Image.new("RGBA", rgba.size, BG + (255,))
    chart.alpha_composite(rgba)
    chart = chart.convert("RGB")
    a = np.asarray(chart).astype(int)
    ys, xs = np.nonzero((a < 250).any(axis=2))
    pad = 8
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
           min(xs.max() + 1 + pad, chart.width), min(ys.max() + 1 + pad, chart.height))
    chart = chart.crop(box)
    s = min((SAFE_BOTTOM - SAFE_TOP) / chart.height, W / chart.width, 1.0)
    chart = chart.resize((round(chart.width * s), round(chart.height * s)), Image.LANCZOS)
    im = Image.new("RGB", (W, H), BG)
    top = SAFE_TOP + (SAFE_BOTTOM - SAFE_TOP - chart.height) // 2
    im.paste(chart, ((W - chart.width) // 2, top))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", type=Path, default=None, help="also write card_<n>.png here")
    args = ap.parse_args()

    spec = json.loads(CARDS.read_text())
    dataset_root = Path(spec["dataset_root"]).expanduser()
    credit = spec["credit"]
    fonts = {
        "header": load_font(FONT_BOLD, 44),
        "truth": load_font(FONT_BOLD, 56),
        "body": load_font(FONT_REG, 44),
        "verdict": load_font(FONT_BOLD, 64),
        "footer": load_font(FONT_REG, 30),
    }

    slides = [(image_card(c, credit, dataset_root, fonts), CARD_S) for c in spec["cards"]]
    slides.append((end_card(), END_S))

    if args.stills:
        args.stills.mkdir(parents=True, exist_ok=True)
        for n, (im, _) in enumerate(slides, 1):
            im.save(args.stills / f"card_{n}.png")

    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", "slow", "-crf", "18", "-movflags", "+faststart", str(OUT)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n_frames = 0
    for im, secs in slides:
        buf = np.asarray(im, np.uint8).tobytes()
        for _ in range(round(secs * FPS)):
            ff.stdin.write(buf)
            n_frames += 1
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    print(f"{OUT}: {n_frames} frames, {n_frames / FPS:.2f} s, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

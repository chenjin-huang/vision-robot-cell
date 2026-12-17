"""Render the N2 illustration: normal vs low-rotation-variety calibration pose sets.

Run from the repo root:  MUJOCO_GL=egl python sim/render_n2_image.py
Output: posts/N2/media/n2_pose_variety.png  (illustration only; not gate data)

Both panels use the same camera pose and board mount (same seed). Each panel shows one
camera frame as background and the board outline of all 15 poses of that set overlaid,
so the spread of board orientations is visible at a glance. The pose sets come from the
evaluator's scene generator (eval/N2/scene.py, imported read-only).
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import colorsys  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "N2"))
import scene as sc  # noqa: E402  (read-only use of the evaluator's generator)

SEED = 11                      # illustration seed (not the gate seed)
N_POSES = 15
PANEL_W = 600                  # each panel; the image is 2 * PANEL_W wide
LABEL_H = 56
LINE_W = 5                     # px at full render resolution (1280 x 960)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_INDEX_TC = 4              # "Noto Sans CJK TC" inside the collection (checked at runtime)
LABELS = ["Normal pose set / 一般姿態組合", "Low rotation variety / 旋轉多樣性不足"]
OUT = ROOT / "posts/N2/media/n2_pose_variety.png"


def load_font(size):
    for idx in (FONT_INDEX_TC, *range(10)):
        try:
            f = ImageFont.truetype(FONT, size, index=idx)
        except OSError:
            continue
        if "TC" in " ".join(f.getname()):
            return f
    return ImageFont.truetype(FONT, size)


def build_sets(scene):
    """Same camera + mount for both sets; retry with a new camera draw if a set can't be built."""
    rng = np.random.default_rng(SEED)
    for attempt in range(20):
        T_base_cam, fovy = sc.sample_camera(rng)
        T_gripper_board = sc.sample_mount(rng)
        K = sc.K_from_fovy(fovy)
        scene.set_camera(T_base_cam, fovy)
        scene.set_mount(T_gripper_board)
        try:
            spread = sc.select_poses(scene, np.random.default_rng([SEED, attempt, 1]), K, T_base_cam,
                                     N_POSES, "spread", 0, max_samples=60_000)
            low = sc.select_poses(scene, np.random.default_rng([SEED, attempt, 2]), K, T_base_cam,
                                  N_POSES, "low_variety", 0, max_samples=60_000)
            return K, T_base_cam, spread, low
        except RuntimeError:
            continue
    raise RuntimeError("could not build both pose sets")


def panel(scene, K, T_base_cam, qs, label, font):
    # Background: the pose whose board centre is nearest the image centre.
    outline = sc.board_outline_obj(sc.BOARD_MARGIN_M)
    polys = []
    for q in qs:
        T = scene.T_base_board(q)
        pts = (T[:3, :3] @ outline.T).T + T[:3, 3]
        uv, _ = sc.project(K, T_base_cam, pts)
        polys.append(uv)
    centre = np.array([sc.WIDTH / 2, sc.HEIGHT / 2])
    bg = int(np.argmin([np.linalg.norm(p.mean(0) - centre) for p in polys]))
    img = Image.fromarray(scene.render(qs[bg])).convert("RGB")
    img = Image.blend(img, Image.new("RGB", img.size, (255, 255, 255)), 0.25)  # lighten for contrast
    draw = ImageDraw.Draw(img)
    for i, uv in enumerate(polys):
        r, g, b = colorsys.hsv_to_rgb(i / len(polys), 0.9, 0.85)
        col = (int(r * 255), int(g * 255), int(b * 255))
        pts = [tuple(p) for p in uv] + [tuple(uv[0])]
        draw.line(pts, fill=col, width=LINE_W, joint="curve")
        draw.ellipse([uv[0, 0] - 7, uv[0, 1] - 7, uv[0, 0] + 7, uv[0, 1] + 7], fill=col)  # board origin
    h = round(sc.HEIGHT * PANEL_W / sc.WIDTH)
    img = img.resize((PANEL_W, h), Image.LANCZOS)
    out = Image.new("RGB", (PANEL_W, h + LABEL_H), (255, 255, 255))
    out.paste(img, (0, LABEL_H))
    d = ImageDraw.Draw(out)
    w = d.textlength(label, font=font)
    d.text(((PANEL_W - w) / 2, 10), label, fill=(20, 20, 20), font=font)
    return out


def main():
    scene = sc.Scene()
    K, T_base_cam, spread, low = build_sets(scene)
    Rs = lambda qs: [scene.fk(q)[:3, :3] for q in qs]  # noqa: E731
    for name, qs in (("spread", spread), ("low_variety", low)):
        R = Rs(qs)
        pair = [sc.rot_angle_deg(R[i], R[j]) for i in range(len(R)) for j in range(i + 1, len(R))]
        print(f"{name}: {len(qs)} poses, pairwise rotation {min(pair):.1f}-{max(pair):.1f} deg")
    font = load_font(26)
    print("font:", " ".join(font.getname()))
    a = panel(scene, K, T_base_cam, spread, LABELS[0], font)
    b = panel(scene, K, T_base_cam, low, LABELS[1], font)
    scene.close()
    gap = 8
    img = Image.new("RGB", (a.width + gap + b.width, a.height), (255, 255, 255))
    img.paste(a, (0, 0))
    img.paste(b, (a.width + gap, 0))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print(f"{OUT}: {img.width}x{img.height}, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

"""Render the N2 Reels video: the SO-101 moving through both 15-pose calibration sets.

Run from the repo root:  MUJOCO_GL=egl python sim/render_n2_video.py
Output: posts/N2/media/n2_pose_variety.mp4  (illustration only; not gate data)

Vertical 1080x1920, 30 fps, H.264/yuv420p. Top half: normal ("spread") pose set; bottom
half: low-rotation-variety set. Both halves play in sync and use the same seed-11
calibration camera, so the board on the gripper is in view at every pose. The pose sets
come from sim/render_n2_image.py (same seed, same generator), so they match the PNG.
Joints are interpolated with a smoothstep ease between poses, with a short pause at each.
When the arm reaches a pose, that pose's board outline (and corner dot) is drawn in the
same colour as in the PNG and stays, so the last frame of each half matches the PNG.
Each half is cropped (4:3) to the union of all outlines and the arm's extent. Some outlines of
the normal set reach past the calibration image edge, so the render uses the same camera pose
with a slightly wider field of view, just enough that everything fits with a margin.
If an interpolated frame would collide (self or floor), the move goes through a raised
via pose instead.
"""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import colorsys  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_n2_image as ri  # noqa: E402  (build_sets, load_font; also puts eval/N2 on sys.path)

sc = ri.sc
ROOT = ri.ROOT
OUT = ROOT / "posts/N2/media/n2_pose_variety.mp4"

W, H = 1080, 1920
HALF_H = H // 2                       # 960
VID_H = round(sc.HEIGHT * W / sc.WIDTH)  # 810 (4:3 render scaled to 1080 wide)
LABEL_H = HALF_H - VID_H              # 150
FPS = 30
HOLD_START, PAUSE, MOVE, HOLD_END = 12, 8, 18, 60  # frames
LABELS = [l.split(" / ") for l in ri.LABELS]  # same as the PNG, English over 繁中
CROP_MARGIN = 40                      # px at full render resolution
LIFT = np.array([0.0, -0.5, 0.5, 0.0, 0.0])  # raises the arm (shoulder back, elbow folded)


def ease(s):
    return s * s * (3 - 2 * s)


def move(scene, a, b, n):
    """n interpolated joint vectors from a (excluded) to b (included); via a raised pose if needed."""
    seg = lambda p, q, k: [p + (q - p) * ease((i + 1) / k) for i in range(k)]  # noqa: E731
    path = seg(a, b, n)
    if all(scene.collision_free(q) for q in path):
        return path, False, False
    via = np.clip((a + b) / 2 + LIFT, scene.lo, scene.hi)
    path = seg(a, via, n // 2) + seg(via, b, n - n // 2)
    ok = all(scene.collision_free(q) for q in path)
    return path, True, not ok


def order_nn(scene, qs):
    """Greedy nearest-neighbour order in joint space (same set, shorter moves)."""
    left = list(range(len(qs)))
    order = [left.pop(0)]
    while left:
        j = min(left, key=lambda k: np.linalg.norm(qs[k] - qs[order[-1]]))
        left.remove(j)
        order.append(j)
    return order


def trajectory(scene, qs):
    """Joint vector per frame, and (frame where the arm reaches it, original pose index) per pose."""
    order = order_nn(scene, [np.asarray(q, float) for q in qs])
    qs = [np.asarray(qs[i], float) for i in order]
    frames = [qs[0]] * HOLD_START
    reached = [(0, order[0])]
    vias = bad = 0
    for j, (a, b) in enumerate(zip(qs[:-1], qs[1:])):
        if j > 0:
            reached.append((len(frames), order[j]))
        frames += [a] * PAUSE
        path, used_via, still_bad = move(scene, a, b, MOVE)
        vias += used_via
        bad += still_bad
        frames += path
    reached.append((len(frames), order[-1]))
    frames += [qs[-1]] * HOLD_END
    return frames, reached, vias, bad


def outlines(scene, K, T_base_cam, qs):
    """Projected board outline (pixels) and PNG colour per pose, in build_sets order."""
    outline = sc.board_outline_obj(sc.BOARD_MARGIN_M)
    res = []
    for i, q in enumerate(qs):
        T = scene.T_base_board(q)
        uv, _ = sc.project(K, T_base_cam, (T[:3, :3] @ outline.T).T + T[:3, 3])
        r, g, b = colorsys.hsv_to_rgb(i / len(qs), 0.9, 0.85)
        res.append((uv, (int(r * 255), int(g * 255), int(b * 255))))
    return res


def arm_extent(scene, K, T_base_cam, frames):
    """Projected positions of all robot/board geoms (not the floor) over the whole trajectory."""
    m, d = scene.model, scene.data
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]
    pts = []
    for q in frames[::3]:
        scene._set_q(q)
        mujoco.mj_kinematics(m, d)
        pw = d.geom_xpos[geoms]
        pb = (scene.T_base_world[:3, :3] @ pw.T).T + scene.T_base_world[:3, 3]
        pts.append(sc.project(K, T_base_cam, pb)[0])
    return np.vstack(pts)


def crop_box(pts):
    """4:3 box (x0, y0, w, h) around pts plus a margin, kept inside the render."""
    lo, hi = pts.min(0) - CROP_MARGIN, pts.max(0) + CROP_MARGIN
    w, h = hi - lo
    w, h = max(w, h * 4 / 3), max(h, w * 3 / 4)
    w, h = min(w, sc.WIDTH), min(h, sc.HEIGHT)
    c = (lo + hi) / 2
    x0 = float(np.clip(c[0] - w / 2, 0, sc.WIDTH - w))
    y0 = float(np.clip(c[1] - h / 2, 0, sc.HEIGHT - h))
    return x0, y0, w, h


def label_strip(lines, font_en, font_zh):
    img = Image.new("RGB", (W, LABEL_H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for (text, font, y) in ((lines[0], font_en, 18), (lines[1], font_zh, 78)):
        w = d.textlength(text, font=font)
        d.text(((W - w) / 2, y), text, fill=(20, 20, 20), font=font)
    return np.asarray(img)


def main():
    scene = sc.Scene()
    K, T_base_cam, spread, low = ri.build_sets(scene)
    font_en, font_zh = ri.load_font(44), ri.load_font(46)
    print("font:", " ".join(font_en.getname()))
    # same camera pose, field of view widened just enough that every outline and the arm fit
    f, c = K[0, 0], K[:2, 2]
    need = []
    for qs in (spread, low):
        fr = trajectory(scene, qs)[0]
        need.append(np.vstack([arm_extent(scene, K, T_base_cam, fr)] + [uv for uv, _ in outlines(scene, K, T_base_cam, qs)]))
    off = np.abs(np.vstack(need) - c) + CROP_MARGIN
    s = min(1.0, float(np.min(c / off.max(0))))
    fovy = float(np.degrees(2 * np.arctan(sc.HEIGHT / 2 / (f * s))))
    scene.set_camera(T_base_cam, fovy)
    K = sc.K_from_fovy(fovy)
    print(f"render fovy {fovy:.1f} deg (calibration camera scaled by {s:.3f})")
    trajs, reach, outl, boxes = [], [], [], []
    for name, qs in (("spread", spread), ("low_variety", low)):
        fr, reached, vias, bad = trajectory(scene, qs)
        print(f"{name}: {len(qs)} poses, {len(fr)} frames, via moves {vias}, still colliding {bad}")
        ol = outlines(scene, K, T_base_cam, qs)
        pts = np.vstack([arm_extent(scene, K, T_base_cam, fr)] + [uv for uv, _ in ol])
        trajs.append(fr)
        reach.append(reached)
        outl.append(ol)
        boxes.append(crop_box(pts))
    # one shared crop if it is not much larger than either own crop, else one per half
    shared = crop_box(np.array([[b[0], b[1]] for b in boxes] + [[b[0] + b[2], b[1] + b[3]] for b in boxes])
                      + np.array([[CROP_MARGIN, CROP_MARGIN]] * 2 + [[-CROP_MARGIN, -CROP_MARGIN]] * 2))
    if shared[2] <= 1.15 * min(b[2] for b in boxes):
        boxes = [shared, shared]
    for name, b in zip(("top", "bottom"), boxes):
        print(f"crop {name}: x {b[0]:.0f}-{b[0] + b[2]:.0f}, y {b[1]:.0f}-{b[1] + b[3]:.0f} of {sc.WIDTH}x{sc.HEIGHT}")
    n = max(len(t) for t in trajs)
    trajs = [t + [t[-1]] * (n - len(t)) for t in trajs]
    strips = [label_strip(LABELS[i], font_en, font_zh) for i in range(2)]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", "slow", "-crf", "20", "-movflags", "+faststart", str(OUT)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    sep = np.full((4, W, 3), 255, np.uint8)
    for k in range(n):
        frame = np.empty((H, W, 3), np.uint8)
        for half in range(2):
            img = Image.fromarray(scene.render(trajs[half][k])).convert("RGB")
            draw = ImageDraw.Draw(img)
            for f0, i in reach[half]:
                if k >= f0:
                    uv, col = outl[half][i]
                    draw.line([tuple(p) for p in uv] + [tuple(uv[0])], fill=col, width=ri.LINE_W, joint="curve")
                    draw.ellipse([uv[0, 0] - 7, uv[0, 1] - 7, uv[0, 0] + 7, uv[0, 1] + 7], fill=col)
            x0, y0c, bw, bh = boxes[half]
            img = img.resize((W, VID_H), Image.LANCZOS, box=(x0, y0c, x0 + bw, y0c + bh))
            y0 = half * HALF_H
            frame[y0:y0 + LABEL_H] = strips[half]
            frame[y0 + LABEL_H:y0 + HALF_H] = np.asarray(img)
        frame[HALF_H - 2:HALF_H + 2] = sep
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    scene.close()
    print(f"{OUT}: {n} frames, {n / FPS:.1f} s, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

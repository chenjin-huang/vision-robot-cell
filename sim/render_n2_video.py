"""Render the N2 Reels video: the SO-101 moving through both 15-pose calibration sets.

Run from the repo root:  MUJOCO_GL=egl python sim/render_n2_video.py
Output: posts/N2/media/n2_pose_variety.mp4  (illustration only; not gate data)

Vertical 1080x1920, 30 fps, H.264/yuv420p. Top half: normal ("spread") pose set; bottom
half: low-rotation-variety set. Both halves play in sync and use the same seed-11
calibration camera, so the board on the gripper is in view at every pose. The pose sets
come from sim/render_n2_image.py (same seed, same generator), so they match the PNG.
Joints are interpolated with a smoothstep ease between poses, with a short pause at each.
If an interpolated frame would collide (self or floor), the move goes through a raised
via pose instead.
"""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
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
HOLD_START, PAUSE, MOVE, HOLD_END = 12, 8, 18, 15  # frames
LABELS = [("Many angles: calibration works", "角度多樣：可校正"),
          ("Nearly parallel: too little rotation", "幾乎平行：旋轉不足")]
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
    return [qs[i] for i in order]


def trajectory(scene, qs):
    qs = order_nn(scene, [np.asarray(q, float) for q in qs])
    frames = [qs[0]] * HOLD_START
    vias = bad = 0
    for a, b in zip(qs[:-1], qs[1:]):
        frames += [a] * PAUSE
        path, used_via, still_bad = move(scene, a, b, MOVE)
        vias += used_via
        bad += still_bad
        frames += path
    frames += [qs[-1]] * HOLD_END
    return frames, vias, bad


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
    trajs = []
    for name, qs in (("spread", spread), ("low_variety", low)):
        fr, vias, bad = trajectory(scene, qs)
        print(f"{name}: {len(qs)} poses, {len(fr)} frames, via moves {vias}, still colliding {bad}")
        trajs.append(fr)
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
            img = Image.fromarray(scene.render(trajs[half][k])).resize((W, VID_H), Image.LANCZOS)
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

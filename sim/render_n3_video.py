"""Render the N3 Reels clip: one miss trial, blind reference script vs our policy.

Run from the repo root:  MUJOCO_GL=egl python sim/render_n3_video.py
Input:  posts/N3/media/n3_miss_trial_traj.json  (exported by the evaluator from the gate's miss trial)
Output: posts/N3/media/n3_miss_trial.mp4        (illustration only; not gate data)

Kinematic replay, no physics stepping: for each output frame the recorded joint angles and box pose
are interpolated (linear; box quaternion nlerp) between the 60 Hz samples, written into a visual
scene built with mujoco.MjSpec on the vendored SO-101 model (table, box, target-zone disc, floor at
-0.75 m, as in the JSON's `scene.visual`), then mj_forward + render.

Vertical 1080x1920, 30 fps, H.264/yuv420p. Top half: blind reference script; bottom half: our policy.
Same fixed camera for both, played in sync. Sim time is slowed uniformly (SLOW = 1.5x longer), with
a short static intro and a ~2 s hold of the final frame. Each half shows its live status from the
samples ("running" -> "done" / "failed", with 繁中 underneath).
"""

import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "posts/N3/media/n3_miss_trial_traj.json"
OUT = ROOT / "posts/N3/media/n3_miss_trial.mp4"
MODEL = ROOT / "sim/models/so101/scene.xml"

W, H = 1080, 1920
HALF_H = H // 2              # 960
LABEL_H = 150
VID_H = HALF_H - LABEL_H     # 810 (4:3 at 1080 wide)
FPS = 30
SLOW = 1.5                   # playback 1.5x longer than sim time (0.67x speed), uniform
INTRO_S, HOLD_S = 0.5, 2.0

# fixed camera, low and close, looking back towards the robot (-x) from slightly on the +y side of
# the miss grasp. The estimate is offset from the box along y, so the closed jaws and the box sit
# side by side across the image; because the camera is on the jaws' side, the nearer box projects
# away from the jaw tip instead of over it, and the table shows between them. The target disc (and
# the reference's empty gripper over it) is in view on the left.
CAM = dict(lookat=[0.16, 0.045, 0.055], distance=0.30, azimuth=198.0, elevation=-24.0)
# status badge in the bottom-right corner, slow-motion tag in the bottom-left corner of each render:
# the strip below the jaw tips and the target disc is clear of arm, box and target in every frame
# (checked with segmentation renders); the top corners are crossed by the arm.
BADGE_W, BADGE_H, BADGE_MARGIN = 400, 150, 12

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
LABELS = [("Blind script", "盲目腳本"), ("Our policy", "我們的策略")]
STATUS = {  # text, 繁中, background, text colour
    "running": ("running", "執行中", (60, 60, 60, 170), (235, 235, 235)),
    "done": ("done", "完成", (30, 150, 60, 245), (255, 255, 255)),
    "failed": ("failed", "失敗", (200, 40, 40, 245), (255, 255, 255)),
}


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


def build_model(sc):
    v = sc["visual"]
    spec = mujoco.MjSpec.from_file(str(MODEL))
    for g in spec.worldbody.geoms:
        if g.name == "floor":
            g.pos = [0, 0, v["floor"]["z_m"]]
    t = v["table"]
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=t["half_size_m"],
                            pos=t["centre_m"], rgba=t["rgba"], contype=0, conaffinity=0)
    z = v["target_zone"]
    spec.worldbody.add_geom(name="target_zone", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            size=[z["radius_m"], z["half_height_m"], 0], pos=z["centre_m"],
                            rgba=z["rgba"], contype=0, conaffinity=0)
    b = spec.worldbody.add_body(name="box", mocap=True, pos=sc["box_initial_pos_m"],
                                quat=sc["box_initial_quat_wxyz"])
    b.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX,
               size=list(np.asarray(sc["box_size_xyz_m"]) / 2), rgba=v["box_rgba"],
               contype=0, conaffinity=0)
    spec.visual.global_.offwidth = W
    spec.visual.global_.offheight = VID_H
    return spec.compile()


def sample(run, ts):
    """Joint angles and box pose at sim time ts (linear between samples, nlerp for the quaternion)."""
    t = np.asarray(run["t"])
    i = int(np.clip(np.searchsorted(t, ts, side="right") - 1, 0, len(t) - 2))
    a = float(np.clip((ts - t[i]) / (t[i + 1] - t[i]), 0, 1))
    lerp = lambda key: (1 - a) * np.asarray(run[key][i]) + a * np.asarray(run[key][i + 1])  # noqa: E731
    q0, q1 = np.asarray(run["box_quat_wxyz"][i]), np.asarray(run["box_quat_wxyz"][i + 1])
    if q0 @ q1 < 0:
        q1 = -q1
    quat = (1 - a) * q0 + a * q1
    status = "running"
    for c in run["status_changes"]:
        if c["t"] <= ts + 1e-9:
            status = c["status"]
    return lerp("qpos"), lerp("box_pos"), quat / np.linalg.norm(quat), status


def label_strip(lines, f_en, f_zh):
    img = Image.new("RGB", (W, LABEL_H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for text, font, y in ((lines[0], f_en, 14), (lines[1], f_zh, 76)):
        d.text(((W - d.textlength(text, font=font)) / 2, y), text, fill=(20, 20, 20), font=font)
    return np.asarray(img)


def overlay(img, status, fonts):
    """Status badge (bottom right) and the small slow-motion tag (bottom left)."""
    f_st, f_st_zh, f_st_b, f_st_zh_b, f_tag = fonts
    en, zh, bg, fg = STATUS[status]
    final = status != "running"
    fe, fz = (f_st_b, f_st_zh_b) if final else (f_st, f_st_zh)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bw, bh = BADGE_W, BADGE_H
    x0, y0 = W - bw - BADGE_MARGIN, VID_H - bh - BADGE_MARGIN
    cx = x0 + bw / 2
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=28, fill=bg,
                        outline=(255, 255, 255, 255) if final else None, width=5 if final else 0)
    d.text((cx, y0 + 48), en, font=fe, fill=fg, anchor="mm")
    d.text((cx, y0 + 110), zh, font=fz, fill=fg, anchor="mm")
    tag = "Slow motion / 慢動作"
    tw = d.textlength(tag, font=f_tag)
    ty = VID_H - BADGE_MARGIN - 24
    d.rounded_rectangle([BADGE_MARGIN, ty - 24, BADGE_MARGIN + tw + 28, ty + 24], radius=12,
                        fill=(0, 0, 0, 110))
    d.text((BADGE_MARGIN + 14, ty), tag, font=f_tag, fill=(240, 240, 240, 230), anchor="lm")
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def main():
    data = json.loads(TRAJ.read_text())
    sc = data["scene"]
    runs = [data["reference"], data["policy"]]
    model = build_model(sc)
    d = mujoco.MjData(model)
    jadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]
            for j in sc["joint_order"]]
    mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box")]
    renderer = mujoco.Renderer(model, VID_H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CAM["lookat"]
    cam.distance, cam.azimuth, cam.elevation = CAM["distance"], CAM["azimuth"], CAM["elevation"]

    f_en, f_zh = load_font(FONT_REG, 50), load_font(FONT_REG, 50)
    fonts = (load_font(FONT_REG, 62), load_font(FONT_REG, 50), load_font(FONT_BOLD, 66),
             load_font(FONT_BOLD, 54), load_font(FONT_REG, 28))
    print("font:", " ".join(f_en.getname()))
    strips = [label_strip(LABELS[i], f_en, f_zh) for i in range(2)]

    t_end = min(r["t"][-1] for r in runs)
    n_intro, n_hold = round(INTRO_S * FPS), round(HOLD_S * FPS)
    n_play = int(np.floor(t_end * SLOW * FPS)) + 1
    times = [0.0] * n_intro + [k / (SLOW * FPS) for k in range(n_play)]
    times[-1] = min(times[-1], t_end)
    times += [times[-1]] * n_hold

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", "slow", "-crf", "20", "-movflags", "+faststart", str(OUT)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    sep = np.full((4, W, 3), 255, np.uint8)
    for ts in times:
        frame = np.empty((H, W, 3), np.uint8)
        for half, run in enumerate(runs):
            q, bpos, bquat, status = sample(run, ts)
            d.qpos[jadr] = q
            d.mocap_pos[mocap] = bpos
            d.mocap_quat[mocap] = bquat
            mujoco.mj_forward(model, d)
            renderer.update_scene(d, camera=cam)
            img = overlay(Image.fromarray(renderer.render()), status, fonts)
            y0 = half * HALF_H
            frame[y0:y0 + LABEL_H] = strips[half]
            frame[y0 + LABEL_H:y0 + HALF_H] = np.asarray(img)
        frame[HALF_H - 2:HALF_H + 2] = sep
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    renderer.close()
    n = len(times)
    print(f"{OUT}: {n} frames, {n / FPS:.2f} s, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

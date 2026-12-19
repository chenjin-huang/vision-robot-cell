"""Render the N4a Reels clip: one gate box trial (main#42) and one empty-table trial (empty#40).

Run from the repo root:  MUJOCO_GL=egl python sim/render_n4a_video.py
Inputs (only): posts/N4a/media/n4a_clip_traj.json (evaluator export, regenerated from the gate seed),
               posts/N4a/media/n4a_gate_box_trial.png, n4a_gate_empty_trial.png, n4a_gate_frames.json
Outputs:       posts/N4a/media/n4a_clip.mp4       (vertical 1080x1920, 30 fps, H.264/yuv420p)
               posts/N4a/media/n4a_clip_wide.gif  (blog GIF, same recipe as N3's wide GIF)
Illustration only; not gate data. Every number on screen comes from `numbers_for_screen`
(copied from trials.csv by the evaluator).

Layout, as in N3: two 1080x960 halves, each a 150 px label band plus a 1080x810 (4:3) video area.
  Part 1 (main#42, 10 s): top = the camera's own gate image; the located outline (magenta) appears,
    then the true outline (dashed yellow, thinner, on top), then "found: <pos_err_mm> mm off".
    A 4x nearest-neighbour inset shows the box, since it is ~30 px wide at this scale.
    Bottom = kinematic replay of the exported 60 Hz trajectory in a fixed sim camera (qpos and box
    pose set per frame, then mj_forward; no physics), played at real time (1.0x, no speed label),
    status "running" -> "done" at the exported change time.
  Part 2 (empty#40, 2.4 s: labels at 0.4 s, then the ~2 s final hold): top = empty-table gate image, "no box";
    bottom = the empty#40 sim scene with the arm parked at arm_q_rad, not moving.

Both outlines are projected with T_base_cam_true (the camera that made the image).

Wide GIF (ffmpeg, run at the end of main()):
  ffmpeg -i n4a_clip.mp4 -filter_complex \
    "[0:v]crop=1080:960:0:0[t];[0:v]crop=1080:960:0:960[b];[t][b]hstack=inputs=2,fps=12,
     scale=1208:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" n4a_clip_wide.gif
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
MEDIA = ROOT / "posts/N4a/media"
TRAJ = MEDIA / "n4a_clip_traj.json"
OUT = MEDIA / "n4a_clip.mp4"
GIF = MEDIA / "n4a_clip_wide.gif"
MODEL = ROOT / "sim/models/so101/scene.xml"
FFMPEG = "/usr/bin/ffmpeg"

W, H = 1080, 1920
HALF_H = H // 2              # 960
LABEL_H = 150
VID_H = HALF_H - LABEL_H     # 810 (4:3 at 1080 wide)
FPS = 30
SPEED = 1.0                  # real time; a label would be shown if this were changed

# Part 1 timeline (video seconds)
P1_INTRO = 0.5               # static first sample before the replay starts
P1_SIM_END = 9.0             # replay sim time 0 .. 9.0 s (done at 7.6 s, then 1.4 s settled)
P1_TAIL = 0.5                # hold of the last replayed frame before Part 2
T_EST, T_TRUE, T_LABEL = 0.6, 1.8, 3.0   # top-half overlays appear (video seconds)
# Part 2
P2_LABEL = 0.4               # "no box" label appears after this
P2_LEN = 2.4                 # labels appear at 0.4 s, then the final ~2 s hold

# Fixed sim camera (whole clip, both parts): from the front-left of the robot (+x, -y side), so the
# jaws close on the box side-on rather than in front of it, with the place disc in view.
CAM1 = dict(lookat=[0.17, 0.0, 0.06], distance=0.58, azimuth=130.0, elevation=-30.0)
CAM2 = CAM1

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
EST_COL = (230, 0, 160)       # magenta, solid: located
TRUE_COL = (255, 225, 0)      # yellow, dashed: true
INSET_ZOOM, INSET_CROP = 5, 60

BANDS = {
    "top": ("Camera image from the gate", "關卡中的相機影像"),
    "bottom1": ("Arm picks and places, using the located pose", "手臂依定位結果夾取與放置"),
    "bottom2": ("Arm, empty table", "手臂，空桌"),
}
STATUS = {  # text, 繁中, background, text colour  (as in N3)
    "running": ("running", "執行中", (60, 60, 60, 170), (235, 235, 235)),
    "done": ("done", "完成", (30, 150, 60, 245), (255, 255, 255)),
    "nobox": ("no box: arm doesn't move", "沒有盒子：手臂不動", (40, 90, 160, 245), (255, 255, 255)),
}
BADGE_H, BADGE_MARGIN = 150, 12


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


# ---------------------------------------------------------------- sim scene
def build_model(table, lighting, box=None, zone=None, floor_z=-0.75):
    spec = mujoco.MjSpec.from_file(str(MODEL))
    for g in spec.worldbody.geoms:
        if g.name == "floor":
            g.pos = [0, 0, floor_z]
    light = spec.worldbody.lights[0]
    light.dir = lighting["dir"]
    light.diffuse = [lighting["key"]] * 3
    light.specular = [0.2] * 3
    spec.visual.headlight.diffuse = [lighting["fill"]] * 3
    spec.visual.headlight.ambient = [lighting["ambient"]] * 3
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=table["half_size_m"],
                            pos=table["centre_m"], rgba=table["rgba"], contype=0, conaffinity=0)
    if zone is not None:
        spec.worldbody.add_geom(name="target_zone", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                size=[zone["radius_m"], zone["half_height_m"], 0],
                                pos=zone["centre_m"], rgba=zone["rgba"], contype=0, conaffinity=0)
    if box is not None:
        mat = spec.add_material(name="boxmat", rgba=list(box["rgb"]) + [1.0],
                                specular=lighting["box_specular"],
                                shininess=lighting["box_shininess"], reflectance=0.0)
        b = spec.worldbody.add_body(name="box", mocap=True, pos=box["pos"], quat=box["quat"])
        b.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(np.asarray(box["size"]) / 2),
                   material=mat.name, contype=0, conaffinity=0)
    spec.visual.global_.offwidth = W
    spec.visual.global_.offheight = VID_H
    return spec.compile()


def make_cam(c):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = c["lookat"]
    cam.distance, cam.azimuth, cam.elevation = c["distance"], c["azimuth"], c["elevation"]
    return cam


def sample(tr, ts):
    """Joint angles and box pose at sim time ts (linear between samples, nlerp for the quaternion)."""
    t = np.asarray(tr["t"])
    i = int(np.clip(np.searchsorted(t, ts, side="right") - 1, 0, len(t) - 2))
    a = float(np.clip((ts - t[i]) / (t[i + 1] - t[i]), 0, 1))
    lerp = lambda key: (1 - a) * np.asarray(tr[key][i]) + a * np.asarray(tr[key][i + 1])  # noqa: E731
    q0, q1 = np.asarray(tr["box_quat_wxyz"][i]), np.asarray(tr["box_quat_wxyz"][i + 1])
    if q0 @ q1 < 0:
        q1 = -q1
    quat = (1 - a) * q0 + a * q1
    status = "running"
    for c in tr["status_changes"]:
        if c["t"] <= ts + 1e-9:
            status = c["status"]
    return lerp("qpos"), lerp("box_pos"), quat / np.linalg.norm(quat), status


# ---------------------------------------------------------------- 2D overlays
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


def two_line_badge(d, x0, y0, w, h, en, zh, f_en, f_zh, bg, fg, outline=False):
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=24, fill=bg,
                        outline=(255, 255, 255, 255) if outline else None, width=5 if outline else 0)
    cx = x0 + w / 2
    d.text((cx, y0 + h * 0.32), en, font=f_en, fill=fg, anchor="mm")
    d.text((cx, y0 + h * 0.73), zh, font=f_zh, fill=fg, anchor="mm")


class TopBox:
    """Part 1 top half: the gate box image with outlines, inset and the 'found' label."""

    def __init__(self, trial, err_mm, fonts):
        img = Image.open(MEDIA / trial["file"]).convert("RGB")
        self.full = img
        fw, fh = img.size
        self.s = W / fw
        K, Tc = np.array(trial["K"]), np.array(trial["T_base_cam_true"])
        size = trial["object_size_m"]
        self.uv_t = top_face_px(K, Tc, np.array(trial["T_base_object_true"]), size)
        self.uv_e = top_face_px(K, Tc, np.array(trial["T_base_object_est"]), size)
        self.base = img.resize((W, VID_H), Image.LANCZOS)
        self.c = np.vstack([self.uv_t, self.uv_e]).mean(axis=0)
        x0, y0 = (int(round(v - INSET_CROP / 2)) for v in self.c)
        self.off = np.array([x0, y0], float)
        crop = img.crop((x0, y0, x0 + INSET_CROP, y0 + INSET_CROP))
        self.inset = crop.resize((INSET_CROP * INSET_ZOOM,) * 2, Image.NEAREST)
        self.err = err_mm
        self.fonts = fonts
        # inset corner farthest from the box; label in the opposite horizontal half, at the bottom
        bx, by = self.c * self.s
        iw, m = self.inset.size[0], 14
        cands = [(m, m), (W - iw - m, m), (m, VID_H - iw - m), (W - iw - m, VID_H - iw - m)]
        self.ipos = max(cands, key=lambda p: (p[0] + iw / 2 - bx) ** 2 + (p[1] + iw / 2 - by) ** 2)

    def render(self, tv):
        show_e, show_t, show_l = tv >= T_EST, tv >= T_TRUE, tv >= T_LABEL
        panel = self.base.copy()
        d = ImageDraw.Draw(panel, "RGBA")
        inset = self.inset.copy()
        di = ImageDraw.Draw(inset)
        Z = INSET_ZOOM
        if show_e:
            poly(d, self.uv_e * self.s, EST_COL, 3)
            poly(di, (self.uv_e - self.off + 0.5) * Z, EST_COL, 7)
        if show_t:
            poly(d, self.uv_t * self.s, TRUE_COL, 1, dashed=True, dash=4, gap=3)
            poly(di, (self.uv_t - self.off + 0.5) * Z, TRUE_COL, 3, dashed=True, dash=10, gap=7)
        bx, by = self.c * self.s
        hs = INSET_CROP * self.s / 2
        ix, iy = self.ipos
        iw = inset.size[0]
        d.rectangle([bx - hs, by - hs, bx + hs, by + hs], outline=(255, 255, 255), width=2)
        d.line([(bx, by), (ix + iw / 2, iy + iw / 2)], fill=(255, 255, 255, 140), width=2)
        panel.paste(inset, (int(ix), int(iy)))
        d.rectangle([ix - 2, iy - 2, ix + iw + 1, iy + iw + 1], outline=(255, 255, 255), width=3)
        f_tag, f_key, f_lab_en, f_lab_zh = self.fonts
        d.text((ix + 10, iy + iw - 10), f"{Z}× / 放大 {Z} 倍", font=f_tag, fill=(255, 255, 255),
               anchor="ls", stroke_width=2, stroke_fill=(0, 0, 0))
        # legend under the inset once both outlines are shown
        if show_e:
            ly = iy + iw + 26 if iy < VID_H / 2 else iy - 70
            items = [(EST_COL, False, "located / 定位結果")]
            if show_t:
                items.append((TRUE_COL, True, "true / 真實位置"))
            for k, (col, dashed, txt) in enumerate(items):
                yy = ly + k * 38
                lw = 74 + d.textlength(txt, font=f_key)
                lx = ix + iw + 1 - lw if ix > W / 2 else ix - 2
                d.rounded_rectangle([lx, yy - 18, lx + lw, yy + 18], radius=8, fill=(0, 0, 0, 150))
                poly(d, [(lx + 12, yy), (lx + 52, yy)], col, 4, dashed=dashed, dash=8, gap=5)
                d.text((lx + 62, yy), txt, font=f_key, fill=(255, 255, 255), anchor="lm")
        # where the photo came from (top-left corner: clear of box, inset and badge)
        cap_en, cap_zh = "photo taken with the arm parked", "拍照時手臂停放"
        cap = f"{cap_en} / {cap_zh}"
        cw = d.textlength(cap, font=f_key)
        d.rounded_rectangle([14, 14, 14 + cw + 24, 14 + 42], radius=10, fill=(0, 0, 0, 150))
        d.text((26, 35), cap, font=f_key, fill=(255, 255, 255), anchor="lm")
        if show_l:
            w, h = 520, 140
            x0 = 24 if ix > W / 2 else W - w - 24   # bottom corner on the inset's other side
            y0 = VID_H - h - 24
            two_line_badge(d, x0, y0, w, h, f"found: {self.err} mm off", f"找到：偏差 {self.err} 毫米",
                           f_lab_en, f_lab_zh, (30, 150, 60, 235), (255, 255, 255), outline=True)
        return panel


def label_strip(lines, f_en, f_zh):
    img = Image.new("RGB", (W, LABEL_H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for text, font, y in ((lines[0], f_en, 14), (lines[1], f_zh, 76)):
        d.text(((W - d.textlength(text, font=font)) / 2, y), text, fill=(20, 20, 20), font=font)
    return np.asarray(img)


def status_overlay(img, status, fonts):
    """Status badge in the bottom-right corner of the sim view."""
    f_st, f_st_zh, f_st_b, f_st_zh_b = fonts
    en, zh, bg, fg = STATUS[status]
    final = status != "running"
    fe, fz = (f_st_b, f_st_zh_b) if final else (f_st, f_st_zh)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bw = max(400, int(d.textlength(en, font=fe)) + 70, int(d.textlength(zh, font=fz)) + 70)
    x0, y0 = W - bw - BADGE_MARGIN, VID_H - BADGE_H - BADGE_MARGIN
    two_line_badge(d, x0, y0, bw, BADGE_H, en, zh, fe, fz, bg, fg, outline=final)
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


# ---------------------------------------------------------------- main
def main():
    data = json.loads(TRAJ.read_text())
    nums = data["numbers_for_screen"]
    m42, e40 = data["main_42"], data["empty_40"]
    sc, tr = m42["scene"], m42["trajectory"]
    meta = json.loads((MEDIA / "n4a_gate_frames.json").read_text())
    box_trial = next(t for t in meta["trials"] if t["has_box"])
    empty_trial = next(t for t in meta["trials"] if not t["has_box"])
    assert box_trial["trial_index"] == 42 and empty_trial["trial_index"] == 40
    err = f"{float(nums['main#42']['pos_err_mm']['value']):.2f}"
    assert nums["main#42"]["status"]["value"] == "done"
    assert nums["empty#40"]["returned"]["value"] == "False"

    # sim scenes
    model1 = build_model(sc["visual"]["table"], m42["lighting"], zone=sc["visual"]["target_zone"],
                         box=dict(rgb=m42["box_rgb"], size=sc["box_size_xyz_m"], pos=sc["box_initial_pos_m"],
                                  quat=sc["box_initial_quat_wxyz"]), floor_z=sc["visual"]["floor"]["z_m"])
    model2 = build_model(e40["table"], e40["lighting"], floor_z=sc["visual"]["floor"]["z_m"])
    d1, d2 = mujoco.MjData(model1), mujoco.MjData(model2)
    jn = sc["joint_order"]
    jadr1 = [model1.jnt_qposadr[mujoco.mj_name2id(model1, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in jn]
    jadr2 = [model2.jnt_qposadr[mujoco.mj_name2id(model2, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in jn]
    mocap = model1.body_mocapid[mujoco.mj_name2id(model1, mujoco.mjtObj.mjOBJ_BODY, "box")]
    r1, r2 = mujoco.Renderer(model1, VID_H, W), mujoco.Renderer(model2, VID_H, W)
    cam1, cam2 = make_cam(CAM1), make_cam(CAM2)

    f_band = load_font(FONT_REG, 46)
    st_fonts = (load_font(FONT_REG, 62), load_font(FONT_REG, 50), load_font(FONT_BOLD, 60),
                load_font(FONT_BOLD, 52))
    top_fonts = (load_font(FONT_BOLD, 30), load_font(FONT_REG, 28), load_font(FONT_BOLD, 52),
                 load_font(FONT_BOLD, 46))
    top_box = TopBox(box_trial, err, top_fonts)
    strip_top = label_strip(BANDS["top"], f_band, f_band)
    strip_b1 = label_strip(BANDS["bottom1"], f_band, f_band)
    strip_b2 = label_strip(BANDS["bottom2"], f_band, f_band)

    # Part 2 static renders
    d2.qpos[jadr2] = e40["arm_q_rad"]
    mujoco.mj_forward(model2, d2)
    r2.update_scene(d2, camera=cam2)
    sim2_base = Image.fromarray(r2.render())
    sim2 = status_overlay(sim2_base, "nobox", st_fonts)
    top2_base = Image.open(MEDIA / empty_trial["file"]).convert("RGB").resize((W, VID_H), Image.LANCZOS)
    top2_lab = top2_base.copy()
    dd = ImageDraw.Draw(top2_lab, "RGBA")
    two_line_badge(dd, (W - 440) / 2, VID_H - 140 - 24, 440, 140, "no box", "沒有盒子",
                   top_fonts[2], top_fonts[3], (40, 90, 160, 235), (255, 255, 255), outline=True)

    # timeline
    n1_intro, n1_tail = round(P1_INTRO * FPS), round(P1_TAIL * FPS)
    n1_play = int(round(P1_SIM_END * FPS / SPEED)) + 1
    sim_times = [0.0] * n1_intro + [k * SPEED / FPS for k in range(n1_play)] + \
        [P1_SIM_END] * n1_tail
    n2 = round(P2_LEN * FPS)

    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", "slow", "-crf", "20", "-movflags", "+faststart", str(OUT)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    sep = np.full((4, W, 3), 255, np.uint8)
    frame = np.empty((H, W, 3), np.uint8)
    t_done = next(c["t"] for c in tr["status_changes"] if c["status"] == "done")
    print(f"Part 1: {len(sim_times) / FPS:.2f} s, done shown at video "
          f"{(n1_intro + t_done * FPS / SPEED) / FPS:.2f} s; Part 2: {n2 / FPS:.2f} s")
    for k, ts in enumerate(sim_times):
        tv = k / FPS
        q, bpos, bquat, status = sample(tr, ts)
        d1.qpos[jadr1] = q
        d1.mocap_pos[mocap] = bpos
        d1.mocap_quat[mocap] = bquat
        mujoco.mj_forward(model1, d1)
        r1.update_scene(d1, camera=cam1)
        frame[:LABEL_H] = strip_top
        frame[LABEL_H:HALF_H] = np.asarray(top_box.render(tv))
        frame[HALF_H:HALF_H + LABEL_H] = strip_b1
        frame[HALF_H + LABEL_H:] = np.asarray(status_overlay(Image.fromarray(r1.render()), status, st_fonts))
        frame[HALF_H - 2:HALF_H + 2] = sep
        ff.stdin.write(frame.tobytes())
    for k in range(n2):
        frame[:LABEL_H] = strip_top
        frame[LABEL_H:HALF_H] = np.asarray(top2_lab if k / FPS >= P2_LABEL else top2_base)
        frame[HALF_H:HALF_H + LABEL_H] = strip_b2
        frame[HALF_H + LABEL_H:] = np.asarray(sim2 if k / FPS >= P2_LABEL else sim2_base)
        frame[HALF_H - 2:HALF_H + 2] = sep
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    r1.close()
    r2.close()
    n = len(sim_times) + n2
    print(f"{OUT}: {n} frames, {n / FPS:.2f} s, {OUT.stat().st_size / 1e6:.2f} MB")

    # wide blog GIF (same recipe as N3's n3_miss_trial_wide.gif)
    fc = ("[0:v]crop=1080:960:0:0[t];[0:v]crop=1080:960:0:960[b];[t][b]hstack=inputs=2,fps=12,"
          "scale=1208:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(OUT), "-filter_complex", fc, str(GIF)],
                   check=True)
    print(f"{GIF}: {GIF.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

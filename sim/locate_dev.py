"""Development scenes for N4a box finding (builder's own; the gate does not use it).

Built from the spec only: the vendored SO-101 scene via mujoco.MjSpec (files untouched), the floor
plane as the table (z = 0), an eye-to-hand camera as in N2 (0.5-0.8 m above the table, tilted 0-30 deg),
one box with N3's random size / position / yaw plus a random colour, random lighting (direction and
brightness), the arm parked so that it hides no part of the box, image noise sigma = 2.
The camera pose given to `locate` is the truth perturbed by about 0.6 mm / 0.05 deg (a stand-in for
N2's calibration error); `--true-cam` gives the truth.

  MUJOCO_GL=egl python sim/locate_dev.py --trials 40 --empty 40 --seed 0
  ... --noise 3 | --light dim|harsh | --dump DIR (saves images of failures)
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vrc.locate import locate  # noqa: E402

W, H = 1280, 960
PARK = np.array([0.0, -1.6, 1.55, 0.75, 0.0, 0.6])     # folded; the pan is randomised
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def yaw_mat(y):
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


class Scene:
    def __init__(self, p_table=0.7):
        self.p_table = p_table
        spec = mujoco.MjSpec.from_file(str(ROOT / "sim/models/so101/scene.xml"))
        spec.visual.global_.offwidth = W
        spec.visual.global_.offheight = H
        spec.worldbody.add_camera(name="cam", pos=[0, 0, 1], fovy=45.0)
        # a table top at z = 0 (random size, offset and colour per trial); the checker floor lies below.
        # With table "off" the floor itself (moved up to z = 0) is the table.
        [g for g in spec.geoms if g.name == "floor"][0].pos = [0, 0, -0.7]
        spec.worldbody.add_geom(name="table_chk", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.5, 1.5, 0.01],
                                pos=[0, 0, -5], material="groundplane", contype=0, conaffinity=0)
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.35, 0.45, 0.01],
                                pos=[0.15, 0, -0.01], rgba=[0.55, 0.45, 0.35, 1], contype=0, conaffinity=0)
        spec.worldbody.add_light(name="spot", pos=[0.3, 0, 1.5], dir=[0, 0, -1], castshadow=True,
                                 cutoff=60, exponent=4, diffuse=[0.5, 0.5, 0.5])
        b = spec.worldbody.add_body(name="box", mocap=True, pos=[0.2, 0, 0.01])
        b.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.01, 0.01],
                   rgba=[0.8, 0.2, 0.2, 1], contype=0, conaffinity=0)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.cid = m.camera("cam").id
        self.gid = m.geom("box").id
        self.qadr = [m.jnt_qposadr[m.joint(n).id] for n in JOINTS]
        self.tid, self.fid, self.lid = m.geom("table").id, m.geom("floor").id, m.light("spot").id
        self.cid_ = m.geom("table_chk").id
        self.renderer = mujoco.Renderer(m, height=H, width=W)
        self.geom_size0 = m.geom_size[self.gid].copy()

    def sample(self, rng, box=True, light="random", fovy=None):
        m, d = self.model, self.data
        # camera as in N2
        target = np.array([0.22, 0.0, 0.0]) + rng.uniform([-0.05, -0.08, 0], [0.05, 0.08, 0])
        height = rng.uniform(0.5, 0.8)
        tilt = np.deg2rad(rng.uniform(0, 30))
        az = rng.uniform(0, 2 * np.pi)
        cam_pos = target + np.array([np.cos(az), np.sin(az), 0]) * np.tan(tilt) * height
        cam_pos[2] = height
        look = (target - cam_pos) / np.linalg.norm(target - cam_pos)
        up = np.array([np.cos(az + rng.uniform(-3, 3)), np.sin(az + rng.uniform(-3, 3)), 0.0])
        x = np.cross(look, up)
        x /= np.linalg.norm(x)
        y = np.cross(-look, x)
        R_mj = np.column_stack([x, y, -look])
        m.cam_pos[self.cid] = cam_pos
        m.cam_quat[self.cid] = mat_to_quat(R_mj)
        fovy = fovy if fovy is not None else rng.uniform(40, 50)
        m.cam_fovy[self.cid] = fovy
        f = (H / 2) / np.tan(np.deg2rad(fovy) / 2)
        K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
        T_bc = np.eye(4)
        T_bc[:3, :3] = R_mj @ np.diag([1.0, -1.0, -1.0])
        T_bc[:3, 3] = cam_pos

        # lighting
        if light == "dim":
            bright = rng.uniform(0.15, 0.3)
        elif light == "harsh":
            bright = rng.uniform(1.0, 1.4)
        else:
            bright = rng.uniform(0.35, 1.0)
        ld = np.array([*rng.uniform(-0.6, 0.6, 2), -1.0])
        m.light_dir[0] = ld / np.linalg.norm(ld)
        m.light_diffuse[0] = bright * np.ones(3)
        m.vis.headlight.diffuse[:] = rng.uniform(0.2, 0.6) * bright * np.ones(3)
        m.vis.headlight.ambient[:] = rng.uniform(0.1, 0.3) * np.ones(3)
        # spot light: shadows and brightness fall-off; table: on (random colour) or off (floor = table)
        sp = np.array([*rng.uniform(-0.4, 0.8, 2), rng.uniform(0.8, 2.0)])
        m.light_pos[self.lid] = sp
        m.light_dir[self.lid] = (np.array([0.2, 0, 0]) - sp) / np.linalg.norm(np.array([0.2, 0, 0]) - sp)
        m.light_diffuse[self.lid] = rng.uniform(0.0, 0.7) * bright * np.ones(3)
        if rng.uniform() < self.p_table:
            m.geom_size[self.tid] = [rng.uniform(0.3, 0.5), rng.uniform(0.35, 0.6), 0.01]
            m.geom_pos[self.tid] = [rng.uniform(0.1, 0.2), rng.uniform(-0.05, 0.05), -0.01]
            base = np.array([0.55, 0.45, 0.35]) if rng.uniform() < 0.5 else rng.uniform(0.2, 0.6) * np.ones(3)
            m.geom_rgba[self.tid] = [*np.clip(base * rng.uniform(0.6, 1.3) * (1 + rng.normal(0, 0.1, 3)), 0, 0.8), 1]
            m.geom_pos[self.cid_] = [0, 0, -5]
        else:
            m.geom_rgba[self.tid] = [0, 0, 0, 0]
            m.geom_pos[self.tid] = [0, 0, -5]
            m.geom_pos[self.cid_] = [0, 0, -0.01]

        # box (N3 ranges) and the arm parked away from it (random pan); redraw until the box is
        # fully in view and no part of it is hidden by the arm
        for _ in range(200):
            w, l, h = rng.uniform(0.015, 0.030), rng.uniform(0.015, 0.040), rng.uniform(0.015, 0.040)
            size = np.array([w, l, h])
            r, a = rng.uniform(0.14, 0.28), rng.uniform(-np.pi / 3, np.pi / 3)
            yaw = rng.uniform(0, np.pi)
            T_bo = np.eye(4)
            T_bo[:3, :3] = yaw_mat(yaw)
            T_bo[:3, 3] = [r * np.cos(a), r * np.sin(a), h / 2]
            m.geom_size[self.gid] = size / 2 if box else self.geom_size0
            m.geom_rgba[self.gid] = [*rng.uniform(0, 1, 3), 1.0] if box else [0, 0, 0, 0]
            d.mocap_pos[0] = T_bo[:3, 3] if box else [5, 5, -1]
            d.mocap_quat[0] = mat_to_quat(T_bo[:3, :3])
            q = PARK.copy()
            q[0] = rng.uniform(-1.9, 1.9)
            q[1:5] += rng.normal(0, 0.1, 4)
            d.qpos[:] = m.qpos0
            d.qpos[self.qadr] = q
            mujoco.mj_forward(m, d)
            if not box or not self._occluded(K, T_bc, T_bo, size):
                break
        else:
            return None
        self.renderer.update_scene(d, camera=self.cid)
        img = self.renderer.render().astype(np.float64)
        return dict(img=img, K=K, T_bc=T_bc, T_bo=T_bo, size=size)

    def _occluded(self, K, T_bc, T_bo, size):
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.cid)
        seg = self.renderer.render()[..., 0]
        self.renderer.disable_segmentation_rendering()
        c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * size / 2
        P = (np.linalg.inv(T_bc) @ T_bo @ np.c_[c, np.ones(8)].T)[:3]
        uv = (K @ P)[:2] / P[2]
        mask = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(uv.T.astype(np.int32)), 1)
        arm = (seg >= 0) & (seg != self.gid) & (seg != self.fid) & (seg != self.tid) & (seg != self.cid_)
        return bool(np.any(arm & (mask > 0))) or np.any(uv < 0) or np.any(uv[0] >= W) or np.any(uv[1] >= H)


def perturb(T, rng, t_mm=0.6, r_deg=0.05):
    Tp = T.copy()
    Tp[:3, :3] = exp_so3(rng.normal(0, np.deg2rad(r_deg) / np.sqrt(3), 3)) @ T[:3, :3]
    Tp[:3, 3] += rng.normal(0, t_mm / 1000 / np.sqrt(3), 3)
    return Tp


def yaw_err(T_est, T_true, size):
    d = np.arctan2(T_est[1, 0], T_est[0, 0]) - np.arctan2(T_true[1, 0], T_true[0, 0])
    per = np.pi / 2 if abs(size[0] - size[1]) <= 0.004 else np.pi
    d = (d + per / 2) % per - per / 2
    return abs(np.degrees(d))


def min_px_width(s, K, T_bc):
    """Top face's narrowest width in the image (approx: shorter side / depth * f)."""
    z = (np.linalg.inv(T_bc) @ np.r_[s["T_bo"][:3, 3] + [0, 0, s["size"][2] / 2], 1])[2]
    return K[0, 0] * min(s["size"][:2]) / z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--empty", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=2.0)
    ap.add_argument("--light", default="random")
    ap.add_argument("--true-cam", action="store_true")
    ap.add_argument("--dump", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sc = Scene()
    kinds = ["box"] * a.trials + ["empty"] * a.empty
    rng.shuffle(kinds)
    res = dict(tp=0, wrong=0, fn=0, fn_res=0, inv=0, tn=0)
    perr, yerr, times = [], [], []
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
    for i, kind in enumerate(kinds):
        s = None
        while s is None:
            s = sc.sample(rng, box=(kind == "box"), light=a.light)
        img = np.clip(np.round(s["img"] + rng.normal(0, a.noise, s["img"].shape)), 0, 255).astype(np.uint8)
        T_cam = s["T_bc"] if a.true_cam else perturb(s["T_bc"], rng)
        t0 = time.perf_counter()
        est = locate(img, s["K"], T_cam, 0.0, s["size"].copy())
        times.append(time.perf_counter() - t0)
        tag = ""
        if kind == "empty":
            if est is None:
                res["tn"] += 1
            else:
                res["inv"] += 1
                tag = "INVENTED"
        else:
            wpx = min_px_width(s, s["K"], s["T_bc"])
            if est is None:
                res["fn"] += 1
                res["fn_res"] += int(wpx >= 20)
                tag = f"MISS ({wpx:.0f}px)"
            else:
                pe = np.linalg.norm(est[:2, 3] - s["T_bo"][:2, 3])
                ye = yaw_err(est, s["T_bo"], s["size"])
                if pe > 0.010 or ye > 10:
                    res["wrong"] += 1
                    tag = f"WRONG pos {pe*1000:.1f}mm yaw {ye:.1f}"
                else:
                    res["tp"] += 1
                    perr.append(pe)
                    yerr.append(ye)
        if tag:
            print(f"trial {i}: {tag}")
            if a.dump:
                cv2.imwrite(f"{a.dump}/t{i:03d}.png", img[..., ::-1])
    perr, yerr = np.array(perr) * 1000, np.array(yerr)
    print(res)
    if len(perr):
        print(f"pos median {np.median(perr):.2f} mm  p95 {np.percentile(perr, 95):.2f} mm  max {perr.max():.2f}  "
              f"yaw median {np.median(yerr):.2f} deg  max {yerr.max():.2f}")
    print(f"time median {np.median(times)*1000:.1f} ms  max {np.max(times)*1000:.1f} ms")


if __name__ == "__main__":
    main()

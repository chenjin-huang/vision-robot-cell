"""Development scene for N2 hand-eye calibration (builder's own; the gate does not use it).

Loads the vendored SO-101 scene through mujoco.MjSpec (vendored files untouched), adds
  - a fixed world camera (random height 0.5-0.8 m, tilt 0-30 deg, looking at the workspace),
  - a ChArUco board (DICT_5X5_100, 7x5, 30 mm / 22 mm) rendered as a textured plane,
    fixed to the gripper body at a random mount relative to site `gripperframe`,
then picks visible, rotation-diverse robot poses, renders them, adds noise
(image sigma = 2 grey levels, joint-reading sigma = 0.05 deg), and runs vrc.handeye.calibrate
against the true camera pose.

Run from the repo root:  MUJOCO_GL=egl python sim/handeye_dev.py [--trials 10] [--seed 0]
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vrc import handeye  # noqa: E402
from vrc.kinematics import ARM_JOINTS, EE_SITE  # noqa: E402

W, H, FOVY = 1280, 960, 45.0
SQX, SQY, SQ, MK = 7, 5, 0.030, 0.022
BOARD = {"dictionary": "DICT_5X5_100", "squares_x": SQX, "squares_y": SQY,
         "square_length": SQ, "marker_length": MK}
TEX_PX_PER_SQ = 120


def rot_from_axes(x, y, z):
    return np.column_stack([x, y, z])


def rand_rot(rng, max_deg):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    return handeye._exp_so3(ax * np.deg2rad(rng.uniform(0, max_deg)))


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def build_scene(rng, tex_path):
    spec = mujoco.MjSpec.from_file(str(ROOT / "sim/models/so101/scene.xml"))
    spec.visual.global_.offwidth = W
    spec.visual.global_.offheight = H

    # --- camera: above the workspace, tilted 0-30 deg, looking at a workspace point
    target = np.array([0.22, 0.0, 0.12]) + rng.uniform([-0.05, -0.05, -0.03], [0.05, 0.05, 0.03])
    height = rng.uniform(0.5, 0.8)
    tilt = np.deg2rad(rng.uniform(0, 30))
    az = rng.uniform(0, 2 * np.pi)
    d = height - target[2]
    cam_pos = target + np.array([np.cos(az) * np.tan(tilt) * d, np.sin(az) * np.tan(tilt) * d, 0.0])
    cam_pos[2] = height
    look = target - cam_pos
    look /= np.linalg.norm(look)
    up_hint = np.array([np.cos(az + 1.0), np.sin(az + 1.0), 0.0])
    xcam = np.cross(look, up_hint)
    xcam /= np.linalg.norm(xcam)
    ycam = np.cross(-look, xcam)            # MuJoCo camera: looks along -z, y up
    R_wc_mj = rot_from_axes(xcam, ycam, -look)
    cam = spec.worldbody.add_camera(name="calib_cam", pos=cam_pos, quat=mat_to_quat(R_wc_mj), fovy=FOVY)
    del cam

    # --- board texture and geom on the gripper body
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    cb = cv2.aruco.CharucoBoard((SQX, SQY), SQ, MK, dictionary)
    img = cb.generateImage((SQX * TEX_PX_PER_SQ, SQY * TEX_PX_PER_SQ), marginSize=0)
    cv2.imwrite(tex_path, img)
    spec.add_texture(name="charuco", type=mujoco.mjtTexture.mjTEXTURE_2D, file=tex_path)
    mat = spec.add_material(name="charuco_mat", texrepeat=[1, 1], texuniform=False)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "charuco"
    mat2 = spec.add_material(name="board_back", rgba=[0.9, 0.9, 0.9, 1])
    del mat2

    gripper = spec.body("gripper")
    site = [s for s in spec.sites if s.name == EE_SITE][0]
    R_gs = np.zeros(9)
    q_s = np.array(site.quat, dtype=float)
    mujoco.mju_quat2Mat(R_gs, q_s / np.linalg.norm(q_s))
    R_gs = R_gs.reshape(3, 3)
    p_gs = np.array(site.pos, dtype=float)
    # mount relative to gripperframe: board centre ahead along approach x, normal ~ gripperframe z
    R_sb = rand_rot(rng, 25.0)
    p_sb = np.array([rng.uniform(0.04, 0.07), rng.uniform(-0.02, 0.02), rng.uniform(0.02, 0.04)])
    R_gb = R_gs @ R_sb
    p_gb = p_gs + R_gs @ p_sb
    hx, hy = SQX * SQ / 2, SQY * SQ / 2
    # textured thin slab (planes are only allowed on static bodies); top face carries the texture
    th = 0.0005
    verts = np.array([[sx * hx, sy * hy, z] for z in (th, -th) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]] * 2, dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                      [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    spec.add_mesh(name="board_mesh", uservert=verts.flatten(), userface=faces.flatten(),
                  usertexcoord=uv.flatten())
    gripper.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="board_mesh",
                     pos=p_gb + R_gb @ [0, 0, th], quat=mat_to_quat(R_gb), material="charuco_mat",
                     contype=0, conaffinity=0, mass=0.01)
    gripper.add_geom(name="board_backing", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[hx + 0.01, hy + 0.01, 0.002], pos=p_gb - R_gb @ [0, 0, 0.002],
                     quat=mat_to_quat(R_gb), material="board_back", contype=0, conaffinity=0)
    model = spec.compile()
    return model, _make_T(R_gb, p_gb)


def _make_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def cam_pose_cv(model, data, cam_id):
    """True T_world_cam in the OpenCV convention (x right, y down, z forward)."""
    T = np.eye(4)
    T[:3, :3] = data.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = data.cam_xpos[cam_id]
    return T


def body_T(data, bid):
    T = np.eye(4)
    T[:3, :3] = data.xmat[bid].reshape(3, 3)
    T[:3, 3] = data.xpos[bid]
    return T


def site_T(data, sid):
    T = np.eye(4)
    T[:3, :3] = data.site_xmat[sid].reshape(3, 3)
    T[:3, 3] = data.site_xpos[sid]
    return T


def run_trial(rng, n_poses=15, min_sep_deg=30.0, img_sigma=2.0, joint_sigma_deg=0.05, verbose=False):
    with tempfile.TemporaryDirectory() as td:
        model, T_gb = build_scene(rng, os.path.join(td, "charuco.png"))
    data = mujoco.MjData(model)
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
    qadr = np.array([model.jnt_qposadr[j] for j in jids])
    lo, hi = model.jnt_range[jids, 0], model.jnt_range[jids, 1]
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE)
    bid_base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "calib_cam")
    gbody = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    f = (H / 2) / np.tan(np.deg2rad(FOVY) / 2)
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
    hx, hy = SQX * SQ / 2, SQY * SQ / 2
    corners_local = np.array([[sx * hx, sy * hy, 0, 1] for sx in (-1, 1) for sy in (-1, 1)])

    def set_q(q):
        data.qpos[:] = model.qpos0
        data.qpos[qadr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)

    set_q(model.qpos0[qadr])
    T_wc = cam_pose_cv(model, data, cid)
    T_bc_true = np.linalg.inv(body_T(data, bid_base)) @ T_wc

    # candidate poses: board fully in view (with margin), facing the camera within 50 deg
    cands = []
    for _ in range(20000):
        q = rng.uniform(lo + 0.1, hi - 0.1)
        set_q(q)
        Tb = body_T(data, gbody) @ T_gb
        Tcb = np.linalg.inv(T_wc) @ Tb
        if Tcb[2, 3] < 0.2:
            continue
        n = Tcb[:3, 2]                            # board normal in the camera frame
        view = -Tcb[:3, 3] / np.linalg.norm(Tcb[:3, 3])
        if np.degrees(np.arccos(np.clip(n @ view, -1, 1))) > 50:
            continue
        P = (Tcb @ corners_local.T)[:3]
        uv = (K @ P)[:2] / P[2]
        if np.any(uv[0] < 40) or np.any(uv[0] > W - 40) or np.any(uv[1] < 40) or np.any(uv[1] > H - 40):
            continue
        if data.site_xpos[sid][2] < 0.03:
            continue
        cands.append((q, site_T(data, sid)[:3, :3]))
        if len(cands) >= 1500:
            break
    chosen = []
    for q, R in cands:
        if all(np.degrees(np.linalg.norm(handeye._log_so3(R.T @ R2))) >= min_sep_deg for _, R2 in chosen):
            chosen.append((q, R))
        if len(chosen) == n_poses:
            break
    if len(chosen) < n_poses:
        return None

    renderer = mujoco.Renderer(model, height=H, width=W)
    images, Tbg = [], []
    T_wb_inv = np.linalg.inv(body_T(data, bid_base))
    for q, _ in chosen:
        set_q(q)
        renderer.update_scene(data, camera=cid)
        img = renderer.render().astype(np.float64)
        img += rng.normal(0, img_sigma, img.shape)
        images.append(np.clip(np.round(img), 0, 255).astype(np.uint8))
        qn = q + rng.normal(0, np.deg2rad(joint_sigma_deg), q.shape)
        set_q(qn)
        Tbg.append(T_wb_inv @ site_T(data, sid))
    renderer.close()

    t0 = time.perf_counter()
    T_est = handeye.calibrate(images, Tbg, K, BOARD)
    dt = time.perf_counter() - t0
    T_est2 = handeye.calibrate(images, Tbg, K, BOARD)
    assert np.array_equal(T_est, T_est2), "non-deterministic"

    e_t = np.linalg.norm(T_est[:3, 3] - T_bc_true[:3, 3]) * 1000
    e_r = np.degrees(np.linalg.norm(handeye._log_so3(T_est[:3, :3].T @ T_bc_true[:3, :3])))
    # table points: z = 0 in base, within the workspace
    pts = np.column_stack([rng.uniform(0.10, 0.40, 50), rng.uniform(-0.20, 0.20, 50),
                           np.zeros(50), np.ones(50)])
    p_cam = np.linalg.inv(T_bc_true) @ pts.T
    e_tab = np.linalg.norm((T_est @ p_cam)[:3] - pts.T[:3], axis=0) * 1000
    return e_t, e_r, e_tab, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poses", type=int, default=15)
    ap.add_argument("--noise-scale", type=float, default=1.0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    et, er, etab, dts = [], [], [], []
    k = 0
    while len(et) < a.trials and k < 5 * a.trials:
        k += 1
        try:
            r = run_trial(rng, n_poses=a.poses, img_sigma=2.0 * a.noise_scale,
                          joint_sigma_deg=0.05 * a.noise_scale)
        except ValueError as e:
            print("trial error:", e)
            continue
        if r is None:
            print("trial skipped: not enough diverse visible poses")
            continue
        et.append(r[0]); er.append(r[1]); etab.extend(r[2]); dts.append(r[3])
        print(f"trial {len(et):2d}: t_err {r[0]:6.2f} mm  r_err {r[1]:.3f} deg  "
              f"table p95 {np.percentile(r[2], 95):5.2f} mm  time {r[3]:.2f} s")
    print(f"median t_err {np.median(et):.2f} mm, median r_err {np.median(er):.3f} deg, "
          f"table p95 (all points) {np.percentile(etab, 95):.2f} mm, median time {np.median(dts):.2f} s")


if __name__ == "__main__":
    main()

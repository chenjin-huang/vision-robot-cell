"""Render the N1 illustration GIF: SO-101 reaching 5 random targets with our own IK.

Run from the repo root:  python sim/render_n1_gif.py
Output: posts/N1/media/n1_ik_reach.gif  (illustration only; not gate targets)
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vrc import ik  # noqa: E402
from vrc.kinematics import ARM_JOINTS, EE_SITE  # noqa: E402

SEED = 7
N_TARGETS = 5
MARGIN = 0.25            # rad kept away from each joint limit when sampling targets
MIN_Z = 0.06             # m, target (gripper tip) height above the floor
W, H, FPS = 560, 420, 12.5
MOVE_S, PAUSE_S, START_S = 1.2, 0.5, 0.6
CAM_DIST, CAM_AZ, CAM_EL = 1.1, 280, -22   # fixed 3/4 view
OUT = ROOT / "posts/N1/media/n1_ik_reach.gif"

model = mujoco.MjModel.from_xml_path(str(ROOT / "sim/models/so101/scene.xml"))
data = mujoco.MjData(model)
jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
qadr = np.array([model.jnt_qposadr[j] for j in jids])
lo, hi = model.jnt_range[jids, 0], model.jnt_range[jids, 1]
site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE)


def set_q(q):
    """Arm joints to q, gripper and everything else at qpos0; MuJoCo FK."""
    data.qpos[:] = model.qpos0
    data.qpos[qadr] = q
    mujoco.mj_forward(model, data)
    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3)[:, 0].copy()


def make_targets(rng):
    targets = []
    while len(targets) < N_TARGETS:
        q = rng.uniform(lo + MARGIN, hi - MARGIN)
        p, a = set_q(q)
        if p[2] > MIN_Z and p[2] + 0.06 * a[2] > MIN_Z:   # tip and arrow above floor
            targets.append((p, a))
    return targets


def add_marker(scn, p, a, rgba):
    def geom():
        g = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        return g
    mujoco.mjv_initGeom(geom(), mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.015, 0, 0]),
                        p, np.eye(3).flatten(), rgba)
    g = geom()
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.005, p, p + 0.07 * a)


def main():
    rng = np.random.default_rng(SEED)
    targets = make_targets(rng)

    # Joint-space trajectory: home -> IK(t1) -> IK(t2) ... (smoothstep timing).
    q = model.qpos0[qadr].copy()                       # home pose
    frames_q = [(q, -1)] * round(START_S * FPS)       # (pose, index of active target)
    finals = []
    for i, (p, a) in enumerate(targets):
        q_sol = ik.solve(model, p, a, q_init=q)
        n = round(MOVE_S * FPS)
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            frames_q.append((q + s * (q_sol - q), i))
        frames_q += [(q_sol, i)] * round(PAUSE_S * FPS)
        finals.append(q_sol)
        q = q_sol

    # Check limits on every rendered pose, and the final-pose errors with MuJoCo FK.
    for qf, _ in frames_q:
        assert np.all(qf >= lo - 1e-12) and np.all(qf <= hi + 1e-12), "joint limit violated"
    for i, ((p, a), q_sol) in enumerate(zip(targets, finals)):
        pf, af = set_q(q_sol)
        ang = np.degrees(np.arccos(np.clip(af @ a / np.linalg.norm(a), -1, 1)))
        print(f"target {i + 1}: pos err {np.linalg.norm(pf - p) * 1e3:.4f} mm, "
              f"axis err {ang:.4f} deg, q = {np.round(q_sol, 3)}")

    # Fixed 3/4 camera around the workspace.
    pts = np.array([p for p, _ in targets] + [set_q(fq)[0] for fq, _ in frames_q] + [[0, 0, 0]])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (pts.min(0) + pts.max(0)) / 2
    cam.distance = CAM_DIST
    cam.azimuth, cam.elevation = CAM_AZ, CAM_EL

    renderer = mujoco.Renderer(model, H, W)
    images = []
    for qf, active in frames_q:
        set_q(qf)
        renderer.update_scene(data, cam)
        for i, (p, a) in enumerate(targets):
            if i == active:
                rgba = np.array([0.95, 0.15, 0.15, 1.0])   # current target: red
            elif i < active:
                rgba = np.array([0.2, 0.85, 0.3, 1.0])     # reached: green
            else:
                rgba = np.array([0.9, 0.9, 0.95, 1.0])     # pending: white
            add_marker(renderer.scene, p, a, rgba)
        images.append(Image.fromarray(renderer.render()).quantize(128, dither=Image.Dither.NONE))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:], loop=0,
                   duration=round(1000 / FPS), optimize=True)
    print(f"{OUT}: {len(images)} frames, {len(images) / FPS:.1f} s, "
          f"{OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

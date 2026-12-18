"""Development scene for N3 pick-and-place (builder's own; the gate does not use it).

Built from the spec only: vendored SO-101 scene via mujoco.MjSpec (files untouched), the floor plane
as the table (z = 0), one free box with random size / mass / friction / yaw, a target point.
Runs vrc.pickplace.PickPlacePolicy at 50 Hz (4 physics steps of 0.005 s), with joint-reading noise
(0.05 deg) and estimate noise (1 mm, 2 deg), and reports placement, collisions, limits, status.

  python sim/pickplace_dev.py --trials 30 --seed 0            # normal trials
  python sim/pickplace_dev.py --trials 10 --seed 0 --miss     # estimate 2-3 cm off (sure miss)
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vrc.pickplace import JOINTS, PickPlacePolicy  # noqa: E402

ARM_BODIES = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "camera_mount",
              "moving_jaw_so101_v1")
JAW_BODIES = ("gripper", "moving_jaw_so101_v1")
HOMES = {
    "zero": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.6]),
    "folded": np.array([0.0, -1.6, 1.55, 0.75, 0.0, 0.6]),
}


def build(size, mass, friction):
    spec = mujoco.MjSpec.from_file(str(ROOT / "sim/models/so101/scene.xml"))
    b = spec.worldbody.add_body(name="box", pos=[0.2, 0, size[2] / 2])
    b.add_freejoint()
    b.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(np.asarray(size) / 2),
               mass=mass, friction=[friction, 0.005, 0.0001], rgba=[0.2, 0.8, 0.2, 1])
    return spec.compile()


def sample_xy(rng):
    r = rng.uniform(0.14, 0.28)
    a = rng.uniform(-np.pi / 3, np.pi / 3)
    return np.array([r * np.cos(a), r * np.sin(a)])


def yaw_mat(y):
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def sure_miss(rel, yaw, w, l):
    """True if the box (centre at ``rel`` from the estimated centre, same yaw) has no
    footprint point inside the region the open jaws sweep at a grasp on the estimate
    (closing axis = box x, +-0.045 m; jaw width axis = box y, +-0.012 m)."""
    R = yaw_mat(yaw)[:2, :2]
    gx, gy = np.meshgrid(np.linspace(-w / 2, w / 2, 9), np.linspace(-l / 2, l / 2, 9))
    pts = rel + np.c_[gx.ravel(), gy.ravel()] @ R.T
    local = pts @ R                        # in the estimate's box axes
    inside = (np.abs(local[:, 0]) < 0.045) & (np.abs(local[:, 1]) < 0.012)
    return not inside.any()


def run_trial(rng, miss=False, home="zero", noise_scale=1.0, friction=None, verbose=False):
    yaw = rng.uniform(0, np.pi)
    for _ in range(1000):     # miss trials: redraw size / offset until it is a sure miss
        w = rng.uniform(0.015, 0.030)
        l = rng.uniform(0.015, 0.0376 if miss else 0.040)
        ang = rng.uniform(0, 2 * np.pi)
        off = rng.uniform(0.02, 0.03) * np.array([np.cos(ang), np.sin(ang)])
        if not miss or sure_miss(-off, yaw, w, l):
            break
    h = rng.uniform(0.015, 0.040)
    size = np.array([w, l, h])
    mass = rng.uniform(0.010, 0.050)
    fr = friction if friction is not None else rng.uniform(0.6, 1.2)
    model = build(size, mass, fr)
    data = mujoco.MjData(model)
    while True:
        bxy, txy = sample_xy(rng), sample_xy(rng)
        if np.linalg.norm(bxy - txy) >= 0.08:
            break

    qadr = [model.jnt_qposadr[model.joint(n).id] for n in JOINTS]
    dadr = [model.jnt_dofadr[model.joint(n).id] for n in JOINTS]
    bj = model.joint(model.body("box").jntadr[0])
    ba = bj.qposadr[0]
    q_home = HOMES[home]
    data.qpos[qadr] = q_home
    data.ctrl[:] = q_home
    data.qpos[ba:ba + 3] = [bxy[0], bxy[1], h / 2]
    data.qpos[ba + 3:ba + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)

    T = np.eye(4)
    if miss:
        T[:3, :3] = yaw_mat(yaw)
        T[:3, 3] = [bxy[0] + off[0], bxy[1] + off[1], h / 2]
    else:
        T[:3, :3] = yaw_mat(yaw + noise_scale * rng.normal(0, np.deg2rad(2)))
        T[:3, 3] = [*(bxy + noise_scale * rng.normal(0, 0.001, 2)), h / 2]
    task = dict(T_base_object_est=T, object_size=size.copy(), place_target=np.r_[txy, 0.0],
                place_tolerance=0.015, table_height=0.0)
    pol = PickPlacePolicy(model)
    pol.reset(task)

    body_of = model.geom_bodyid
    names = {model.body(n).id: n for n in ARM_BODIES}
    floor = model.geom("floor").id
    boxg = model.geom("box").id
    bad, limit_viol = set(), 0
    lo = np.array([model.jnt_range[model.joint(n).id][0] for n in JOINTS])
    hi = np.array([model.jnt_range[model.joint(n).id][1] for n in JOINTS])

    def contacts():
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = c.geom1, c.geom2
            b1, b2 = body_of[g1], body_of[g2]
            for ga, ba_, gb, bb in ((g1, b1, g2, b2), (g2, b2, g1, b1)):
                if ba_ in names and names[ba_] not in JAW_BODIES:
                    if gb in (floor, boxg) or bb in names:
                        bad.add((names[ba_], "floor" if gb == floor else "box" if gb == boxg
                                 else names[bb]))

    t, status, t_end = 0.0, "running", None
    cmd = q_home.copy()
    while t < 20.0 - 1e-9:
        obs = dict(t=t, q=data.qpos[qadr] + rng.normal(0, np.deg2rad(0.05), 6),
                   qd=data.qvel[dadr].copy())
        cmd = np.asarray(pol.act(obs), float)
        limit_viol += int(np.any(cmd < lo - 1e-6) or np.any(cmd > hi + 1e-6))
        data.ctrl[:] = cmd
        for _ in range(4):
            mujoco.mj_step(model, data)
            contacts()
        t += 0.02
        status = pol.status()
        if status != "running":
            t_end = t
            break
    for _ in range(25):                         # 0.5 s hold
        for _ in range(4):
            mujoco.mj_step(model, data)
            contacts()
    bp = data.qpos[ba:ba + 3]
    err = np.linalg.norm(bp[:2] - txy)
    zax = np.zeros(9)
    mujoco.mju_quat2Mat(zax, data.qpos[ba + 3:ba + 7])
    tilt = np.degrees(np.arccos(np.clip(abs(zax[8]), -1, 1)))
    on_floor = arm_touch = False
    for i in range(data.ncon):
        c = data.contact[i]
        pair = {c.geom1, c.geom2}
        if boxg in pair:
            other = (pair - {boxg}).pop()
            on_floor |= other == floor
            arm_touch |= body_of[other] in names
    still = np.linalg.norm(data.qvel[bj.dofadr[0]:bj.dofadr[0] + 6]) < 0.05
    placed = err <= 0.015 and on_floor and not arm_touch and still and tilt < 15
    res = dict(status=status, placed=placed, err=err, t=t_end, bad=sorted(bad), lim=limit_viol,
               w=w, l=l, h=h, tilt=tilt, log=pol.log[-1] if pol.log else None,
               q5=[e[3] for e in pol.log if e[0] == "seg_end"])
    if verbose:
        print(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--miss", action="store_true")
    ap.add_argument("--home", default="zero", choices=list(HOMES))
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--friction", type=float, default=None)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    R = [run_trial(rng, a.miss, a.home, a.noise, a.friction, a.v) for _ in range(a.trials)]
    placed = [r for r in R if r["placed"]]
    false_done = sum(r["status"] == "done" and not r["placed"] for r in R)
    print(f"trials {len(R)}  placed {len(placed)}  failed-status {sum(r['status'] == 'failed' for r in R)}"
          f"  timeout {sum(r['status'] == 'running' for r in R)}  false-done {false_done}")
    if placed:
        print(f"median err {np.median([r['err'] for r in placed]) * 1000:.2f} mm, "
              f"median cycle {np.median([r['t'] for r in placed]):.2f} s")
    print(f"collision trials {sum(bool(r['bad']) for r in R)}  limit violations {sum(r['lim'] for r in R)}")
    for i, r in enumerate(R):
        if r["bad"] or (not r["placed"] and not a.miss) or (a.miss and r["status"] != "failed"):
            print(i, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()

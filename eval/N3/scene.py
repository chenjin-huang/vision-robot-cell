"""N3 evaluation scene: SO-101 + table + one random box + target-zone marker (pick and place).

Owner: evaluator. Builders must not import this module from src/.

Frames and units (specs/N3.md): metres, radians, seconds, kilograms. All poses are in the robot's
`base` body frame (identity in the vendored model, checked at load time). Gripper frame = site
`gripperframe` (x = approach axis; the jaws close along its z axis, fixed jaw on the -z side).

The scene is built from sim/models/so101/scene.xml with mujoco.MjSpec; nothing in sim/models/ is
modified. One model is compiled per trial (box size, mass and friction differ). The policy gets a
separately compiled placeholder model once, in __init__; it never sees a trial model or mjData.

Box frame: centre of the box; x = the side across the grip (width), y = the other horizontal side,
z = up (height). `object_size` = full side lengths along x, y, z.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from vrc import ik as vrc_ik  # noqa: E402  (N1, used for the reachability check)
from vrc import kinematics as vrc_kin  # noqa: E402

SCENE_XML = REPO / "sim/models/so101/scene.xml"
SITE = "gripperframe"
BASE_BODY = "base"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# ---------------------------------------------------------------- task constants (specs/N3.md)
CONTROL_DT = 0.02                 # s, policy rate 50 Hz
TRIAL_T = 20.0                    # s of simulation time
SETTLE_T = 0.5                    # s, last command held after the trial ends, then "placed" is judged
JOINT_SIGMA_DEG = 0.05            # reading noise on every q value
EST_POS_SIGMA = 0.001             # m, per axis
EST_YAW_SIGMA_DEG = 2.0
PLACE_TOL = 0.015                 # m, zone radius
MAX_TILT_DEG = 15.0
REST_SPEED = 0.02                 # m/s, box centre speed below which the box "rests"
TABLE_TOP_Z = 0.0                 # table surface in the base frame (the base stands on the table)
MIN_TARGET_DIST = 0.08            # m, target zone centre vs box start (horizontal)

WIDTH_RANGE = (0.015, 0.030)      # box x (across the grip)
SIDE_RANGE = (0.015, 0.040)       # box y and z
MASS_RANGE = (0.010, 0.050)
FRICTION_RANGE = (0.6, 1.2)
YAW_RANGE = (0.0, np.pi)

# Workspace from which box and target positions are drawn (then each one is checked for reachability)
R_RANGE = (0.14, 0.28)            # m from the base axis
AZ_RANGE = (-np.pi / 3, np.pi / 3)

# Home pose (arm folded above the table, gripper open). The gripper value is the "open" reading.
HOME_Q = np.array([0.0, -1.2, 1.0, 1.2, 0.0, 0.6])

# Grasp geometry used by the reachability check (and the reference policy)
FIXED_JAW_Z = -0.0206             # m, box-side contact plane of the fixed jaw along site z (measured: closed
                                  # box centre sits at FIXED_JAW_Z + width/2 for widths 0.015-0.030)
FIXED_JAW_TIP_Z = -0.0194         # m, geometric inner surface of the fixed fingertip (sphere pads) along site z
JAW_CLEARANCE = 0.004             # m, gap between that surface and the box side before closing
GRASP_MIN_Z = 0.010               # m, lowest site height (fingertips are ~6 mm beyond the site)
LIFT_DZ = 0.05                    # m, pre-grasp / lift height above the grasp height
REACH_POS_TOL = 1e-4              # m
REACH_ROT_TOL_DEG = 0.5
LIMIT_TOL = 1e-6                  # rad; a target counts as outside the limits beyond this (specs/N3.md, decision 8)

# Miss trials (specs/N3.md, decision 5): the estimate is off by 0.02-0.03 m in position, so a grasp at it misses.
MISS_OFFSET_RANGE = (0.02, 0.03)  # m, horizontal, along the box's own y axis (along the jaws, not across the grip)
MISS_Q5_MAX = -0.15               # rad; a verification grasp "closed on nothing" if q[5] stays below this
MISS_LIFT_MAX = 0.001             # m; ... and the box rose less than this during the verification lift
MISS_JAW_HALF_WIDTH = 0.0092      # m, widest jaw geom along site y within 35 mm above the site (fixed_jaw_box6),
                                  # measured at gripper 0.6 and -0.17; box tops are at most 20 mm above the site
MISS_MARGIN = 0.002               # m, extra clearance between the true box and that jaw strip
MISS_OPEN_GAP = 0.059             # m, fingertip gap at the home opening (centred-grasp verification variant)


# ---------------------------------------------------------------- small SE(3) helpers
def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def mat2quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).reshape(-1))
    return q


def quat2mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector of R (axis * angle)."""
    q = mat2quat(R)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def tilt_deg(R: np.ndarray) -> float:
    """Angle between the box z axis and the vertical (sign kept: upside down = 180 deg)."""
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))


# ---------------------------------------------------------------- 6-D IK on top of vrc.kinematics
def ik6(model: mujoco.MjModel, p_t: np.ndarray, R_t: np.ndarray, q_seeds: list[np.ndarray],
        iters: int = 60) -> tuple[np.ndarray, float, float]:
    """Full-pose IK (position + rotation of gripperframe) for the 5 arm joints.

    Damped least squares with the joint axes from vrc.kinematics.fk_full, clipped to the joint limits.
    Returns (q (5,), position error m, rotation error deg) of the best seed."""
    chain = vrc_kin.get_chain(model)
    lo, hi = chain.lower, chain.upper
    best = (None, np.inf, np.inf)
    for q0 in q_seeds:
        q = np.clip(np.asarray(q0, float)[:5].copy(), lo, hi)
        lam = 1e-3
        for _ in range(iters):
            p, R, jp, ja = vrc_kin.fk_full(chain, q)
            e = np.r_[p_t - p, 0.1 * rotvec(R_t @ R.T)]
            if np.linalg.norm(e[:3]) < 1e-9 and np.linalg.norm(e[3:]) < 1e-9:
                break
            J = np.vstack([np.cross(ja, p - jp).T, 0.1 * ja.T])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q = np.clip(q + dq, lo, hi)
        p, R, _, _ = vrc_kin.fk_full(chain, q)
        ep = float(np.linalg.norm(p - p_t))
        er = float(np.degrees(np.linalg.norm(rotvec(R_t @ R.T))))
        if ep + 0.01 * er < best[1] + 0.01 * best[2]:
            best = (q, ep, er)
    return best


def grasp_frame(center_xy: np.ndarray, yaw: float, width: float, z_site: float, sign: float,
                box_in_site_z: float | None = None) -> np.ndarray:
    """Top-down grasp: site x = -z_world, site z = sign * box x axis; by default the box side sits
    JAW_CLEARANCE from the fixed jaw (box_in_site_z overrides where the box centre sits along site z).
    Returns T_base_site."""
    u = np.array([np.cos(yaw), np.sin(yaw), 0.0]) * sign
    x = np.array([0.0, 0.0, -1.0])
    z = u
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    if box_in_site_z is None:
        box_in_site_z = FIXED_JAW_TIP_Z + JAW_CLEARANCE + width / 2.0  # box centre along site z
    p = np.array([center_xy[0], center_xy[1], z_site]) - box_in_site_z * z
    return make_T(R, p)


def grasp_height(height: float) -> float:
    return max(GRASP_MIN_Z, TABLE_TOP_Z + height / 2.0)


# ---------------------------------------------------------------- model building
def arm_and_jaw_geoms(m: mujoco.MjModel) -> tuple[set, set]:
    """(all collision geoms of the robot, the subset that belongs to the two gripper jaws).

    Jaws = every collision geom of body moving_jaw_so101_v1, plus the fixed-jaw geoms of body gripper
    (names fixed_jaw_*, and the fixed-jaw collision mesh, class collision_gripper_mesh). Not jaws: the
    wrist-roll follower box on body gripper, the wrist camera mount boxes, and every other link."""
    root = m.body(BASE_BODY).id

    def in_robot(b):
        while b != 0:
            if b == root:
                return True
            b = int(m.body_parentid[b])
        return False

    arm = {g for g in range(m.ngeom) if in_robot(int(m.geom_bodyid[g])) and (m.geom_contype[g] or m.geom_conaffinity[g])}
    mj = m.body("moving_jaw_so101_v1").id
    gb = m.body("gripper").id
    jaw = {g for g in arm if m.geom_bodyid[g] == mj
           or (m.geom_bodyid[g] == gb and (m.geom(g).name.startswith("fixed_jaw")
                                           or (m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_priority[g] == 1)))}
    return arm, jaw


@dataclass
class TrialParams:
    kind: str
    index: int
    size: np.ndarray                  # (3,) m
    mass: float
    friction: float
    box_pos: np.ndarray               # (3,) true centre at start
    box_yaw: float
    target: np.ndarray                # (3,) on the table surface
    T_est: np.ndarray                 # (4, 4) estimated box pose given to the policy
    joint_sigma_deg: float
    noise_seed: list = field(default_factory=list)
    est_pos_err: float = 0.0          # m, horizontal |est - true|
    est_yaw_err_deg: float = 0.0
    box_r: float = 0.0
    r_max: float = float("nan")       # only for the edge-of-workspace set
    miss_offset: float = 0.0          # m, only for miss trials: |estimate - true| horizontally (along box y)
    miss_check: str = ""              # verification summary for miss trials
    miss_attempts: int = 0
    miss_rejected_by_check: int = 0   # draws that were reachable but failed verify_miss (redrawn)
    miss_rejected_by_geometry: int = 0  # draws whose true box came within the jaw strip (redrawn)
    miss_clearance: float = float("nan")  # m, true box footprint to the grasp line of the estimate, minus nothing

    def task(self) -> dict:
        return {"T_base_object_est": self.T_est.copy(), "object_size": self.size.copy(),
                "place_target": self.target.copy(), "place_tolerance": float(PLACE_TOL),
                "table_height": float(TABLE_TOP_Z)}


class Scene:
    """Compiles the trial models and holds the static geometry (ids, limits, reachability)."""

    def __init__(self):
        base = mujoco.MjSpec.from_file(str(SCENE_XML))
        m0 = base.compile()
        d0 = mujoco.MjData(m0)
        mujoco.mj_kinematics(m0, d0)
        bid = m0.body(BASE_BODY).id
        if np.max(np.abs(d0.xpos[bid])) > 1e-12 or np.max(np.abs(d0.xquat[bid] - [1, 0, 0, 0])) > 1e-12:
            raise RuntimeError("base body is not at the world origin; the harness assumes base frame = world")
        self.timestep = float(m0.opt.timestep)
        self.n_sub = int(round(CONTROL_DT / self.timestep))
        if abs(self.n_sub * self.timestep - CONTROL_DT) > 1e-12:
            raise RuntimeError("control period is not a whole number of physics steps")
        self.policy_model = self.compile(None)       # placeholder box, given to the policy once
        m = self.policy_model
        self.jids = [m.joint(n).id for n in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jids])
        self.vadr = np.array([m.jnt_dofadr[j] for j in self.jids])
        self.lo = m.jnt_range[self.jids, 0].copy()
        self.hi = m.jnt_range[self.jids, 1].copy()
        self.act_ids = [m.actuator(n).id for n in JOINTS]
        if [int(m.actuator_trnid[a, 0]) for a in self.act_ids] != self.jids:
            raise RuntimeError("actuator / joint order mismatch")
        self.site = m.site(SITE).id
        self.box_body = m.body("box").id
        self.box_geom = m.geom("box").id
        self.box_qadr = int(m.jnt_qposadr[m.body_jntadr[self.box_body]])
        self.table_geoms = {m.geom("table").id, m.geom("floor").id}
        self.arm_geoms, self.jaw_geoms = arm_and_jaw_geoms(m)
        self.nonjaw_geoms = self.arm_geoms - self.jaw_geoms
        self._kin_data = mujoco.MjData(m)

    # ------------------------------------------------------------ compile one model
    def compile(self, tp: TrialParams | None) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(str(SCENE_XML))
        spec.visual.global_.offwidth = 960
        spec.visual.global_.offheight = 720
        floor = spec.geom("floor")
        floor.pos = [0.0, 0.0, -0.75]                      # ground far below; the table is the work surface
        tb = spec.worldbody.add_geom()
        tb.name = "table"
        tb.type = mujoco.mjtGeom.mjGEOM_BOX
        tb.size = [0.35, 0.45, 0.015]
        tb.pos = [0.15, 0.0, TABLE_TOP_Z - 0.015]
        tb.rgba = [0.55, 0.45, 0.35, 1.0]
        tb.friction = [1.0, 5e-3, 1e-4]

        size = tp.size if tp is not None else np.array([0.0225, 0.0275, 0.0275])
        mass = tp.mass if tp is not None else 0.03
        mu = tp.friction if tp is not None else 0.9
        pos = tp.box_pos if tp is not None else np.array([0.5, 0.35, size[2] / 2])   # placeholder: off to the side
        yaw = tp.box_yaw if tp is not None else 0.0
        target = tp.target if tp is not None else np.array([0.5, -0.35, TABLE_TOP_Z])

        b = spec.worldbody.add_body()
        b.name = "box"
        b.pos = list(pos)
        b.quat = list(mat2quat(rot_z(yaw)))
        b.add_freejoint()
        g = b.add_geom()
        g.name = "box"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = list(size / 2.0)
        g.mass = mass
        # The box's friction governs every contact it has (table and gripper): priority above the gripper's 1.
        g.priority = 2
        g.condim = 6
        g.friction = [mu, 5e-3, 5e-4]
        g.solref = [0.01, 1.0]
        g.rgba = [0.15, 0.55, 0.85, 1.0]

        z = spec.worldbody.add_geom()
        z.name = "target_zone"
        z.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        z.size = [PLACE_TOL, 0.0005, 0.0]
        z.pos = [target[0], target[1], TABLE_TOP_Z + 0.0005]
        z.rgba = [0.1, 0.8, 0.2, 0.5]
        z.contype = z.conaffinity = 0
        z.mass = 0.0
        return spec.compile()

    # ------------------------------------------------------------ reachability
    def grasp_ok(self, xy: np.ndarray, yaw: float, width: float, height: float) -> bool:
        """A top-down grasp at the grasp height and LIFT_DZ above it is reachable (full pose, either
        jaw sign), inside the joint limits and free of contacts with the gripper open."""
        zg = grasp_height(height)
        for sign in (1.0, -1.0):
            ok = True
            for dz in (0.0, LIFT_DZ):
                T = grasp_frame(xy, yaw, width, zg + dz, sign)
                if not self._pose_ok(T):
                    ok = False
                    break
            if ok:
                return True
        return False

    def place_ok(self, xy: np.ndarray, height: float) -> bool:
        """Top-down (axis only, vrc.ik) at the place height and LIFT_DZ above it."""
        zg = grasp_height(height)
        for dz in (0.0, LIFT_DZ):
            p = np.array([xy[0], xy[1], zg + dz])
            q = vrc_ik.solve(self.policy_model, p, np.array([0.0, 0.0, -1.0]), HOME_Q[:5])
            pp, a = vrc_kin.forward(self.policy_model, q)
            if np.linalg.norm(pp - p) > REACH_POS_TOL or np.degrees(np.arccos(np.clip(-a[2], -1, 1))) > REACH_ROT_TOL_DEG:
                return False
            if not self._collision_free(q):
                return False
        return True

    def _pose_ok(self, T: np.ndarray) -> bool:
        seed = vrc_ik.solve(self.policy_model, T[:3, 3], T[:3, 0], HOME_Q[:5])
        q, ep, er = ik6(self.policy_model, T[:3, 3], T[:3, :3], [seed, HOME_Q[:5]])
        return ep <= REACH_POS_TOL and er <= REACH_ROT_TOL_DEG and self._collision_free(q)

    def _collision_free(self, q5: np.ndarray) -> bool:
        d = self._kin_data
        d.qpos[:] = 0.0
        d.qpos[self.qadr[:5]] = q5
        d.qpos[self.qadr[5]] = HOME_Q[5]
        d.qpos[self.box_qadr:self.box_qadr + 3] = [0.5, 0.35, 0.5]   # placeholder box out of the way
        d.qpos[self.box_qadr + 3] = 1.0
        mujoco.mj_forward(self.policy_model, d)
        return all(c.geom1 not in self.arm_geoms and c.geom2 not in self.arm_geoms for c in d.contact[:d.ncon])

    def r_max(self, az: float, yaw: float, size: np.ndarray, lo: float = 0.18, hi: float = 0.42) -> float:
        """Largest radius along azimuth az with a reachable grasp (bisection, 0.5 mm)."""
        ok = lambda r: self.grasp_ok(np.array([r * np.cos(az), r * np.sin(az)]), yaw, size[0], size[2])
        if not ok(lo):
            return float("nan")
        while hi - lo > 5e-4:
            mid = 0.5 * (lo + hi)
            if ok(mid):
                lo = mid
            else:
                hi = mid
        return lo


# ---------------------------------------------------------------- trial sampling
def _uniform_xy(rng) -> tuple[np.ndarray, float, float]:
    r = rng.uniform(*R_RANGE)
    a = rng.uniform(*AZ_RANGE)
    return np.array([r * np.cos(a), r * np.sin(a)]), r, a


def make_trial(scene: Scene, seed_seq, kind: str, index: int, *, est_scale: float = 1.0,
               joint_sigma_deg: float = JOINT_SIGMA_DEG, noise: bool = True,
               size=None, mass=None, friction=None, edge: bool = False) -> TrialParams:
    """Random box, start pose and target zone; reachable by construction (rejection sampling)."""
    rng = np.random.default_rng(list(seed_seq) + [0])
    w = rng.uniform(*WIDTH_RANGE)
    sy, sz = rng.uniform(*SIDE_RANGE), rng.uniform(*SIDE_RANGE)
    sz_ = np.array([w, sy, sz]) if size is None else np.asarray(size, float)
    m_ = rng.uniform(*MASS_RANGE) if mass is None else float(mass)
    mu = rng.uniform(*FRICTION_RANGE) if friction is None else float(friction)
    r_max = float("nan")
    for _ in range(2000):
        yaw = rng.uniform(*YAW_RANGE)
        if edge:
            a = rng.uniform(*AZ_RANGE)
            r_max = scene.r_max(a, yaw, sz_)
            if not np.isfinite(r_max):
                continue
            r = r_max - rng.uniform(0.0, 0.015)
            xy = np.array([r * np.cos(a), r * np.sin(a)])
        else:
            xy, r, _ = _uniform_xy(rng)
        if scene.grasp_ok(xy, yaw, sz_[0], sz_[2]):
            break
    else:
        raise RuntimeError(f"no reachable box position for {kind}#{index}")
    for _ in range(2000):
        txy, _, _ = _uniform_xy(rng)
        if np.linalg.norm(txy - xy) >= MIN_TARGET_DIST and scene.place_ok(txy, sz_[2]):
            break
    else:
        raise RuntimeError(f"no reachable target for {kind}#{index}")
    box_pos = np.array([xy[0], xy[1], TABLE_TOP_Z + sz_[2] / 2.0])
    if noise:
        dp = rng.normal(0.0, EST_POS_SIGMA * est_scale, size=3)
        dyaw = np.radians(rng.normal(0.0, EST_YAW_SIGMA_DEG * est_scale))
    else:
        dp, dyaw = np.zeros(3), 0.0
    T_est = make_T(rot_z(yaw + dyaw), box_pos + dp)
    return TrialParams(kind=kind, index=index, size=sz_, mass=m_, friction=mu, box_pos=box_pos, box_yaw=yaw,
                       target=np.array([txy[0], txy[1], TABLE_TOP_Z]), T_est=T_est,
                       joint_sigma_deg=joint_sigma_deg if noise else 0.0, noise_seed=list(seed_seq) + [1],
                       est_pos_err=float(np.linalg.norm(dp[:2])), est_yaw_err_deg=float(np.degrees(dyaw)),
                       box_r=float(np.linalg.norm(xy)), r_max=r_max)


def verify_miss(scene: "Scene", tp: TrialParams) -> tuple[bool, str]:
    """Physically checks that top-down grasps at the *estimate* close on nothing.

    Four variants: jaw sign +/-1 x {reference grasp (fixed jaw 4 mm from the estimated box side),
    box centred between the open jaws}. Each: arm placed 5 cm above the grasp pose with the gripper
    open (0.6), descend 0.8 s, close to -0.17 over 0.5 s, lift 5 cm over 0.7 s, hold 0.3 s; no noise.
    Miss = q[5] < MISS_Q5_MAX and the box rose < MISS_LIFT_MAX. Variants whose pose is not reachable
    are skipped; the reference variant must be reachable for at least one sign."""
    T = tp.T_est
    yaw = float(np.arctan2(T[1, 0], T[0, 0]))
    w, h = tp.size[0], tp.size[2]
    zg = grasp_height(h)
    m = scene.compile(tp)
    notes, n_ref = [], 0
    for sign in (1.0, -1.0):
        for variant, bz in (("ref", None), ("centred", FIXED_JAW_TIP_Z + MISS_OPEN_GAP / 2.0)):
            Tg = grasp_frame(T[:2, 3], yaw, w, zg, sign, bz)
            Tp = Tg.copy()
            Tp[2, 3] += LIFT_DZ
            qp, e1, r1 = ik6(m, Tp[:3, 3], Tp[:3, :3], [vrc_ik.solve(m, Tp[:3, 3], Tp[:3, 0], HOME_Q[:5]), HOME_Q[:5]])
            qg, e2, r2 = ik6(m, Tg[:3, 3], Tg[:3, :3], [qp])
            if max(e1, e2) > REACH_POS_TOL or max(r1, r2) > REACH_ROT_TOL_DEG:
                notes.append(f"{variant}{'+' if sign > 0 else '-'}:unreachable")
                continue
            n_ref += variant == "ref"
            d = mujoco.MjData(m)
            d.qpos[scene.qadr] = np.r_[qp, 0.6]
            d.ctrl[scene.act_ids] = np.r_[qp, 0.6]
            mujoco.mj_forward(m, d)
            z0 = d.xpos[scene.box_body][2]
            zmax = z0

            def seg(qa, qb, ga, gb, dur):
                nonlocal zmax
                n = int(round(dur / scene.timestep))
                for i in range(n):
                    a = (i + 1) / n
                    a = a * a * a * (10 - 15 * a + 6 * a * a)
                    d.ctrl[scene.act_ids] = np.r_[(1 - a) * qa + a * qb, (1 - a) * ga + a * gb]
                    mujoco.mj_step(m, d)
                    zmax = max(zmax, d.xpos[scene.box_body][2])

            seg(qp, qp, 0.6, 0.6, 0.2)
            seg(qp, qg, 0.6, 0.6, 0.8)
            seg(qg, qg, 0.6, -0.17, 0.5)
            seg(qg, qp, -0.17, -0.17, 0.7)
            seg(qp, qp, -0.17, -0.17, 0.3)
            q5 = float(d.qpos[scene.qadr[5]])
            lift = float(zmax - z0)
            ok = q5 < MISS_Q5_MAX and lift < MISS_LIFT_MAX
            notes.append(f"{variant}{'+' if sign > 0 else '-'}:q5={q5:.3f},lift={lift * 1e3:.1f}mm")
            if not ok:
                return False, " ".join(notes)
    return n_ref > 0, " ".join(notes)


def make_miss_trial(scene: "Scene", seed_seq, index: int, max_attempts: int = 200) -> TrialParams:
    """Same random ranges as the main set; the estimate is moved 0.02-0.03 m along the box's own y axis
    (random sign) on top of the usual z and yaw noise. Both the true box and the estimated box must have
    a reachable grasp; the target must be reachable. Two guarantees, else the whole trial is drawn again
    (the counts are recorded):
      1. geometry: the true box footprint is >= MISS_JAW_HALF_WIDTH + MISS_MARGIN from the grasp line of the
         estimate (all four corners on one side), so no jaw of a top-down grasp across the estimated x axis
         can reach it;
      2. physics: verify_miss closes on nothing in every reachable variant.
    Consequence: a box longer than 2 * (0.03 - 0.0112) = 0.0376 m along y can never be a miss trial."""
    rng = np.random.default_rng(list(seed_seq) + [0])
    rejected, rejected_geo = 0, 0
    for attempt in range(1, max_attempts + 1):
        size = np.array([rng.uniform(*WIDTH_RANGE), rng.uniform(*SIDE_RANGE), rng.uniform(*SIDE_RANGE)])
        mass, mu = rng.uniform(*MASS_RANGE), rng.uniform(*FRICTION_RANGE)
        yaw = rng.uniform(*YAW_RANGE)
        xy, r, _ = _uniform_xy(rng)
        dist = rng.uniform(*MISS_OFFSET_RANGE)
        side = 1.0 if rng.uniform() < 0.5 else -1.0
        dyaw = np.radians(rng.normal(0.0, EST_YAW_SIGMA_DEG))
        dz = rng.normal(0.0, EST_POS_SIGMA)
        txy, _, _ = _uniform_xy(rng)
        vy = np.array([-np.sin(yaw), np.cos(yaw)])
        est_xy = xy + side * dist * vy
        if not (scene.grasp_ok(xy, yaw, size[0], size[2]) and scene.grasp_ok(est_xy, yaw + dyaw, size[0], size[2])):
            continue
        if np.linalg.norm(txy - xy) < MIN_TARGET_DIST or not scene.place_ok(txy, size[2]):
            continue
        # Geometric guarantee: the true box footprint lies entirely on one side of the strip the jaws sweep
        # for a top-down grasp at the estimate (grip across the estimated x axis), with MISS_MARGIN to spare.
        ex_t = np.array([np.cos(yaw), np.sin(yaw)])
        ey_t = np.array([-np.sin(yaw), np.cos(yaw)])
        ey_e = np.array([-np.sin(yaw + dyaw), np.cos(yaw + dyaw)])
        corners = [xy + a * size[0] / 2 * ex_t + b * size[1] / 2 * ey_t for a in (-1, 1) for b in (-1, 1)]
        ys = np.array([(c - est_xy) @ ey_e for c in corners])
        clearance = float(np.min(np.abs(ys))) if (np.all(ys > 0) or np.all(ys < 0)) else -1.0
        if clearance < MISS_JAW_HALF_WIDTH + MISS_MARGIN:
            rejected_geo += 1
            continue
        box_pos = np.array([xy[0], xy[1], TABLE_TOP_Z + size[2] / 2.0])
        T_est = make_T(rot_z(yaw + dyaw), np.array([est_xy[0], est_xy[1], box_pos[2] + dz]))
        tp = TrialParams(kind="miss", index=index, size=size, mass=mass, friction=mu, box_pos=box_pos, box_yaw=yaw,
                         target=np.array([txy[0], txy[1], TABLE_TOP_Z]), T_est=T_est,
                         joint_sigma_deg=JOINT_SIGMA_DEG, noise_seed=list(seed_seq) + [1],
                         est_pos_err=float(dist), est_yaw_err_deg=float(np.degrees(dyaw)), box_r=float(r),
                         miss_offset=float(dist))
        ok, note = verify_miss(scene, tp)
        if ok:
            tp.miss_check, tp.miss_attempts, tp.miss_rejected_by_check = note, attempt, rejected
            tp.miss_rejected_by_geometry, tp.miss_clearance = rejected_geo, clearance
            return tp
        rejected += 1
    raise RuntimeError(f"no verified miss trial for miss#{index}")


# ---------------------------------------------------------------- running one trial
@dataclass
class TrialResult:
    placed: bool = False
    place_err_m: float = float("nan")        # horizontal |box centre - target| at the end (every trial)
    tilt_deg: float = float("nan")
    on_table: bool = False
    box_speed: float = float("nan")
    touching_arm: bool = False
    status: str = "running"                  # final status(): done / failed / running (= timeout) / error
    t_end: float = TRIAL_T                   # sim time of the status change (TRIAL_T on timeout; never "placed")
    collision: bool = False
    collision_first: str = ""
    collision_steps: int = 0
    limit_violations: int = 0                # returned targets with any value outside the joint limits
    invalid_targets: int = 0                 # wrong shape / dtype / non-finite
    first_bad_target: str = ""
    n_act: int = 0
    error: str = ""
    box_lifted_max_m: float = 0.0            # highest box-bottom height above the table during the trial
    q5_min_closed: float = float("nan")


def _check_target(u, lo, hi) -> tuple[str, np.ndarray | None]:
    """Returns (problem, array). problem '' = fine, 'invalid: ...' or 'limits: ...'."""
    if not isinstance(u, np.ndarray):
        return f"invalid: type {type(u).__name__}", None
    if u.shape != (6,):
        return f"invalid: shape {u.shape}", None
    if u.dtype != np.float64:
        return f"invalid: dtype {u.dtype}", None
    if not np.all(np.isfinite(u)):
        return "invalid: non-finite", None
    if np.any(u < lo - LIMIT_TOL) or np.any(u > hi + LIMIT_TOL):
        j = int(np.argmax(np.maximum(lo - u, u - hi)))
        return f"limits: {JOINTS[j]}={u[j]:.6f} outside [{lo[j]:.6f}, {hi[j]:.6f}]", u
    return "", u


def run_trial(scene: Scene, policy, tp: TrialParams, frame_cb=None) -> TrialResult:
    """50 Hz loop: obs -> act -> (check, apply) -> status -> physics until the next control tick."""
    m = scene.compile(tp)
    d = mujoco.MjData(m)
    d.qpos[scene.qadr] = HOME_Q
    d.ctrl[scene.act_ids] = HOME_Q
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(tp.noise_seed)
    sig = np.radians(tp.joint_sigma_deg)
    res = TrialResult()
    arm, box_g = scene.arm_geoms, scene.box_geom
    nonjaw_mask = np.zeros(m.ngeom, dtype=bool)
    nonjaw_mask[list(scene.nonjaw_geoms)] = True
    names = lambda g: m.geom(g).name or f"{m.body(m.geom_bodyid[g]).name}/geom{g}"
    lo, hi = scene.lo, scene.hi
    ctrl_lo, ctrl_hi = m.actuator_ctrlrange[scene.act_ids, 0], m.actuator_ctrlrange[scene.act_ids, 1]
    h0 = tp.size[2] / 2.0

    def physics_step():
        mujoco.mj_step(m, d)
        hit = None
        if d.ncon:
            g1, g2, dist = d.contact.geom1, d.contact.geom2, d.contact.dist
            bad = (nonjaw_mask[g1] | nonjaw_mask[g2]) & (dist <= 0)
            if bad.any():
                i = int(np.argmax(bad))
                hit = (int(g1[i]), int(g2[i]))
        if hit is not None:
            res.collision_steps += 1
            if not res.collision:
                res.collision = True
                res.collision_first = f"t={d.time:.3f}s {names(hit[0])} x {names(hit[1])}"
        zb = d.xpos[scene.box_body][2] - h0 - TABLE_TOP_Z
        res.box_lifted_max_m = max(res.box_lifted_max_m, float(zb))
        if frame_cb is not None:
            frame_cb(m, d)

    try:
        policy.reset(tp.task())
    except Exception as exc:  # noqa: BLE001
        res.status, res.error = "error", f"reset: {type(exc).__name__}: {exc}"[:200]
        res.t_end = 0.0
    n_ticks = int(round(TRIAL_T / CONTROL_DT))
    k = 0
    while res.status == "running" and k < n_ticks:
        t = k * CONTROL_DT
        q_true = d.qpos[scene.qadr].copy()
        obs = {"t": float(t),
               "q": q_true + (rng.normal(0.0, sig, size=6) if sig > 0 else 0.0),
               "qd": d.qvel[scene.vadr].copy()}
        try:
            u = policy.act(obs)
            res.n_act += 1
            prob, arr = _check_target(u, lo, hi)
            if prob.startswith("invalid"):
                res.invalid_targets += 1
                res.first_bad_target = res.first_bad_target or f"t={t:.2f}s {prob}"
            else:
                if prob:
                    res.limit_violations += 1
                    res.first_bad_target = res.first_bad_target or f"t={t:.2f}s {prob}"
                d.ctrl[scene.act_ids] = np.clip(arr, ctrl_lo, ctrl_hi)
            st = policy.status()
        except Exception as exc:  # noqa: BLE001 - a crash ends the trial
            res.status, res.error, res.t_end = "error", f"{type(exc).__name__}: {exc}"[:200], float(t)
            break
        if st not in ("running", "done", "failed"):
            res.status, res.error, res.t_end = "error", f"bad status {st!r}"[:200], float(t)
            break
        if st != "running":
            res.status, res.t_end = st, float(t)
            break
        for _ in range(scene.n_sub):
            physics_step()
        k += 1
    # settle with the last command held, then judge
    for _ in range(int(round(SETTLE_T / scene.timestep))):
        physics_step()
    R = d.xmat[scene.box_body].reshape(3, 3)
    p = d.xpos[scene.box_body]
    res.place_err_m = float(np.linalg.norm(p[:2] - tp.target[:2]))
    res.tilt_deg = tilt_deg(R)
    res.box_speed = float(np.linalg.norm(d.qvel[m.body_dofadr[scene.box_body]:m.body_dofadr[scene.box_body] + 3]))
    on_table, touching = False, False
    for c in d.contact[:d.ncon]:
        if c.dist > 0:
            continue
        pair = {c.geom1, c.geom2}
        if box_g in pair:
            other = (pair - {box_g}).pop() if len(pair) == 2 else None
            if other in scene.table_geoms:
                on_table = True
            elif other in arm:
                touching = True
    res.on_table, res.touching_arm = on_table, touching
    res.placed = bool(res.place_err_m <= PLACE_TOL and on_table and not touching
                      and res.tilt_deg < MAX_TILT_DEG and res.box_speed < REST_SPEED
                      and res.status != "running")   # a trial that reaches the 20 s limit is not placed
    return res

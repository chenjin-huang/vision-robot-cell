"""N3 pick-and-place policy for the SO-101 (simulation).

Plan (all from the task dict and the first joint reading; no simulator state):
  1. move in joint space to a pre-grasp pose above the estimated box (top-down,
     jaws across the box's x axis, fixed jaw a few mm off the box's side);
  2. descend straight down, close the gripper (command -0.17 rad);
  3. grasp check: wait for the jaw to settle, then judge from q[5] whether
     something is between the jaws ("closed on nothing" reads about -0.17) and
     whether the reading matches the box's known width (held squarely);
  4. lift straight up, move to above the target, descend (q[5] watched all the
     way for a dropped box), re-check the width reading, open, lift clear,
     report "done".
Any failed check ends the trial at once with status "failed" (no retry: with no
way to see the box, a second grasp at the same estimate would miss the same way).

Top-down poses (position + full orientation) are solved by a small damped
least-squares loop on our own N1 kinematics (vrc.kinematics), seeded by vrc.ik.
"""

from __future__ import annotations

import mujoco
import numpy as np

from vrc import ik as IK
from vrc import kinematics as K

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

DT = 0.02                      # s, control period
GRIP_OPEN = 0.6                # rad, opening used for approach and release
GRIP_CLOSE = -0.17             # rad, close command (below -0.1 so "nothing" is distinguishable)
EMPTY_THRESHOLD = -0.12        # rad, q[5] below this after closing = nothing between the jaws
# Expected q[5] when closed squarely across a box of width w: a line through the
# midpoints of the spec's gripper facts (0.015 m -> -0.045 rad, 0.030 m -> 0.155 rad).
WIDTH_Q0, WIDTH_W0, WIDTH_SLOPE = -0.045, 0.015, 13.33   # rad, m, rad/m
WIDTH_TOL = 0.07               # rad, larger deviation = box held askew (e.g. across a diagonal)
FIXED_JAW_Z = -0.020           # m, fixed-jaw inner face along the site z axis (closing axis)
SIDE_GAP = 0.004               # m, planned gap between fixed jaw and box side during descent
PRE_CLEAR = 0.02               # m, site height above the box top before the final descent
CARRY_LIFT = 0.035             # m, lift of the box above its grasp / place height
TILT_GRASP = 0.12              # rad, max tilt from top-down allowed at grasp / place height
TILT_HIGH = 0.35               # rad, max tilt allowed at the top of a vertical move
MIN_SITE_Z = 0.007             # m, lowest grasp height of the site above the table
PLACE_DROP = 0.003             # m, box bottom above the table at release
POSE_W = 0.05                  # m per rad, orientation weight in pose IK
LIMIT_MARGIN = 1e-4            # rad, stay this far inside the joint limits


def _smooth(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))   # quintic, zero vel/acc at ends


def _rot_err(R: np.ndarray, Rt: np.ndarray) -> np.ndarray:
    """Small-angle rotation error (world frame) taking R towards Rt."""
    return 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))


def _topdown_R(yaw: float) -> np.ndarray:
    """Site rotation: approach (x) straight down, closing axis (z) along yaw."""
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


class PickPlacePolicy:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.chain = K.get_chain(model)
        rng = []
        for name in JOINTS:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            lo, hi = model.jnt_range[j]
            a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if a >= 0 and model.actuator_ctrllimited[a]:
                lo = max(lo, model.actuator_ctrlrange[a][0])
                hi = min(hi, model.actuator_ctrlrange[a][1])
            rng.append((lo + LIMIT_MARGIN, hi - LIMIT_MARGIN))
        self.lo = np.array([r[0] for r in rng])
        self.hi = np.array([r[1] for r in rng])
        self._status = "running"
        self.task = None
        self.log: list = []

    # ------------------------------------------------------------------ IK
    def _dls(self, p, R, q, wr, iters=100):
        lo, hi = self.lo[:5], self.hi[:5]
        lam = 1e-6
        for _ in range(iters):
            pc, Rc, jp, ja = K.fk_full(self.chain, q)
            r = np.concatenate([p - pc, wr * _rot_err(Rc, R)])
            if np.linalg.norm(r[:3]) < 1e-7 and np.linalg.norm(r[3:]) < wr * 1e-6:
                break
            J = np.vstack([np.cross(ja, pc - jp).T, wr * ja.T])
            free = np.ones(5, bool)
            for _ in range(5):          # active set: freeze joints pushing into a limit
                Jf = J * free
                dq = np.linalg.solve(Jf.T @ Jf + lam * np.eye(5), Jf.T @ r) * free
                push = ((q + dq < lo) & (q - lo < 1e-9)) | ((q + dq > hi) & (hi - q < 1e-9))
                if not np.any(push & free):
                    break
                free &= ~push
            q = np.clip(q + dq, lo, hi)
        return q

    def _pose_ik(self, p: np.ndarray, R: np.ndarray, q_seed: np.ndarray, max_tilt: float = 0.0):
        """5 arm joints placing the site at p with rotation R. Returns (q, ok).

        If the exact pose is outside the joint limits and ``max_tilt`` > 0, the
        orientation is relaxed (position kept exact) and accepted when the
        approach axis is within ``max_tilt`` rad of R's and the closing axis
        within ``max_tilt`` rad of R's."""
        q = self._dls(p, R, np.clip(np.asarray(q_seed, float), self.lo[:5], self.hi[:5]), POSE_W)
        pc, Rc, _, _ = K.fk_full(self.chain, q)
        if np.linalg.norm(p - pc) < 5e-4 and np.linalg.norm(_rot_err(Rc, R)) < 0.01:
            return q, True
        if max_tilt <= 0.0:
            return q, False
        q = self._dls(p, R, q, POSE_W * 0.05, iters=200)
        pc, Rc, _, _ = K.fk_full(self.chain, q)
        ok = (np.linalg.norm(p - pc) < 5e-4
              and np.arccos(np.clip(Rc[:, 0] @ R[:, 0], -1, 1)) < max_tilt
              and np.arccos(np.clip(Rc[:, 2] @ R[:, 2], -1, 1)) < max_tilt)
        return q, ok

    def _solve_topdown(self, p: np.ndarray, yaw: float, q_ref: np.ndarray, max_tilt: float = 0.0):
        """Top-down pose at p; tries yaw and yaw + pi (the box is symmetric) and
        keeps the one with the wrist camera facing outwards, then the one needing
        the least joint motion from q_ref.
        Returns (q5, yaw_used) or (None, None)."""
        best = None
        for y in (yaw, yaw + np.pi):
            y = (y + np.pi) % (2 * np.pi) - np.pi
            R = _topdown_R(y)
            q0 = IK.solve(self.model, p, R[:, 0], q_ref[:5])
            # Align the roll so the closing axis matches (roll axis = approach axis).
            _, Rc, _, _ = K.fk_full(self.chain, q0)
            d = np.arctan2(np.cross(Rc[:, 2], R[:, 2]) @ Rc[:, 0], Rc[:, 2] @ R[:, 2])
            for cand in (q0[4] + d, q0[4] - d):
                seed = q0.copy()
                seed[4] = cand
                q, ok = self._pose_ik(p, R, seed, max_tilt)
                if ok:
                    cost = abs(q[4] - q_ref[4]) + 0.1 * np.abs(q[:4] - q_ref[:4]).sum()
                    # The wrist camera sits on the site's +y side: keep it facing away
                    # from the base, or it can hit the shoulder on close-in grasps.
                    rad = p[:2] / max(np.linalg.norm(p[:2]), 1e-9)
                    if R[:2, 1] @ rad < 0.0:
                        cost += 10.0
                    if best is None or cost < best[0]:
                        best = (cost, q, y)
                    break
        if best is None:
            return None, None
        return best[1], best[2]

    def _line(self, p0, p1, R, q_seed, n=12, tilt_hi=0.0, tilt_lo=0.0):
        """Joint waypoints along a straight Cartesian line with (nominally) fixed
        rotation; the allowed tilt is interpolated from p0's end to p1's end
        by height (tilt_hi at the higher end)."""
        qs = []
        q = q_seed
        zl, zh = min(p0[2], p1[2]), max(p0[2], p1[2])
        for s in np.linspace(0.0, 1.0, n):
            pt = (1 - s) * p0 + s * p1
            f = 0.0 if zh - zl < 1e-9 else (pt[2] - zl) / (zh - zl)
            q, ok = self._pose_ik(pt, R, q, tilt_lo + f * (tilt_hi - tilt_lo))
            if not ok:
                return None
            qs.append(q.copy())
        return qs

    # ------------------------------------------------------------------ API
    def reset(self, task: dict) -> None:
        self.task = {k: (np.array(v, dtype=float) if isinstance(v, np.ndarray) else v)
                     for k, v in task.items()}
        self._status = "running"
        self.segments = None
        self.seg_i = 0
        self.seg_t0 = 0.0
        self.q_home = None
        self.q_last = None
        self.log = []

    def status(self) -> str:
        return self._status

    def _fail(self, why: str):
        self.log.append(("failed", why))
        self._status = "failed"

    def _plan(self, q_now: np.ndarray) -> bool:
        T = self.task["T_base_object_est"]
        w, _, h = self.task["object_size"]
        z0 = float(self.task["table_height"])
        tgt = np.asarray(self.task["place_target"], float)
        c = T[:3, 3].copy()
        bx = T[:3, 0]
        yaw_box = np.arctan2(bx[1], bx[0])

        z_site = max(z0 + h / 2.0, z0 + MIN_SITE_Z)
        self.q5_expected = WIDTH_Q0 + WIDTH_SLOPE * (w - WIDTH_W0)
        up_pre = np.array([0.0, 0.0, (z0 + h + PRE_CLEAR) - z_site])
        up_carry = np.array([0.0, 0.0, CARRY_LIFT])

        # Grasp: box centre at (·, 0, FIXED_JAW_Z + w/2 + gap) in the site frame.
        off = FIXED_JAW_Z + w / 2.0 + SIDE_GAP
        qa, yaw = self._solve_topdown(np.array([c[0], c[1], z_site]), yaw_box, q_now,
                                      TILT_GRASP)
        if qa is None:
            return False
        Rg = _topdown_R(yaw)
        pg = np.array([c[0], c[1], z_site]) - Rg[:, 2] * off
        q_grasp, ok = self._pose_ik(pg, Rg, qa, TILT_GRASP)
        if not ok:
            return False
        down = self._line(pg + up_pre, pg, Rg, q_grasp, tilt_hi=TILT_HIGH, tilt_lo=TILT_GRASP)
        if down is None:
            return False
        down = self._line(pg + up_pre, pg, Rg, down[0], tilt_hi=TILT_HIGH, tilt_lo=TILT_GRASP)
        lift = self._line(pg, pg + up_carry, Rg, q_grasp, tilt_hi=TILT_HIGH, tilt_lo=TILT_GRASP)
        if down is None or lift is None:
            return False

        # Box centre in the site frame once it is pressed against the fixed jaw.
        c_site = np.array([z_site - (z0 + h / 2.0), 0.0, FIXED_JAW_Z + w / 2.0])
        # Place yaw: keep the grip's yaw relative to the arm's radial direction.
        az_g = np.arctan2(c[1], c[0])
        az_t = np.arctan2(tgt[1], tgt[0])
        box_goal = np.array([tgt[0], tgt[1], z0 + h / 2.0 + PLACE_DROP])
        place = None
        for yp in (yaw + (az_t - az_g), yaw + (az_t - az_g) + np.pi):
            Rp = _topdown_R(yp)
            pp = box_goal - Rp @ c_site
            seed = q_grasp + np.r_[az_t - az_g, 0, 0, 0, 0]
            q_place, ok = self._pose_ik(pp, Rp, seed, TILT_GRASP)
            if not ok:
                q_place, _ = self._solve_topdown(pp, yp, seed, TILT_GRASP)
                if q_place is None:
                    continue
                q_place, ok = self._pose_ik(pp, Rp, q_place, TILT_GRASP)
                if not ok:
                    continue
            lower = self._line(pp + up_carry, pp, Rp, q_place, tilt_hi=TILT_HIGH, tilt_lo=TILT_GRASP)
            if lower is None:
                continue
            lower = self._line(pp + up_carry, pp, Rp, lower[0], tilt_hi=TILT_HIGH,
                               tilt_lo=TILT_GRASP)
            up = self._line(pp, pp + up_carry, Rp, q_place, tilt_hi=TILT_HIGH, tilt_lo=TILT_GRASP)
            if lower is not None and up is not None:
                place = (lower, up)
                break
        if place is None:
            return False
        lower, up = place

        o, cl = GRIP_OPEN, GRIP_CLOSE
        # (kind, joint waypoints (5,), gripper from, gripper to, duration, check)
        self.segments = [
            ("move", [q_now[:5], down[0]], q_now[5], o, 1.6, None),
            ("move", down, o, o, 0.9, None),
            ("move", [q_grasp, q_grasp], o, cl, 0.5, None),
            ("settle", [q_grasp], cl, cl, 1.0, "grasp"),
            ("move", lift, cl, cl, 0.7, "hold"),
            ("move", [lift[-1], lower[0]], cl, cl, 1.6, "hold"),
            ("move", lower, cl, cl, 0.8, "hold"),
            ("move", [lower[-1], lower[-1]], cl, cl, 0.1, "release"),
            ("move", [lower[-1], lower[-1]], cl, o, 0.4, None),
            ("move", [lower[-1], lower[-1]], o, o, 0.1, None),
            ("move", up, o, o, 0.5, None),
        ]
        return True

    def act(self, obs: dict) -> np.ndarray:
        t = float(obs["t"])
        q = np.asarray(obs["q"], dtype=float)
        qd = np.asarray(obs["qd"], dtype=float)
        if self.segments is None and self._status == "running":
            self.q_home = np.clip(q, self.lo, self.hi)
            self.seg_t0 = t
            if not self._plan(self.q_home):
                self._fail("no IK solution for the plan")
                self.q_last = self.q_home.copy()
        if self._status != "running":
            return self._out(self.q_last if self.q_last is not None else q)

        # Advance segments.
        while True:
            kind, wps, g0, g1, dur, check = self.segments[self.seg_i]
            s = (t - self.seg_t0) / dur
            if kind == "settle":
                done = (t - self.seg_t0 >= 0.3 and abs(qd[5]) < 0.05) or s >= 1.0
            else:
                done = s >= 1.0
            if not done:
                break
            if check == "grasp" and q[5] < EMPTY_THRESHOLD:
                self._fail(f"missed grasp, q5={q[5]:.3f}")
                return self._out(self.q_last)
            if check in ("grasp", "release") and abs(q[5] - self.q5_expected) > WIDTH_TOL:
                # Holding something, but not squarely across the box's width: where the
                # box sits in the hand (and so where it would land) is unknown.
                self._fail(f"box held askew at {check}, q5={q[5]:.3f}, "
                           f"expected {self.q5_expected:.3f}")
                return self._out(self.q_last)
            self.log.append(("seg_end", self.seg_i, round(t, 3), float(q[5])))
            self.seg_i += 1
            self.seg_t0 = t
            if self.seg_i >= len(self.segments):
                self._status = "done"
                return self._out(self.q_last)

        # Hold checks while carrying.
        if check in ("hold", "release") and q[5] < EMPTY_THRESHOLD:
            self._fail(f"lost the box, q5={q[5]:.3f}")
            return self._out(self.q_last)

        s = _smooth((t - self.seg_t0) / dur) if kind == "move" else 1.0
        n = len(wps) - 1
        if n == 0:
            arm = wps[0]
        else:
            x = s * n
            i = min(int(x), n - 1)
            f = x - i
            arm = (1 - f) * wps[i] + f * wps[i + 1]
        grip = g0 + (g1 - g0) * s
        out = np.r_[arm, grip]
        self.q_last = out
        return self._out(out)

    def _out(self, q):
        return np.clip(np.asarray(q, dtype=np.float64).reshape(6), self.lo, self.hi)

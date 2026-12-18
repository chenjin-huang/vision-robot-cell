"""N3 reference policy (evaluator-owned): a plain scripted top-down pick and place.

Grasp at the *estimated* box pose, lift, move, lower, release, retreat, then report "done".
There are no checks: it never looks at the gripper reading, never retries, and reports "done"
at the end of its script whatever happened (as specs/N3.md asks of the reference).
Planning only: of the two jaw orientations (and, for the place, of a few yaw offsets) it takes the
first whose joint-space path is free of arm contacts in a kinematic check on its own model
(arm links vs. arm and table; the box is not modelled).

Same interface as vrc.pickplace.PickPlacePolicy. It uses vrc.kinematics / vrc.ik (N1) through the
evaluator's 6-D IK helper in eval/N3/scene.py (scene.ik6). Joint-space quintic interpolation.
"""
from __future__ import annotations

import mujoco
import numpy as np

from eval.N3 import scene as S

GRIP_OPEN = 0.6           # rad (the home value)
GRIP_CLOSE = -0.17        # rad, just inside the lower limit -0.174533; the jaws stop on the box
PLACE_DROP = 0.002        # m, box released this far above its resting height
# segment durations, s
T_TO_PRE, T_DOWN, T_CLOSE, T_LIFT, T_MOVE, T_PLACE, T_OPEN, T_UP = 1.5, 0.8, 0.5, 0.7, 1.4, 0.7, 0.4, 0.5


def _smooth(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


class ReferenceScriptedPolicy:
    def __init__(self, model) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        arm, jaw = S.arm_and_jaw_geoms(model)
        self.mask = np.zeros(model.ngeom, dtype=bool)
        self.mask[list(arm - jaw)] = True
        self.qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in S.JOINTS])
        jr = np.array([model.jnt_range[model.joint(n).id] for n in S.JOINTS])
        self.lo, self.hi = jr[:, 0], jr[:, 1]
        self.segments: list = []
        self._status = "running"

    def _free(self, qa, qb, grip, n=12) -> bool:
        d = self.data
        for a in np.linspace(0.0, 1.0, n):
            d.qpos[:] = self.model.qpos0
            d.qpos[self.qadr[:5]] = (1 - a) * qa + a * qb
            d.qpos[self.qadr[5]] = grip
            mujoco.mj_forward(self.model, d)
            if d.ncon and np.any(self.mask[d.contact.geom1] | self.mask[d.contact.geom2]):
                return False
        return True

    # ------------------------------------------------------------ planning
    def _ik(self, T, seeds):
        q, ep, er = S.ik6(self.model, T[:3, 3], T[:3, :3],
                          [S.vrc_ik.solve(self.model, T[:3, 3], T[:3, 0], seeds[0])] + list(seeds))
        return q, ep <= 1e-4 and er <= 0.5

    def reset(self, task: dict) -> None:
        T = np.asarray(task["T_base_object_est"], float)
        size = np.asarray(task["object_size"], float)
        target = np.asarray(task["place_target"], float)
        table = float(task["table_height"])
        yaw = float(np.arctan2(T[1, 0], T[0, 0]))
        w, h = size[0], size[2]
        zg = max(table + S.GRASP_MIN_Z, table + h / 2.0)
        home = S.HOME_Q[:5]
        o, c = GRIP_OPEN, GRIP_CLOSE
        plans = []
        for sign in (1.0, -1.0):
            Tg = S.grasp_frame(T[:2, 3], yaw, w, zg, sign)
            Tp = Tg.copy()
            Tp[2, 3] += S.LIFT_DZ
            q_pre, ok1 = self._ik(Tp, [home])
            q_g, ok2 = self._ik(Tg, [q_pre])
            free = ok1 and ok2 and self._free(home, q_pre, o) and self._free(q_pre, q_g, o)
            plans.append((not free, not (ok1 and ok2), sign, Tg, q_pre, q_g))
        plans.sort(key=lambda x: x[:3])   # free path first, then IK ok, then + sign
        _, _, _, Tg, q_pre, q_g = plans[0]
        # place: the box is held against the fixed jaw, centre at site z = FIXED_JAW_Z + w/2
        box_in_site = np.array([0.0, 0.0, S.FIXED_JAW_Z + w / 2.0])
        best = None
        for k in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 9, -9, 10, -10, 11, -11, 12]:
            R = S.rot_z(np.radians(15.0 * k)) @ Tg[:3, :3]
            p = target - R @ box_in_site
            p[2] = zg + PLACE_DROP
            Tpl = S.make_T(R, p)
            Tab = Tpl.copy()
            Tab[2, 3] += S.LIFT_DZ
            qa, ok1 = self._ik(Tab, [q_pre])
            qp, ok2 = self._ik(Tpl, [qa])
            ok = ok1 and ok2
            free = ok and self._free(q_pre, qa, c) and self._free(qa, qp, c)
            key = (not free, not ok)
            if best is None or key < best[0]:
                best = (key, qa, qp)
            if free:
                break
        _, q_above, q_place = best
        self.segments = [  # (q_from(5), q_to(5), grip_from, grip_to, duration)
            (home, q_pre, o, o, T_TO_PRE),
            (q_pre, q_g, o, o, T_DOWN),
            (q_g, q_g, o, c, T_CLOSE),
            (q_g, q_pre, c, c, T_LIFT),
            (q_pre, q_above, c, c, T_MOVE),
            (q_above, q_place, c, c, T_PLACE),
            (q_place, q_place, c, o, T_OPEN),
            (q_place, q_above, o, o, T_UP),
        ]
        self.t_total = sum(s[4] for s in self.segments)
        self._status = "running"

    # ------------------------------------------------------------ control
    def act(self, obs: dict) -> np.ndarray:
        t = float(obs["t"])
        t0 = 0.0
        seg = self.segments[-1]
        s = 1.0
        for sg in self.segments:
            if t < t0 + sg[4]:
                seg, s = sg, (t - t0) / sg[4]
                break
            t0 += sg[4]
        a = _smooth(s)
        q = np.empty(6)
        q[:5] = (1 - a) * seg[0] + a * seg[1]
        q[5] = (1 - a) * seg[2] + a * seg[3]
        q = np.clip(q, self.lo, self.hi)
        if t >= self.t_total:
            self._status = "done"   # end of script: reports "done" whatever happened
        return q

    def status(self) -> str:
        return self._status

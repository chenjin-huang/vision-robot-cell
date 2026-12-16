"""Evaluator's independent reference IK solver for the N1 cross-check.

Damped least squares on a 6-D residual (position + approach axis), finite-
difference Jacobian, joint limits enforced by clamping. Written by the
evaluator only to give the cross-check a baseline; builders must not import it.
"""
from __future__ import annotations

import mujoco
import numpy as np

SITE = "gripperframe"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
_cache: dict[int, tuple] = {}


def _setup(model: mujoco.MjModel):
    key = id(model)
    if key not in _cache:
        data = mujoco.MjData(model)
        site = model.site(SITE).id
        jids = [model.joint(n).id for n in ARM]
        qadr = np.array([model.jnt_qposadr[j] for j in jids])
        lo, hi = model.jnt_range[jids, 0].copy(), model.jnt_range[jids, 1].copy()
        _cache[key] = (data, site, qadr, lo, hi)
    return _cache[key]


def solve(model, target_pos, target_axis, q_init, iters: int = 200, lam: float = 1e-3,
          axis_weight: float = 0.05) -> np.ndarray:
    data, site, qadr, lo, hi = _setup(model)
    a_t = np.asarray(target_axis, float) / np.linalg.norm(target_axis)
    p_t = np.asarray(target_pos, float)
    q = np.clip(np.asarray(q_init, float), lo, hi)

    def resid(qq):
        data.qpos[:] = 0.0
        data.qpos[qadr] = qq
        mujoco.mj_kinematics(model, data)
        p = data.site_xpos[site]
        a = data.site_xmat[site].reshape(3, 3)[:, 0]
        return np.concatenate([p_t - p, axis_weight * (a_t - a)])

    eps = 1e-6
    for _ in range(iters):
        e = resid(q)
        if np.linalg.norm(e[:3]) < 1e-7 and np.linalg.norm(e[3:]) / axis_weight < 1e-6:
            break
        J = np.empty((6, 5))
        for k in range(5):
            dq = q.copy()
            dq[k] += eps
            J[:, k] = -(resid(dq) - e) / eps  # Jacobian of the forward map
        step = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
        n = np.linalg.norm(step)
        if n > 0.2:
            step *= 0.2 / n
        q = np.clip(q + step, lo, hi)
    return q

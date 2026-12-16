"""Inverse kinematics for the SO-101 arm: position (3) + approach axis (2).

Method
------
1. Geometric seeds. The arm is a pan joint, three parallel pitch joints
   (shoulder_lift, elbow_flex, wrist_flex) and a roll joint whose axis is
   parallel to the approach axis. From the zero-pose geometry of our own FK
   chain we solve, in closed form:
     - shoulder_pan: so that the arm plane contains the target axis
       (two solutions), plus two solutions from the target position
       (used when the axis is near vertical and the pan is set by position);
     - wrist_roll: so that the gripper point's out-of-plane offset matches
       the target (two solutions);
     - the pitch sum from the axis elevation, then shoulder_lift / elbow_flex
       by planar two-link IK (elbow up / down), wrist_flex from the sum.
   That gives up to 16 seeds; they are wrapped/clipped into the limits.
2. Local refinement. Each seed (best seed error first; ``q_init`` is also a
   candidate) is refined with a projected Levenberg-Marquardt solver using an
   analytic Jacobian from our FK. The first converged result is returned,
   otherwise the best one found.

Everything is deterministic: no random numbers, fixed candidate order.
"""

from __future__ import annotations

import numpy as np

from vrc import kinematics as K

AXIS_WEIGHT = 0.1          # m per rad: balances axis error against position error
POS_TOL = 1e-9             # m, stop LM below this ...
ANG_TOL = 1e-8             # rad, ... and this
ACCEPT_POS = 1e-6          # m, a seed's result counts as converged below this ...
ACCEPT_ANG = 1e-5          # rad, ... and this
MAX_ITERS = 40


def _rot2(t: float, v: np.ndarray) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class _Geometry:
    """Zero-pose quantities used by the geometric seed."""

    def __init__(self, chain: K.Chain):
        q0 = chain.q_ref.copy()
        p0, R0, jp, ja = K.fk_full(chain, q0)
        a0 = R0[:, 0]
        self.k0, self.o0 = ja[0], jp[0]           # pan axis / anchor
        k = ja[1]
        self.k = k                                 # pitch axis
        self.s = np.array([ja[i] @ k for i in (1, 2, 3)])
        self.k4, self.R0 = ja[4], jp[4]            # roll axis / anchor
        # Seed is valid only for the expected structure; otherwise skip it.
        self.ok = (
            np.all(np.abs(np.abs(self.s) - 1.0) < 1e-6)
            and abs(self.k0 @ k) < 1e-6
            and abs(self.k4 @ k) < 1e-6
            and abs(abs(self.k4 @ a0) - 1.0) < 1e-6
        )
        if not self.ok:
            return
        e1 = a0 - (a0 @ k) * k
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(k, self.e1)
        self.kxk = np.cross(self.k0, k)
        self.d0 = p0 - self.R0
        self.L4 = self.d0 @ self.k4
        r0 = self.d0 - self.L4 * self.k4
        self.rA = r0 @ k
        self.rB = np.cross(self.k4, r0) @ k
        self.c_off = (self.R0 - self.o0) @ k       # plane offset from pan axis
        to2 = lambda v: np.array([v @ self.e1, v @ self.e2])
        self.to2 = to2
        self.A2 = to2(jp[1])
        self.v1 = to2(jp[2] - jp[1])
        self.v2 = to2(jp[3] - jp[2])
        self.wr2 = to2(jp[4] - jp[3])              # wrist_flex anchor -> roll anchor
        self.L1 = np.linalg.norm(self.v1)
        self.L2 = np.linalg.norm(self.v2)
        self.dbeta = np.arctan2(self.v2[1], self.v2[0]) - np.arctan2(self.v1[1], self.v1[0])
        self.Rk = self.R0 @ k


_GEOM: dict = {}


def _geometry(chain: K.Chain) -> _Geometry:
    g = _GEOM.get(id(chain))
    if g is None or g[0] is not chain:
        g = (chain, _Geometry(chain))
        _GEOM[id(chain)] = g
    return g[1]


def _solve_ab(A: float, B: float, T: float):
    """Solutions of A cos t + B sin t = T (clamped if unreachable)."""
    R = np.hypot(A, B)
    if R < 1e-12:
        return []
    base = np.arctan2(B, A)
    d = np.arccos(np.clip(T / R, -1.0, 1.0))
    return [base + d, base - d] if d > 1e-12 else [base]


def _into_limits(t: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Wrap each angle by 2*pi towards the range, then clip."""
    out = t.copy()
    mid = 0.5 * (lo + hi)
    out = mid + np.mod(out - mid + np.pi, 2 * np.pi) - np.pi
    return np.clip(out, lo, hi)


def _seeds(chain: K.Chain, g: _Geometry, p: np.ndarray, a: np.ndarray):
    seeds = []
    if not g.ok:
        return seeds
    # Pan candidates: arm plane contains the axis; arm plane passes near the point.
    pans = _solve_ab(a @ g.k, a @ g.kxk, 0.0)
    pans += _solve_ab((p - g.o0) @ g.k, (p - g.o0) @ g.kxk, g.c_off)
    for phi in pans:
        Rinv = K.axis_angle_to_mat(g.k0, -phi)
        pp = g.o0 + Rinv @ (p - g.o0)
        aa = Rinv @ a
        a2 = g.to2(aa)
        theta = np.arctan2(a2[1], a2[0])          # pitch sum (zero-pose axis has angle 0)
        T = pp @ g.k - g.Rk - g.L4 * (g.k4 @ g.k)
        rolls = _solve_ab(g.rA, g.rB, T) or [0.0]
        for th4 in rolls:
            dvec = K.axis_angle_to_mat(g.k4, th4) @ g.d0
            W = g.to2(pp) - _rot2(theta, g.to2(dvec))
            F = W - _rot2(theta, g.wr2)
            D = F - g.A2
            c = (D @ D - g.L1 ** 2 - g.L2 ** 2) / (2 * g.L1 * g.L2)
            ac = np.arccos(np.clip(c, -1.0, 1.0))
            for el in (ac, -ac):
                u2 = el - g.dbeta
                w = g.v1 + _rot2(u2, g.v2)
                u1 = np.arctan2(D[1], D[0]) - np.arctan2(w[1], w[0])
                u3 = theta - u1 - u2
                t = np.array([phi, g.s[0] * u1, g.s[1] * u2, g.s[2] * u3, th4])
                seeds.append(_into_limits(chain.q_ref + t, chain.lower, chain.upper))
    return seeds


def _errors(chain, q, p_t, a_t):
    p, R, jp, ja = K.fk_full(chain, q)
    a = R[:, 0]
    r = np.concatenate([p - p_t, AXIS_WEIGHT * (a - a_t)])
    return r, p, a, jp, ja


def _ang(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)


def _lm(chain, q, p_t, a_t):
    lo, hi = chain.lower, chain.upper
    r, p, a, jp, ja = _errors(chain, q, p_t, a_t)
    cost = r @ r
    lam = 1e-4
    for _ in range(MAX_ITERS):
        if np.linalg.norm(p - p_t) < POS_TOL and _ang(a, a_t) < ANG_TOL:
            break
        J = np.empty((6, len(q)))
        J[:3] = np.cross(ja, p - jp).T
        J[3:] = AXIS_WEIGHT * np.cross(ja, a).T
        H = J.T @ J
        gvec = J.T @ r
        improved = False
        for _ in range(10):
            dq = np.linalg.solve(H + lam * np.eye(len(q)), -gvec)
            q_new = np.clip(q + dq, lo, hi)
            r_new, p_n, a_n, jp_n, ja_n = _errors(chain, q_new, p_t, a_t)
            c_new = r_new @ r_new
            if c_new < cost:
                q, r, p, a, jp, ja, cost = q_new, r_new, p_n, a_n, jp_n, ja_n, c_new
                lam = max(lam * 0.2, 1e-12)
                improved = True
                break
            lam *= 10.0
        if not improved:
            break
    return q, np.linalg.norm(p - p_t), _ang(a, a_t)


def solve(model, target_pos: np.ndarray, target_axis: np.ndarray,
          q_init: np.ndarray) -> np.ndarray:
    """Joint angles (5,) placing site ``gripperframe`` at ``target_pos`` with
    its x-axis along ``target_axis``. Result always lies inside the joint limits."""
    chain = K.get_chain(model)
    p_t = np.asarray(target_pos, dtype=float).reshape(3)
    a_t = np.asarray(target_axis, dtype=float).reshape(3)
    a_t = a_t / np.linalg.norm(a_t)
    lo, hi = chain.lower, chain.upper

    cands = _seeds(chain, _geometry(chain), p_t, a_t)
    scored = []
    for i, q in enumerate(cands):
        r = _errors(chain, q, p_t, a_t)[0]
        scored.append((r @ r, i, q))
    scored.sort(key=lambda x: (x[0], x[1]))
    starts = [q for _, _, q in scored]
    starts.append(np.clip(np.asarray(q_init, dtype=float).reshape(-1)[: len(lo)], lo, hi))

    best_q, best_score = starts[0], np.inf
    for q0 in starts:
        q, ep, ea = _lm(chain, q0, p_t, a_t)
        if ep < ACCEPT_POS and ea < ACCEPT_ANG:
            return np.clip(q, lo, hi)
        score = ep + AXIS_WEIGHT * ea
        if score < best_score:
            best_q, best_score = q, score
    return np.clip(best_q, lo, hi)

"""Forward kinematics for the SO-101 arm (own implementation).

The kinematic chain is built from the model's static description only
(body offsets/orientations, joint anchors/axes, site offset), i.e. the same
numbers that appear in ``sim/models/so101/so101.xml``. MuJoCo's own forward
kinematics (``mj_kinematics``/``mj_forward``) is never called here.

Arm joints (5): shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll.
Any other joint on the path to the end-effector is held at its reference (0).
End-effector = site ``gripperframe``; approach axis = that site's local x-axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
EE_SITE = "gripperframe"


def quat_to_mat(q) -> np.ndarray:
    """Rotation matrix from a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle_to_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' formula for a unit axis."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


@dataclass(frozen=True)
class Chain:
    """Serial chain: fixed transform, joint, fixed transform, joint, ..., site.

    ``fixed_R[i], fixed_p[i]`` is the transform from the frame after joint i-1
    (or the world for i = 0) to the frame of joint i, with the origin placed on
    the joint anchor. ``axes[i]`` is joint i's axis in its own frame.
    ``fixed_R[n], fixed_p[n]`` maps the last joint frame to the site frame.
    """

    joint_names: tuple
    fixed_R: tuple
    fixed_p: tuple
    axes: tuple
    q_ref: np.ndarray  # qpos0 of each arm joint (rotation is q - q_ref)
    lower: np.ndarray
    upper: np.ndarray


def build_chain(model, joint_names=ARM_JOINTS, site_name=EE_SITE) -> Chain:
    """Extract the chain from a compiled model's static arrays (no FK call)."""
    import mujoco  # only for name lookups

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id < 0:
        raise ValueError(f"site {site_name!r} not found")
    jids = []
    for name in joint_names:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            raise ValueError(f"joint {name!r} not found")
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"joint {name!r} is not a hinge")
        jids.append(j)

    # Bodies from the world down to the site's body.
    path = []
    b = int(model.site_bodyid[site_id])
    while b != 0:
        path.append(b)
        b = int(model.body_parentid[b])
    path.reverse()

    fixed_R, fixed_p, axes, order = [], [], [], []
    R_acc, p_acc = np.eye(3), np.zeros(3)  # transform accumulated since last joint
    for b in path:
        Rb = quat_to_mat(model.body_quat[b])
        p_acc = p_acc + R_acc @ model.body_pos[b]
        R_acc = R_acc @ Rb
        for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
            if j not in jids:
                continue  # non-arm joint held at reference: identity
            anchor = model.jnt_pos[j]
            fixed_R.append(R_acc)
            fixed_p.append(p_acc + R_acc @ anchor)
            axes.append(np.array(model.jnt_axis[j], dtype=float))
            order.append(j)
            # Next segment starts at the joint anchor; undo the anchor offset.
            R_acc, p_acc = np.eye(3), -np.asarray(anchor, dtype=float)
    if sorted(order) != sorted(jids):
        raise ValueError("not all arm joints lie on the path to the end-effector site")
    if order != jids:
        raise ValueError("arm joints are not in chain order")
    Rs = quat_to_mat(model.site_quat[site_id])
    fixed_p.append(p_acc + R_acc @ model.site_pos[site_id])
    fixed_R.append(R_acc @ Rs)

    q_ref = np.array([model.qpos0[model.jnt_qposadr[j]] for j in jids])
    rng = np.array([model.jnt_range[j] for j in jids], dtype=float)
    return Chain(tuple(joint_names), tuple(fixed_R), tuple(fixed_p), tuple(axes),
                 q_ref, rng[:, 0].copy(), rng[:, 1].copy())


_CACHE: dict = {}


def get_chain(model) -> Chain:
    """Chain for ``model``, cached per model object."""
    key = id(model)
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is model:
        return hit[1]
    chain = build_chain(model)
    _CACHE[key] = (model, chain)
    return chain


def fk_full(chain: Chain, q: np.ndarray):
    """Forward kinematics with per-joint data.

    Returns ``(pos, R, joint_pos, joint_axis)``: site position (3,), site
    rotation (3, 3), world joint anchors (n, 3) and world joint axes (n, 3).
    """
    n = len(chain.axes)
    R = np.eye(3)
    p = np.zeros(3)
    jp = np.empty((n, 3))
    ja = np.empty((n, 3))
    for i in range(n):
        p = p + R @ chain.fixed_p[i]
        R = R @ chain.fixed_R[i]
        w = R @ chain.axes[i]
        jp[i] = p
        ja[i] = w
        R = R @ axis_angle_to_mat(chain.axes[i], q[i] - chain.q_ref[i])
    p = p + R @ chain.fixed_p[n]
    R = R @ chain.fixed_R[n]
    return p, R, jp, ja


def fk(chain: Chain, q: np.ndarray):
    """Site position (3,) and approach axis (3,) for joint angles ``q`` (5,)."""
    p, R, _, _ = fk_full(chain, q)
    return p, R[:, 0].copy()


def forward(model, q: np.ndarray):
    """Convenience: ``fk`` using the chain extracted from ``model``."""
    return fk(get_chain(model), np.asarray(q, dtype=float))

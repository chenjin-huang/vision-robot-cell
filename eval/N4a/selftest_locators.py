"""Broken locators for the N4a self-test (specs/N4a.md). Never used in a gate.

    image_centre  : always the point of the table under the image centre (yaw 0); never None.
    never_none    : the reference, but when it finds nothing it returns the image-centre guess.
    ignores_T     : the reference run with a fixed nominal camera pose instead of T_base_cam.
"""
from __future__ import annotations

import numpy as np

from eval.N4a.reference_locate import locate as _ref

# Nominal camera: 0.65 m above (0.24, 0, 0), looking straight down, image x along base -y.
_T_NOMINAL = np.eye(4)
_T_NOMINAL[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
_T_NOMINAL[:3, 3] = [0.24, 0.0, 0.65]


def image_centre(image, K, T_base_cam, table_height, object_size):
    K, T = np.asarray(K, float), np.asarray(T_base_cam, float)
    d = T[:3, :3] @ np.linalg.solve(K, [K[0, 2], K[1, 2], 1.0])
    s = (table_height - T[2, 3]) / d[2]
    p = T[:3, 3] + s * d
    out = np.eye(4)
    out[:3, 3] = [p[0], p[1], table_height + object_size[2] / 2.0]
    return out


def never_none(image, K, T_base_cam, table_height, object_size):
    T = _ref(image, K, T_base_cam, table_height, object_size)
    return T if T is not None else image_centre(image, K, T_base_cam, table_height, object_size)


def ignores_T(image, K, T_base_cam, table_height, object_size):
    return _ref(image, K, _T_NOMINAL.copy(), table_height, object_size)

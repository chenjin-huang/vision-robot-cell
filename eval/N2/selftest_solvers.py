"""Deliberately broken solvers for the N2 harness self-test (evaluator-owned, never used in a gate).

  identity      : always returns the 4x4 identity.
  ignore_poses  : never looks at T_base_gripper; treats the board in the first good image as the base
                  (returns inverse of T_cam_board).
  transposed    : the reference (Park) result with its rotation block transposed.
"""
from __future__ import annotations

import numpy as np

from eval.N2 import reference_opencv as ref


def identity(images, T_base_gripper, K, board):
    return np.eye(4)


def ignore_poses(images, T_base_gripper, K, board):
    poses = [T for T in ref.board_poses(images, K, board) if T is not None]
    return ref._inv(poses[0])


def transposed(images, T_base_gripper, K, board):
    T = ref.calibrate_park(images, T_base_gripper, K, board)
    T[:3, :3] = T[:3, :3].T.copy()
    return T
